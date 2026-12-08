"""Compute action F1 and argument ROUGE-L F1 for saved EASDRL predictions."""

import argparse
import csv
from functools import lru_cache
from pathlib import Path

from rouge_score import rouge_scorer

from src.evaluation_helpers import (
    action_lemma_tokens,
    action_text,
    normalize_args,
    parse_result_filename,
)
from src.utils import flatten_action_predictions, load_pkl


ESSENTIAL_ACTION = 1
OPTIONAL_ACTION = 2
EXCLUSIVE_ACTION = 3

_verb_tokens = lru_cache(maxsize=4096)(action_lemma_tokens)
_ROUGE_SCORER = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def filter_essential_actions(items):
    """Return shallow copies of items keeping only essential gold actions."""
    return [
        {
            **item,
            "acts": [
                action
                for action in item["acts"]
                if action.get("act_type") == ESSENTIAL_ACTION
            ],
        }
        for item in items
    ]


def _action_units(annotations):
    """Group EX alternatives at their first appearance, skipping EX records with two outgoing links."""
    units = []
    exclusive_groups = {}
    for action in annotations:
        action_type = action.get("act_type")
        if action_type == EXCLUSIVE_ACTION:
            related = action.get("related_acts", [])
            if len(related) == 2:
                continue
            key = frozenset([action.get("act_idx"), *related])
            if key not in exclusive_groups:
                exclusive_groups[key] = []
                units.append((action_type, exclusive_groups[key]))
            exclusive_groups[key].append(action)
        elif action_type in {ESSENTIAL_ACTION, OPTIONAL_ACTION}:
            units.append((action_type, [action]))
    return units


def _gold_argument_references(action, words) -> list[str]:
    """Build source-ordered argument reference strings for each non-empty obj_idxs group."""
    references = []
    for group in action.get("obj_idxs", ()):
        indices = sorted(
            index
            for index in group
            if isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(words)
        )
        if indices:
            text = " ".join(str(words[index]) for index in indices).strip()
            if text:
                references.append(text)
    return references


def _argument_rouge_l_f1(action, prediction, words, scorer=_ROUGE_SCORER) -> float:
    """Return ROUGE-L F1 between a matched gold action's arguments and predicted arguments."""
    references = _gold_argument_references(action, words)
    pred_text = " ".join(normalize_args(prediction.get("arguments"))).strip()
    if not references and not pred_text:
        return 1.0
    if not references or not pred_text:
        return 0.0
    return scorer.score_multi(references, pred_text)["rougeL"].fmeasure


def evaluate(items) -> tuple[float, float]:
    """Return pooled action F1 and macro-averaged argument ROUGE-L F1 across matched actions."""
    matched_count = gold_count = prediction_count = 0
    argument_scores = []
    for item in items:
        words = item["words"]
        predictions = flatten_action_predictions(item["pred"] or [])
        prediction_count += len(predictions)
        predicted_verbs = [prediction.get("verb") for prediction in predictions]
        predicted_tokens = [_verb_tokens(str(verb)) if verb is not None else set() for verb in predicted_verbs]
        used = set()

        for action_type, alternatives in _action_units(item["acts"]):
            gold_tokens = [_verb_tokens(str(action_text(action, words))) for action in alternatives]
            matched_action = None
            matched_prediction = None
            for index, tokens in enumerate(predicted_tokens):
                if index in used:
                    continue
                for action, gold in zip(alternatives, gold_tokens):
                    if gold and gold.issubset(tokens):
                        used.add(index)
                        matched_count += 1
                        matched_action = action
                        matched_prediction = predictions[index]
                        break
                if matched_action is not None:
                    break
            if matched_action is not None:
                argument_scores.append(
                    _argument_rouge_l_f1(matched_action, matched_prediction, words)
                )
            if action_type != OPTIONAL_ACTION or matched_action is not None:
                gold_count += 1

    if matched_count == 0:
        return 0.0, 0.0
    precision = matched_count / prediction_count
    recall = matched_count / gold_count
    action_score = 2 * precision * recall / (precision + recall)
    argument_score = sum(argument_scores) / len(argument_scores)
    return action_score, argument_score


def action_f1(items) -> float:
    """Pool action counts across documents and return their F1 score."""
    return evaluate(items)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-d", "--directory", type=Path, required=True, help="directory with result pickles")
    parser.add_argument(
        "--essential-only",
        action="store_true",
        help="evaluate gold essential actions only (exclude optional and exclusive actions)",
    )
    args = parser.parse_args()
    result_files = sorted(path for path in args.directory.glob("*.pkl") if path.is_file())
    if not result_files:
        parser.error(f"No result pickles found in {args.directory}")

    scores = {}
    for path in result_files:
        print(f"Evaluating {path.name}", flush=True)
        items = load_pkl(path)
        if args.essential_only:
            items = filter_essential_actions(items)
        scores[parse_result_filename(path.name)] = evaluate(items)

    output_name = (
        "evaluation_icaps_essential_only_result.csv"
        if args.essential_only
        else "evaluation_icaps_result.csv"
    )
    output = args.directory / output_name
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset", "solver", "model", "F1", "argument_rouge_l_f1"])
        for key, metrics in sorted(scores.items()):
            writer.writerow([*key, *metrics])
    print(f"Results written to {output}")


if __name__ == "__main__":
    main()
