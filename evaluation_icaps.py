"""Compute ICAPS action F1 and argument ROUGE-L F1 for pickles or a cEASDRL fixed-test archive."""

import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path, PureWindowsPath
import pickle
import re
import sys

from rouge_score import rouge_scorer

from src.evaluation_helpers import (
    action_lemma_tokens,
    action_text,
    normalize_args,
    parse_result_filename,
)
from src.utils import flatten_action_predictions, load_pkl, load_procedural_jsonl


ESSENTIAL_ACTION = 1
OPTIONAL_ACTION = 2
EXCLUSIVE_ACTION = 3

_ROUGE_SCORER = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
_ROOT = Path(__file__).resolve().parent
_CEASDRL_DOMAINS = {
    "CT": "cooking",
    "WHS": "win2k",
    "WHG": "wikihow",
    "RISeC": "risec",
    "RiCoRecA": "ricoreca",
}
_FIXED_TEST_RECEIPT_REL = Path("results") / "ceasdrl_siqi_fixed_test_20261207" / "receipt.json"
_STOPWORDS_PATH = _ROOT / "config" / "snowball_english.txt"
_STOPWORD_SUFFIX_RE = re.compile(r"(?<=[a-z0-9])\s*['’]\s*(d|ll|m|re|s|t|ve)(?![a-z0-9])")
_STOPWORD_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*")


def _load_stopwords(path: Path = _STOPWORDS_PATH) -> frozenset[str]:
    with path.open(encoding="utf-8") as stream:
        return frozenset(
            line.strip().lower()
            for line in stream
            if line.strip() and not line.lstrip().startswith("#")
        )


STOP_WORDS = _load_stopwords()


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


def _strip_stopwords(text: str, stopwords=STOP_WORDS) -> str:
    """Remove English stop words after rejoining split contraction suffixes."""
    normalized = _STOPWORD_SUFFIX_RE.sub(r"'\1", text.lower()).replace("’", "'")
    return " ".join(
        token
        for token in _STOPWORD_TOKEN_RE.findall(normalized)
        if token not in stopwords
    )


@lru_cache(maxsize=4096)
def _verb_tokens(text: str, strip_stopwords: bool = False) -> set[str]:
    if strip_stopwords:
        text = _strip_stopwords(text)
    return action_lemma_tokens(text)


def _argument_rouge_l_f1(
    action,
    prediction,
    words,
    scorer=_ROUGE_SCORER,
    strip_stopwords: bool = False,
) -> float:
    """Return ROUGE-L F1 between a matched gold action's arguments and predicted arguments."""
    references = _gold_argument_references(action, words)
    pred_text = " ".join(normalize_args(prediction.get("arguments"))).strip()
    if strip_stopwords:
        references = [cleaned for ref in references if (cleaned := _strip_stopwords(ref))]
        pred_text = _strip_stopwords(pred_text)
    if not references and not pred_text:
        return 1.0
    if not references or not pred_text:
        return 0.0
    return scorer.score_multi(references, pred_text)["rougeL"].fmeasure


def evaluate(items, strip_stopwords: bool = False) -> tuple[float, float]:
    """Return pooled action F1 and macro-averaged argument ROUGE-L F1 across matched actions."""
    matched_count = gold_count = prediction_count = 0
    argument_scores = []
    for item in items:
        words = item["words"]
        predictions = flatten_action_predictions(item["pred"] or [])
        prediction_count += len(predictions)
        predicted_verbs = [prediction.get("verb") for prediction in predictions]
        predicted_tokens = [
            _verb_tokens(str(verb), strip_stopwords) if verb is not None else set()
            for verb in predicted_verbs
        ]
        used = set()

        for action_type, alternatives in _action_units(item["acts"]):
            gold_tokens = [
                _verb_tokens(str(action_text(action, words)), strip_stopwords) for action in alternatives
            ]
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
                    _argument_rouge_l_f1(
                        matched_action,
                        matched_prediction,
                        words,
                        strip_stopwords=strip_stopwords,
                    )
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


def action_f1(items, strip_stopwords: bool = False) -> float:
    """Pool action counts across documents and return their F1 score."""
    return evaluate(items, strip_stopwords=strip_stopwords)[0]


def _ceasdrl_gold(run):
    path = _ROOT / PureWindowsPath(run["gold_file"])
    ids = run["test_ids"]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate test ID for {path}")
    if path.suffix == ".pkl":
        with path.open("rb") as stream:
            corpus = pickle.load(stream, encoding="latin1")
        if not all(type(i) is int and 0 <= i < len(corpus) for i in ids):
            raise ValueError(f"Invalid test document index for {path}")
        return {i: corpus[i] for i in ids}

    records = load_procedural_jsonl(path)
    by_id = {row["id"]: row for row in records}
    if len(records) != len(ids) or set(by_id) != set(ids):
        raise ValueError(f"Gold document IDs differ from the receipt for {path}")
    return {i: by_id[i] for i in ids}


def _ceasdrl_items(domain, gold, arm):
    path = _ROOT / PureWindowsPath(arm["prediction_file"])
    rows = json.loads(path.read_text(encoding="utf-8"))
    by_id = {row["doc_id"]: row for row in rows}
    if len(rows) != len(gold) or by_id.keys() != gold.keys():
        raise ValueError(f"Prediction document IDs differ from the fixed test set for {path}")

    items = []
    for doc_id, doc in gold.items():
        row = by_id[doc_id]
        if domain in {"risec", "ricoreca"}:
            if row["text"] != doc["text"]:
                raise ValueError(f"Text differs from gold for document {doc_id} in {path}")
            pred = [
                {"verb": action["name"], "arguments": [arg["name"] for arg in action["arguments"]]}
                for action in row["actions"]
            ]
        else:
            if row["dataset"] != domain:
                raise ValueError(f"Expected {domain} for document {doc_id} in {path}")
            pred = row["prediction"]
        items.append({"words": doc["words"], "acts": doc["acts"], "pred": pred})
    return items


def load_fixed_test_ids(receipt_path: Path | None = None) -> dict[str, list[int | str]]:
    """Return domain -> ordered test_ids from the cEASDRL fixed-test receipt."""
    path = receipt_path if receipt_path is not None else (_ROOT / _FIXED_TEST_RECEIPT_REL)
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(receipt, dict) or not isinstance(receipt.get("datasets"), dict) or not receipt["datasets"]:
        raise ValueError(f"Expected a cEASDRL fixed-test receipt in {path}")
    test_ids = {}
    for target, run in receipt["datasets"].items():
        if target not in _CEASDRL_DOMAINS:
            raise ValueError(f"Unknown cEASDRL target {target!r} in {path}")
        ids = run["test_ids"]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate test ID for {target} in {path}")
        test_ids[_CEASDRL_DOMAINS[target]] = list(ids)
    return test_ids


def is_test_pickle(path: Path, dataset: str | None = None) -> bool:
    """Return False for *_dev and *_train split pickles."""
    if dataset is not None:
        return not dataset.endswith(("_dev", "_train"))
    ds, solver, _ = parse_result_filename(path.name)
    if ds.endswith(("_dev", "_train")):
        return False
    return not (solver in {"dev", "train"} or solver.startswith(("dev_", "train_")))


def filter_test_items(dataset: str, items, test_ids_by_domain: dict[str, list[int | str]], path: Path):
    """Select fixed-test documents by their dataset-specific ID in receipt order."""
    source = f"{dataset} in {path}"
    if dataset not in test_ids_by_domain:
        raise ValueError(f"No fixed test IDs for {source}")
    if dataset in {"cooking", "wikihow", "win2k"}:
        field = "doc_id"
    elif dataset in {"risec", "ricoreca"}:
        field = "id"
    else:
        raise ValueError(f"Unknown document ID field for {source}")

    def valid_id(value):
        if field == "doc_id":
            return type(value) is int
        return isinstance(value, str) and bool(value)

    by_id = {}
    for row_number, item in enumerate(items, start=1):
        try:
            value = item[field]
        except (KeyError, TypeError):
            raise ValueError(f"{source}: row {row_number} is missing {field!r}") from None
        if not valid_id(value):
            raise ValueError(f"{source}: row {row_number} has invalid {field} {value!r}")
        if value in by_id:
            raise ValueError(f"{source}: duplicate {field} {value!r} in row {row_number}")
        by_id[value] = item

    requested_ids = test_ids_by_domain[dataset]
    missing = [test_id for test_id in requested_ids if not valid_id(test_id) or test_id not in by_id]
    if missing:
        raise ValueError(f"{source}: missing test IDs {missing!r}")
    return [by_id[test_id] for test_id in requested_ids]


def load_ceasdrl_datasets(directory: Path):
    """Yield (target, domain, gold by document ID, ICAPS items by ID/OOD arm) from a fixed-test receipt."""
    path = directory / "receipt.json"
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(receipt, dict) or not isinstance(receipt.get("datasets"), dict) or not receipt["datasets"]:
        raise ValueError(f"Expected a cEASDRL fixed-test receipt in {path}")
    for target, run in receipt["datasets"].items():
        if target not in _CEASDRL_DOMAINS:
            raise ValueError(f"Unknown cEASDRL target {target!r} in {path}")
        domain = _CEASDRL_DOMAINS[target]
        gold = _ceasdrl_gold(run)
        arms = {arm: _ceasdrl_items(domain, gold, run[arm]) for arm in ("id", "ood")}
        yield target, domain, gold, arms


def _result_runs(directory, test_only: bool = False):
    files = sorted(path for path in directory.glob("*.pkl") if path.is_file())
    if files:
        test_ids = load_fixed_test_ids() if test_only else None
        matched = False
        for path in files:
            if test_only and not is_test_pickle(path):
                continue
            matched = True
            key = parse_result_filename(path.name)
            items = load_pkl(path)
            if test_only:
                items = filter_test_items(key[0], items, test_ids, path)
            yield key, items
        if test_only and not matched:
            raise ValueError(f"No test result pickles found in {directory}")
    elif (directory / "receipt.json").is_file():
        for _, domain, _, arms in load_ceasdrl_datasets(directory):
            for arm, items in arms.items():
                yield (domain, "ceasdrl", arm), items
    else:
        raise ValueError(f"No result pickles or cEASDRL fixed-test receipt found in {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-d", "--directory", type=Path, required=True,
                        help="directory with result pickles or a cEASDRL fixed-test receipt.json")
    parser.add_argument(
        "--strip-stopwords",
        action="store_true",
        help="filter English stop words from gold and predicted action names and arguments before scoring",
    )
    parser.add_argument(
        "--test-only",
        action="store_true",
        help="evaluate test splits only (skip *_dev/*_train pickles and slice to fixed receipt test_ids)",
    )
    args = parser.parse_args()
    scores = {}
    try:
        for key, items in _result_runs(args.directory, test_only=args.test_only):
            print(f"Evaluating {' / '.join(key)}", file=sys.stderr, flush=True)
            scores[key] = evaluate(items, strip_stopwords=args.strip_stopwords)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))

    suffix = ""
    if args.test_only:
        suffix += "_test_only"
    if args.strip_stopwords:
        suffix += "_no_stopwords"
    output = args.directory / f"evaluation_icaps{suffix}_result.csv"
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset", "solver", "model", "F1", "argument_rouge_l_f1"])
        for key, metrics in sorted(scores.items()):
            writer.writerow([*key, *metrics])
    print(f"Results written to {output}")


if __name__ == "__main__":
    main()
