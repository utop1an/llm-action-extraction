"""Repair original repeat-5 NL2P nulls from their archived LLM responses."""

import argparse
import csv
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import pickle
import re
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.openai_batch_experiment import parse_response_content, read_jsonl
from src.llm import generate_prompt
from src.utils import flatten_action_predictions, load_pkl


def reparse(root, output):
    """Find the nulls, build a separate results tree, then publish the completed tree."""
    if (root / "reparsed.csv").exists():
        raise ValueError(f"Use the original repeat-5 results as input: {root} is a repair output")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")

    files = sorted(root.glob("repeat5-*/*/r*/results/*/*/*.pkl"))
    if not files:
        raise ValueError(f"No repeat5 result pickles in {root}")
    targets = find_null_positions(files)
    count = sum(len(positions) for positions in targets.values())
    print(f"Located {count} null predictions in {len(targets)} pickles.", flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "results"
        stage.mkdir()
        audit_rows = []
        for path in files:
            relative = path.relative_to(root)
            destination = stage / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if path in targets:
                rows = reparse_pickle(root, relative, targets[path], destination)
                audit_rows.extend(rows)
            if not destination.exists():
                # The link must resolve after the staged tree moves to its final location.
                destination.symlink_to(os.path.relpath(path, (output / relative).parent))

        with (stage / "reparsed.csv").open("w", newline="") as audit:
            writer = csv.writer(audit)
            writer.writerow(["pickle", "doc_id", "response_log", "line", "parsed_actions", "status"])
            writer.writerows(audit_rows)
        stage.rename(output)
    repaired = sum(row[-1] != "unchanged_null" for row in audit_rows)
    print(f"Repaired {repaired} of {count} null predictions.")
    print(f"Results: {output}\nAudit: {output / 'reparsed.csv'}")


def find_null_positions(files):
    targets = {}
    for path in files:
        solver = path.parent.parent.name
        if not solver.startswith("nl2p_"):
            continue
        items = load_pkl(path)
        positions = [i for i, item in enumerate(items) if item["pred"] is None]
        if positions:
            targets[path] = positions
    return targets


def reparse_pickle(root, relative, positions, destination):
    experiment, suite, repeat, _, solver, model, _ = relative.parts
    path = root / relative
    items = load_pkl(path)
    summary = json.loads(path.with_name(path.stem + "_summary.json").read_text())
    if summary.get("batch_id"):
        sources = batch_sources(root / "batch", summary["batch_id"], solver, model,
                                summary["dataset"], items, positions)
    else:
        run = root / experiment / suite / repeat
        sources = ollama_sources(run, solver, model, items, positions)

    changed = False
    audit_rows = []
    for i in positions:
        content, log, line = sources[i]
        prediction, status = repair_prediction(content, items[i]["original_text"])
        if prediction is None:
            action_count = "null"
        else:
            items[i]["pred"] = prediction
            action_count = len(prediction)
            changed = True
        audit_rows.append([relative, items[i]["doc_id"], log.relative_to(root), line, action_count, status])

    if changed:
        with destination.open("wb") as stream:
            pickle.dump(items, stream)
    return audit_rows


def json_payload(content):
    fence = re.search(r"\x60{3}(?:json|jsonc)?\s*([\s\S]*?)\s*\x60{3}", content, re.I)
    return fence[1] if fence else content


def archived_prediction(content):
    """Replay the original JSON parser only to identify the source of a saved pickle."""
    try:
        return flatten_action_predictions(json.loads(json_payload(content)))
    except json.JSONDecodeError:
        return None


# Match a Windows path ending at the closing quote of the argument string.
WINDOWS_PATH = re.compile(r'(?:\bHKEY_[A-Z_]+|%\w+%|\b[A-Z]:)[ \t]*\\[^"\r\n]*(?=")', re.I)
JSON_STRING = r'"(?:[^"\\]|\\.)*"'
STRING_LIST = rf'\[\s*(?:{JSON_STRING}(?:\s*,\s*{JSON_STRING})*)?\s*\]'
SINGLE_ARGUMENT = rf'\[\s*{JSON_STRING}\s*\]'


def repair_action_syntax(payload, error):
    """Edit only at the decoder's failure, after checking both sides of the token."""
    before = payload[:error.pos]
    after = payload[error.pos:]

    # {"verb": "Mixing"]} -- the action contains only a verb.
    if re.match(r'\]\s*\}', after) and re.search(rf'\{{\s*"verb"\s*:\s*{JSON_STRING}\s*\Z', before):
        return before + ', "arguments": []' + after[1:], "repaired_stray_bracket"

    # {"click to clear", "arguments": [...]} -- the verb value already exists.
    if re.match(rf',\s*"arguments"\s*:\s*{STRING_LIST}\s*\}}', after):
        verb = re.search(rf'\{{\s*({JSON_STRING})\s*\Z', before)
        if verb:
            start = verb.start(1)
            return payload[:start] + '"verb": ' + payload[start:], "restored_verb_key"

    # Within an arguments list, "mortar tub" or "wheelbarrow" is one phrase.
    right = re.match(rf'or\s+({JSON_STRING})(?=\s*[,\]])', after)
    if right and re.search(rf'"arguments"\s*:\s*\[\s*(?:{JSON_STRING}\s*,\s*)*{JSON_STRING}\s+\Z', before):
        # Keep the original escaping inside each string and remove only the inner quotes.
        joined = before.rstrip()[:-1] + " or " + after[right.start(1) + 1:]
        return joined, "joined_literal_or"

    # "arguments": ["dish soap"], ["baking soda"] at the end of one action.
    if after.startswith("[") and error.msg == "Expecting property name enclosed in double quotes":
        first = re.search(rf'"arguments"\s*:\s*({SINGLE_ARGUMENT})\s*,\s*\Z', before)
        rest = re.match(rf'{SINGLE_ARGUMENT}(?:\s*,\s*{SINGLE_ARGUMENT})*(?=\s*\}})', after)
        if first and rest:
            start = first.start(1)
            end = error.pos + rest.end()
            strings = re.findall(JSON_STRING, payload[start:end])
            merged = "[" + ", ".join(strings) + "]"
            return payload[:start] + merged + payload[end:], "merged_argument_lists"

    return None, None


def repair_prediction(content, original_text):
    """Keep the first complete action array. Later commentary may propose a different answer."""
    unchanged = None, "unchanged_null"
    payload = json_payload(content).strip()
    opening = re.search(r"[\[\]{}]", payload)
    if opening is None or opening[0] != "[":
        return unchanged

    decoder = json.JSONDecoder()
    paths_fixed = []
    repairs = []
    while True:
        try:
            actions, end = decoder.raw_decode(payload, opening.start())
            break
        except json.JSONDecodeError as error:
            if error.msg != r"Invalid \escape":
                repaired, rule = repair_action_syntax(payload, error)
                if repaired is None:
                    return unchanged
                payload = repaired
                if rule not in repairs:
                    repairs.append(rule)
                continue
            for path in WINDOWS_PATH.finditer(payload):
                if path.start() <= error.pos < path.end() and path[0] in original_text:
                    escaped = json.dumps(path[0], ensure_ascii=False)[1:-1]
                    payload = payload[:path.start()] + escaped + payload[path.end():]
                    paths_fixed.append(path[0])
                    break
            else:
                return unchanged

    trailing = payload[end:].lstrip()
    if trailing.startswith(("]", "}", ",", "[", "{")):
        return unchanged  # Extra JSON delimiters or adjacent values are not prose.
    trimmed_text = bool(opening.start() or trailing)
    if not trimmed_text and not paths_fixed and not repairs:
        return unchanged

    actions = flatten_action_predictions(actions)
    arguments = []
    for action in actions:
        if not isinstance(action, dict) or not isinstance(action.get("verb"), str):
            return unchanged
        args = action.get("arguments")
        if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
            return unchanged
        arguments.extend(args)
    if any(not any(path in arg for arg in arguments) for path in paths_fixed):
        return unchanged

    if trimmed_text and paths_fixed:
        repairs.append("repaired_backslashes_and_trimmed_text")
    elif trimmed_text:
        repairs.append("trimmed_surrounding_text")
    elif paths_fixed:
        repairs.append("repaired_backslashes")
    return actions, "+".join(repairs)


@lru_cache(maxsize=5)
def ollama_log(path, model):
    keys, contents = [], []
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["model_name"] != model:
                raise ValueError(f"Unexpected model in {path}")
            content = row["response"]["content"]
            keys.append((row["prompt"], archived_prediction(content)))
            contents.append(content)
    return keys, contents


def ollama_sources(run, solver, model, items, positions):
    """Require the full prompt/prediction block to match, including successful neighbors."""
    expected = [(generate_prompt(solver, {"nl": item["original_text"]}), item["pred"]) for item in items]
    relative_log = Path("logs", "llm_responses", f"{model}_ollama.jsonl")
    local_log = run / relative_log
    local_start = None
    matching_texts = []

    for log in sorted(run.parent.glob(f"r*/{relative_log}")):
        keys, contents = ollama_log(log, model)
        for start, first in enumerate(keys):
            if first != expected[0] or keys[start:start + len(items)] != expected:
                continue
            texts = [contents[start + i] for i in positions]
            matching_texts.append(texts)
            if log == local_log:
                local_start = start
                local_texts = texts

    if local_start is None:
        raise ValueError(f"No matching document block in {local_log} for {solver}")
    if any(texts != local_texts for texts in matching_texts):
        raise ValueError(f"Matching repeats disagree on the raw response in {local_log} for {solver}")
    return {i: (text, local_log, local_start + i + 1) for i, text in zip(positions, local_texts)}


def batch_sources(batch_root, batch_id, solver, model, dataset, items, positions):
    matches = []
    for path in (batch_root / solver / model).glob("*/manifest.json"):
        manifest = json.loads(path.read_text())
        if manifest.get("batch_id") == batch_id:
            matches.append((path, manifest))
    if len(matches) != 1:
        raise ValueError(f"Expected one local manifest for batch {batch_id}, found {len(matches)}")
    path, manifest = matches[0]
    records = {record["custom_id"]: record for record in manifest["records"]}
    log = path.with_name("output.jsonl")
    sources = {}
    expected = {f"{solver}|{model}|{dataset}|{items[i]['doc_id']}": i for i in positions}
    for line, row in enumerate(read_jsonl(log), 1):
        key = row["custom_id"]
        if key not in expected:
            continue
        i = expected[key]
        prompt = generate_prompt(solver, {"nl": items[i]["original_text"]})
        content = parse_response_content(row)
        if records[key]["prompt_sha256"] != hashlib.sha256(prompt.encode()).hexdigest():
            raise ValueError(f"Prompt mismatch for {key} in {log}")
        if i in sources or content is None:
            raise ValueError(f"Duplicate or missing response for {key} in {log}")
        if archived_prediction(content) != items[i]["pred"]:
            raise ValueError(f"Archived prediction mismatch for {key} in {log}")
        sources[i] = (content, log, line)
    if len(sources) != len(positions):
        raise ValueError(f"Missing response in {log} for {dataset}")
    return sources


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results-root", type=Path, default=ROOT / "results")
    cli.add_argument("--output-root", type=Path, default=ROOT / "results" / "repaired_nl2p_merged_arguments",
                     help="New directory for the evaluation pickles and per-document audit")
    args = cli.parse_args()
    reparse(args.results_root.resolve(), args.output_root.absolute())
