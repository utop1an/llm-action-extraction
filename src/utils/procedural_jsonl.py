"""Adapter for converted procedural JSONL datasets (RiCoRecA and RISeC).

Converts records from ``data/procedural/{ricoreca,risec}/converted/*.jsonl``
into the sample dictionary structure consumed by ``experiment.py``,
``GPT3ToPlan``, and downstream evaluators while preserving the original
procedural spans and document metadata losslessly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ESSENTIAL_ACTION = 1
_SENTENCE_END_PUNCT = frozenset({".", "!", "?"})


def split_words_into_sentences(
    text: str,
    words: list[str],
    token_offsets: list[list[int]] | None = None,
) -> tuple[list[list[str]], dict[int, int]]:
    """Split flat token lists into sentences and build a token-to-sentence map.

    Boundaries are placed on newlines in ``text`` between adjacent tokens or
    after sentence-ending punctuation (``.``, ``!``, ``?``) followed by
    whitespace.  Decimal numbers such as ``0.250`` stay in the same sentence
    because there is no whitespace between ``.`` and ``250``.
    """
    if not words:
        return [], {}

    sents: list[list[str]] = []
    word2sent: dict[int, int] = {}
    current: list[str] = []

    use_offsets = (
        isinstance(token_offsets, list)
        and len(token_offsets) == len(words)
        and isinstance(text, str)
    )

    for idx, word in enumerate(words):
        if current and use_offsets:
            prev_end = token_offsets[idx - 1][1]
            curr_start = token_offsets[idx][0]
            gap = text[prev_end:curr_start] if 0 <= prev_end <= curr_start <= len(text) else " "
            prev_word = words[idx - 1]
            split_here = ("\n" in gap) or (
                prev_word in _SENTENCE_END_PUNCT and any(ch.isspace() for ch in gap)
            )
            if split_here:
                sents.append(current)
                current = []
        elif current and not use_offsets and words[idx - 1] in _SENTENCE_END_PUNCT:
            sents.append(current)
            current = []

        word2sent[idx] = len(sents)
        current.append(word)

    if current:
        sents.append(current)

    return sents, word2sent


def adapt_procedural_record(record: dict[str, Any]) -> dict[str, Any]:
    """Adapt one RiCoRecA/RISeC procedural JSONL record to experiment.py format."""
    text = record.get("text", "")
    words = list(record.get("words") or [])
    token_offsets = record.get("token_offsets")
    sents, word2sent = split_words_into_sentences(text, words, token_offsets)

    acts: list[dict[str, Any]] = []
    sent_acts: list[list[dict[str, Any]]] = [[] for _ in sents]

    for raw_action in record.get("actions") or []:
        trigger_tokens = [
            int(tok)
            for tok in (raw_action.get("trigger_tokens") or [])
            if isinstance(tok, int) and 0 <= tok < len(words)
        ]
        if not trigger_tokens:
            continue
        act_idx = trigger_tokens[0]

        explicit_args = list(raw_action.get("explicit_arguments") or [])
        arg_token_indices: list[int] = []
        seen_indices: set[int] = set()
        argument_texts: list[str] = []
        for arg in explicit_args:
            target_text = arg.get("target_text")
            if isinstance(target_text, str) and target_text:
                argument_texts.append(target_text)
            for tok in arg.get("token_indices") or []:
                if isinstance(tok, int) and 0 <= tok < len(words) and tok not in seen_indices:
                    seen_indices.add(tok)
                    arg_token_indices.append(tok)
        arg_token_indices.sort()

        action_entry: dict[str, Any] = {
            "act_idx": act_idx,
            "obj_idxs": [arg_token_indices, []],
            "act_type": ESSENTIAL_ACTION,
            "related_acts": [],
            "trigger_tokens": trigger_tokens,
            "text": raw_action.get("text") or words[act_idx],
            "source_id": raw_action.get("source_id"),
            "explicit_arguments": explicit_args,
            "implicit_arguments": list(raw_action.get("implicit_arguments") or []),
            "argument_texts": argument_texts,
        }
        acts.append(action_entry)

        sent_idx = word2sent.get(act_idx)
        if sent_idx is not None and 0 <= sent_idx < len(sent_acts):
            sent_acts[sent_idx].append(action_entry)

    return {
        "id": record.get("id"),
        "source": record.get("source"),
        "split": record.get("split"),
        "text": text,
        "words": words,
        "token_offsets": token_offsets,
        "sents": sents,
        "word2sent": word2sent,
        "acts": acts,
        "sent_acts": sent_acts,
        "procedural_actions": list(record.get("actions") or []),
    }


def load_procedural_jsonl(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Load and adapt records from a converted procedural JSONL file."""
    jsonl_path = Path(path)
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Procedural JSONL file not found: {jsonl_path}")

    samples: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            samples.append(adapt_procedural_record(json.loads(line)))
            if limit is not None and len(samples) >= limit:
                break
    return samples


def resolve_demo_jsonl_path(
    input_path: str | Path,
    demo_file: str | Path | None = None,
) -> Path | None:
    """Resolve the few-shot demonstration JSONL path for a procedural split.

    When ``demo_file`` is omitted and ``input_path`` is ``test.jsonl`` or
    ``dev.jsonl``, automatically select a sibling ``train.jsonl`` if present so
    few-shot solvers do not sample demonstrations from the evaluation split.
    """
    if demo_file is not None:
        resolved = Path(demo_file)
        if not resolved.is_file():
            raise FileNotFoundError(f"Demo JSONL file not found: {resolved}")
        return resolved

    src = Path(input_path)
    if src.name in {"test.jsonl", "dev.jsonl"}:
        sibling_train = src.with_name("train.jsonl")
        if sibling_train.is_file():
            return sibling_train
    return None


def infer_procedural_dataset_name(input_path: str | Path) -> str:
    """Infer a concise dataset name from a procedural JSONL file path."""
    path = Path(input_path)
    if path.parent.name == "converted" and path.parent.parent.name:
        base = path.parent.parent.name
        if path.stem in {"test", "dev", "train"} and path.stem != "test":
            return f"{base}_{path.stem}"
        return base
    return path.stem
