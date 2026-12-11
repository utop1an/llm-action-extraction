"""Import existing CEASDRL nl2p_four_conditions_20261122 runs into repeat5-nl2p1-* layout.

Copies the byte-identical prompt conditions (`nl2p_minimal` and `nl2p_ablation_rules`)
for GPT-5.4 models from:
    results/nl2p_four_conditions_20261122/four_arms_20261122_r<R>_<solver>/<model>/
into the canonical layout consumed by `evaluation/evaluate_icaps_repeat5.py`:
    results/repeat5-nl2p1-<model>/ceasdrl/r<R>/results/<solver>/<model>/

Original files under `results/nl2p_four_conditions_20261122` are never modified.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_ROOT = ROOT / "results" / "nl2p_four_conditions_20261122"
DEFAULT_RESULTS_ROOT = ROOT / "results"
DEFAULT_MODELS = ("gpt-5.4", "gpt-5.4-mini")
DEFAULT_SOLVERS = ("nl2p_minimal", "nl2p_ablation_rules")
DEFAULT_DATASETS = ("cooking", "wikihow", "win2k")
EXPECTED_NUM_DOCS = {
    "cooking": 116,
    "wikihow": 150,
    "win2k": 154,
}


def import_ceasdrl_four_arms(
    *,
    source_root: Path = DEFAULT_SOURCE_ROOT,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    models: tuple[str, ...] = DEFAULT_MODELS,
    solvers: tuple[str, ...] = DEFAULT_SOLVERS,
    datasets: tuple[str, ...] = DEFAULT_DATASETS,
    repeats: tuple[int, ...] = (1, 2, 3, 4, 5),
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, int]:
    copied_groups = 0
    skipped_groups = 0
    copied_files = 0
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

    for model in models:
        for repeat in repeats:
            for solver in solvers:
                arm_name = f"four_arms_20261122_r{repeat}_{solver}"
                src_dir = source_root / arm_name / model
                dst_dir = (
                    results_root
                    / f"repeat5-nl2p1-{model}"
                    / "ceasdrl"
                    / f"r{repeat}"
                    / "results"
                    / solver
                    / model
                )
                if not src_dir.is_dir():
                    raise FileNotFoundError(f"Missing source directory: {src_dir}")

                for ds in datasets:
                    src_stem = f"{ds}_{arm_name}_{model}"
                    dst_stem = f"{ds}_{solver}_{model}"

                    src_json = src_dir / f"{src_stem}.json"
                    src_pkl = src_dir / f"{src_stem}.pkl"
                    src_summary = src_dir / f"{src_stem}_summary.json"
                    for req in (src_json, src_pkl, src_summary):
                        if not req.is_file():
                            raise FileNotFoundError(f"Missing required source file: {req}")

                    summary = json.loads(src_summary.read_text(encoding="utf-8"))
                    expected = EXPECTED_NUM_DOCS.get(ds)
                    if expected is not None and summary.get("num_docs") != expected:
                        raise ValueError(
                            f"Unexpected num_docs in {src_summary}: "
                            f"got {summary.get('num_docs')}, expected {expected}"
                        )
                    if summary.get("source_solver") != solver:
                        raise ValueError(
                            f"Unexpected source_solver in {src_summary}: "
                            f"got {summary.get('source_solver')!r}, expected {solver!r}"
                        )

                    dst_json = dst_dir / f"{dst_stem}.json"
                    dst_pkl = dst_dir / f"{dst_stem}.pkl"
                    dst_summary = dst_dir / f"{dst_stem}_summary.json"
                    targets = (dst_json, dst_pkl, dst_summary)

                    if any(t.exists() for t in targets) and not overwrite:
                        if all(t.exists() for t in targets):
                            skipped_groups += 1
                            continue
                        raise FileExistsError(
                            f"Partial destination exists for {dst_dir / dst_stem}; pass --overwrite to replace"
                        )

                    if dry_run:
                        print(f"[dry-run] {src_dir / src_stem}.* -> {dst_dir / dst_stem}.*")
                        copied_groups += 1
                        copied_files += 3
                        continue

                    dst_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_json, dst_json)
                    shutil.copy2(src_pkl, dst_pkl)

                    normalized_summary = dict(summary)
                    normalized_summary["solver"] = solver
                    normalized_summary["imported_from"] = str(src_summary.relative_to(ROOT)) if src_summary.is_relative_to(ROOT) else str(src_summary)
                    normalized_summary["imported_at"] = now_iso
                    dst_summary.write_text(
                        json.dumps(normalized_summary, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )

                    copied_groups += 1
                    copied_files += 3

    return {
        "copied_groups": copied_groups,
        "skipped_groups": skipped_groups,
        "copied_files": copied_files,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--solvers", nargs="+", default=list(DEFAULT_SOLVERS))
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    stats = import_ceasdrl_four_arms(
        source_root=args.source_root.resolve(),
        results_root=args.results_root.resolve(),
        models=tuple(args.models),
        solvers=tuple(args.solvers),
        datasets=tuple(args.datasets),
        dry_run=args.dry_run,
        overwrite=args.overwrite,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
