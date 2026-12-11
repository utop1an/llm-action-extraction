"""Run evaluation_icaps.evaluate() across all results/repeat5-* directories.

For each matching experiment directory under --results-root, this script:
  1. Recursively discovers every result .pkl file (e.g. <suite>/r1..r5/results/<solver>/<model>/*.pkl).
  2. Evaluates each pickle with evaluation_icaps.evaluate() -> (F1, argument_rouge_l_f1).
  3. Writes per-run and repeat-averaged summary CSVs per experiment and combined across all experiments.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import evaluation_icaps
from src.evaluation_helpers import parse_result_filename
from src.utils import load_pkl


PER_RUN_FIELDS = [
    "experiment",
    "suite",
    "dataset",
    "solver",
    "model",
    "repeat",
    "F1",
    "argument_rouge_l_f1",
]

SUMMARY_FIELDS = [
    "experiment",
    "suite",
    "dataset",
    "solver",
    "model",
    "num_runs",
    "F1_mean",
    "F1_std",
    "argument_rouge_l_f1_mean",
    "argument_rouge_l_f1_std",
]


def parse_repeat_pickle_path(exp_dir: Path, pkl_path: Path) -> dict[str, str]:
    """Extract (experiment, suite, repeat, dataset, solver, model) from a repeat5 pickle path."""
    rel_parts = pkl_path.relative_to(exp_dir).parts
    # Expected layout: <suite>/<repeat>/results/<solver>/<model>/<dataset>_<solver>_<model>.pkl
    if len(rel_parts) >= 6 and rel_parts[2] == "results":
        suite, repeat, _, solver, model = rel_parts[:5]
        suffix = f"_{solver}_{model}"
        stem = pkl_path.stem
        dataset = stem[: -len(suffix)] if stem.endswith(suffix) else parse_result_filename(pkl_path.name)[0]
    else:
        suite = rel_parts[0] if len(rel_parts) > 1 else ""
        repeat = rel_parts[1] if len(rel_parts) > 2 else ""
        dataset, solver, model = parse_result_filename(pkl_path.name)

    return {
        "experiment": exp_dir.name,
        "suite": suite,
        "dataset": dataset,
        "solver": solver,
        "model": model,
        "repeat": repeat,
    }


def _evaluate_one(
    task: tuple[Path, Path],
    strip_stopwords: bool = False,
    test_only: bool = False,
    test_ids: dict[str, list[int | str]] | None = None,
) -> dict[str, object]:
    exp_dir, pkl_path = task
    meta = parse_repeat_pickle_path(exp_dir, pkl_path)
    items = load_pkl(pkl_path)
    if test_only or test_ids is not None:
        ids_by_domain = test_ids if test_ids is not None else evaluation_icaps.load_fixed_test_ids()
        items = evaluation_icaps.filter_test_items(meta["dataset"], items, ids_by_domain, pkl_path)
    action_f1, arg_rouge_l_f1 = evaluation_icaps.evaluate(
        items,
        strip_stopwords=strip_stopwords,
    )
    return {
        **meta,
        "F1": action_f1,
        "argument_rouge_l_f1": arg_rouge_l_f1,
    }


def summarize_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Aggregate per-run rows into mean and sample std across repeats."""
    grouped: dict[tuple[str, str, str, str, str], list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        key = (
            str(row["experiment"]),
            str(row["suite"]),
            str(row["dataset"]),
            str(row["solver"]),
            str(row["model"]),
        )
        grouped[key].append((float(row["F1"]), float(row["argument_rouge_l_f1"])))

    summary = []
    for (experiment, suite, dataset, solver, model), values in sorted(grouped.items()):
        action_scores = [v[0] for v in values]
        arg_scores = [v[1] for v in values]
        summary.append(
            {
                "experiment": experiment,
                "suite": suite,
                "dataset": dataset,
                "solver": solver,
                "model": model,
                "num_runs": len(values),
                "F1_mean": statistics.mean(action_scores),
                "F1_std": statistics.stdev(action_scores) if len(action_scores) > 1 else 0.0,
                "argument_rouge_l_f1_mean": statistics.mean(arg_scores),
                "argument_rouge_l_f1_std": statistics.stdev(arg_scores) if len(arg_scores) > 1 else 0.0,
            }
        )
    return summary


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("results"),
        help="Root directory containing repeat5-* experiment folders (default: results)",
    )
    # parser.add_argument(
    #     "--pattern",
    #     type=str,
    #     default="repeat5-*",
    #     help="Glob pattern for experiment directories under --results-root (default: repeat5-*)",
    # )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evaluation/icaps_repeat5"),
        help="Output directory for per-experiment and combined CSVs (default: evaluation/icaps_repeat5)",
    )
    parser.add_argument(
        "--strip-stopwords",
        action="store_true",
        help="Filter English stop words from gold and predicted action names and arguments before scoring",
    )
    parser.add_argument(
        "--test-only",
        action="store_true",
        help="Evaluate test splits only (skip *_dev/*_train pickles and slice cooking/wikihow/win2k to fixed receipt test_ids)",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="Number of worker processes (default: min(8, cpu_count))",
    )
    args = parser.parse_args()

    pattern = "repeat5-*"
    exp_dirs = sorted(p for p in args.results_root.glob(pattern) if p.is_dir())
    # if not exp_dirs:
    #     parser.error(f"No directories matching {args.pattern!r} found under {args.results_root}")

    test_ids = evaluation_icaps.load_fixed_test_ids() if args.test_only else None
    tasks: list[tuple[Path, Path]] = []
    for exp_dir in exp_dirs:
        pkls = sorted(p for p in exp_dir.rglob("*.pkl") if p.is_file())
        if args.test_only:
            pkls = [
                p
                for p in pkls
                if evaluation_icaps.is_test_pickle(
                    p,
                    dataset=parse_repeat_pickle_path(exp_dir, p)["dataset"],
                )
            ]
        print(f"Found {len(pkls)} pickles in {exp_dir}", flush=True)
        tasks.extend((exp_dir, pkl) for pkl in pkls)

    if not tasks:
        parser.error(f"No .pkl files found under {args.results_root / pattern}")

    print(f"Evaluating {len(tasks)} pickles using {max(1, args.jobs)} worker(s)...", flush=True)
    if args.jobs <= 1:
        all_rows = [
            _evaluate_one(
                task,
                strip_stopwords=args.strip_stopwords,
                test_ids=test_ids,
            )
            for task in tasks
        ]
    else:
        worker = partial(
            _evaluate_one,
            strip_stopwords=args.strip_stopwords,
            test_ids=test_ids,
        )
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            all_rows = list(pool.map(worker, tasks))
    all_rows.sort(
        key=lambda r: (
            str(r["experiment"]),
            str(r["suite"]),
            str(r["dataset"]),
            str(r["solver"]),
            str(r["model"]),
            str(r["repeat"]),
        )
    )

    # by_experiment: dict[str, list[dict[str, object]]] = defaultdict(list)
    # for row in all_rows:
    #     by_experiment[str(row["experiment"])].append(row)

    # for exp_name, exp_rows in sorted(by_experiment.items()):
    #     exp_out = args.output_dir / exp_name
    #     write_csv(exp_out / "evaluation_icaps_per_run.csv", PER_RUN_FIELDS, exp_rows)
    #     write_csv(exp_out / "evaluation_icaps_summary.csv", SUMMARY_FIELDS, summarize_rows(exp_rows))

    all_summary = summarize_rows(all_rows)
    suffix = ""
    if args.test_only:
        suffix += "_test_only"
    if args.strip_stopwords:
        suffix += "_no_stopwords"
    write_csv(args.output_dir / f"all_per_run{suffix}.csv", PER_RUN_FIELDS, all_rows)
    write_csv(args.output_dir / f"all_summary{suffix}.csv", SUMMARY_FIELDS, all_summary)

    print(f"\nResults written to {args.output_dir}")
    # header = f"{'experiment':<26} {'dataset':<12} {'solver':<28} {'n':>2} {'F1_mean':>9} {'F1_std':>8} {'argRL_mean':>11} {'argRL_std':>10}"
    # print("\n" + header)
    # print("-" * len(header))
    # for row in all_summary:
    #     print(
    #         f"{row['experiment']:<26} {row['dataset']:<12} {row['solver']:<28} "
    #         f"{row['num_runs']:>2} {row['F1_mean']:>9.4f} {row['F1_std']:>8.4f} "
    #         f"{row['argument_rouge_l_f1_mean']:>11.4f} {row['argument_rouge_l_f1_std']:>10.4f}"
    #     )


if __name__ == "__main__":
    main()
