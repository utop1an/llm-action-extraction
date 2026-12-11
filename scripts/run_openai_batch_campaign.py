"""Prepare, submit, watch, and collect OpenAI Batch campaigns for GPT-5.4 models.

Mirrors the repeat-5 NL2P (`nl2p1`) and GPT2P (`gpt2p`) Slurm task matrix under
`hpc/` and writes collected outputs into the `results/repeat5-*` directory
layout consumed by `evaluation/evaluate_icaps_repeat5.py`:

    results/repeat5-<task>-<model>/<suite>/r<1..5>/results/<solver>/<model>/

Examples:
    # 1. Prepare 5 repeats of NL2P + GPT2P on RiCoRecA for gpt-5.4 & gpt-5.4-mini
    python3 scripts/run_openai_batch_campaign.py prepare \\
        --campaign gpt54_ricoreca_all --tasks nl2p1 gpt2p -d ricoreca_all

    # 2. Submit (throttled per model to avoid enqueued token limits)
    python3 scripts/run_openai_batch_campaign.py submit gpt54_ricoreca_all --max-active-per-model 2

    # 3. Poll, auto-submit queued runs, retry capacity rejections, and collect
    python3 scripts/run_openai_batch_campaign.py watch gpt54_ricoreca_all --interval 60

    # 4. Check status or collect completed batches on demand
    python3 scripts/run_openai_batch_campaign.py status gpt54_ricoreca_all
    python3 scripts/run_openai_batch_campaign.py collect gpt54_ricoreca_all
"""

from __future__ import annotations

import argparse
from collections import Counter
import contextlib
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import openai_batch_experiment as batch  # noqa: E402
from src.llm import MODELS as LLM_MODELS  # noqa: E402

CAMPAIGN_ROOT = ROOT / "results" / "batch" / "campaigns"
DEFAULT_MODELS = ("gpt-5.4", "gpt-5.4-mini")
TASK_SOLVERS: dict[str, tuple[str, ...]] = {
    "nl2p1": (
        "nl2p_1",
        "nl2p_minimal",
        "nl2p_ablation_definitions",
        "nl2p_ablation_rules",
    ),
    "gpt2p": (
        "gpt3_to_plan",
        "gpt3_to_plan_random",
    ),
}
TASK_ALIASES = {
    "nl2p": ("nl2p1",),
    "nl2p1": ("nl2p1",),
    "gpt2p": ("gpt2p",),
    "all": ("nl2p1", "gpt2p"),
}
ACTIVE_STATUSES = {"validating", "in_progress", "finalizing", "cancelling"}
TERMINAL_STATUSES = {"completed", "failed", "expired", "cancelled"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    tmp.replace(path)


@contextlib.contextmanager
def file_lock(path: Path):
    """Cross-platform non-blocking exclusive lock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            if path.stat().st_size == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def parse_repeats(spec: str) -> list[int]:
    """Parse a repeat spec such as '1-5', '1,3,5', or '1-2,5' into sorted ints."""
    repeats: list[int] = []
    seen: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start_s, end_s = token.split("-", 1)
            start, end = int(start_s), int(end_s)
            if start < 1 or end < start:
                raise ValueError(f"Invalid repeat range: {token!r}")
            values = range(start, end + 1)
        else:
            val = int(token)
            if val < 1:
                raise ValueError(f"Repeat index must be >= 1, got {val}")
            values = (val,)
        for v in values:
            if v not in seen:
                seen.add(v)
                repeats.append(v)
    if not repeats:
        raise ValueError(f"Empty repeat specification: {spec!r}")
    return repeats


def split_list_args(values: list[str] | None) -> list[str]:
    """Split CLI list arguments on commas or whitespace so quoted or zsh strings work."""
    items: list[str] = []
    for raw in values or []:
        for part in raw.replace(",", " ").split():
            if part and part not in items:
                items.append(part)
    return items


def normalize_tasks(raw_tasks: list[str]) -> list[str]:
    tasks: list[str] = []
    for raw in split_list_args(raw_tasks):
        key = raw.strip().lower()
        if key not in TASK_ALIASES:
            raise ValueError(f"Unknown task {raw!r}; expected one of {sorted(TASK_ALIASES)}")
        for expanded in TASK_ALIASES[key]:
            if expanded not in tasks:
                tasks.append(expanded)
    return tasks


def parse_api_model_overrides(entries: list[str] | None) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for item in split_list_args(entries):
        if "=" not in item:
            raise ValueError(f"Invalid --api-model entry {item!r}; expected MODEL=SNAPSHOT")
        model_key, snapshot = item.split("=", 1)
        model_key = model_key.strip()
        snapshot = snapshot.strip()
        if not model_key or not snapshot:
            raise ValueError(f"Invalid --api-model entry {item!r}; expected MODEL=SNAPSHOT")
        mapping[model_key] = snapshot
    return mapping


def resolve_dataset_and_suite(
    dataset_arg: str | None,
    suite_override: str | None,
    input_file: str | None = None,
) -> tuple[str | None, str]:
    """Return `(batch_dataset_arg, suite_name)` matching `results/repeat5-*` layout."""
    if input_file:
        suite = suite_override or (batch.safe_name(dataset_arg) if dataset_arg else batch.infer_procedural_dataset_name(input_file))
        return dataset_arg, suite

    if dataset_arg is None or dataset_arg.strip().lower() in {"", "ceasdrl", "easdrl"}:
        return None, suite_override or "ceasdrl"

    cleaned = dataset_arg.strip()
    if suite_override:
        return cleaned, batch.safe_name(suite_override)

    if cleaned in {"risec", "risec_test", "risec_dev", "risec_train", "risec_dev_train", "risec_all"}:
        return cleaned, "risec"
    if cleaned in {"ricoreca", "ricoreca_test", "ricoreca_dev", "ricoreca_train", "ricoreca_all"}:
        return cleaned, "ricoreca"
    if cleaned.endswith(".jsonl") or os.path.isfile(cleaned):
        return cleaned, batch.safe_name(batch.infer_procedural_dataset_name(cleaned))
    return cleaned, batch.safe_name(cleaned)


def resolve_campaign_path(campaign_or_path: str) -> Path:
    candidate = Path(campaign_or_path)
    if candidate.is_file():
        return candidate.resolve()
    if candidate.is_dir() and (candidate / "campaign.json").is_file():
        return (candidate / "campaign.json").resolve()
    named = CAMPAIGN_ROOT / batch.safe_name(campaign_or_path) / "campaign.json"
    if named.is_file():
        return named.resolve()
    raise FileNotFoundError(f"Campaign file not found for {campaign_or_path!r} (checked {named})")


def load_campaign(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def capacity_rejected(remote: dict[str, Any]) -> bool:
    errors = (remote.get("errors") or {}).get("data") or []
    counts = remote.get("request_counts") or {}
    return (
        remote.get("status") == "failed"
        and bool(errors)
        and all(err.get("code") == "token_limit_exceeded" for err in errors)
        and all(counts.get(k, 0) == 0 for k in ("total", "completed", "failed"))
    )


def _run_matches_filters(
    run: dict[str, Any],
    models: set[str] | None = None,
    tasks: set[str] | None = None,
    repeats: set[int] | None = None,
) -> bool:
    if models and run["model"] not in models:
        return False
    if tasks and run["task"] not in tasks:
        return False
    if repeats and int(run["repeat"]) not in repeats:
        return False
    return True


def _format_summary(campaign: dict[str, Any]) -> dict[str, Any]:
    runs = campaign["runs"]
    status_counts = dict(Counter(r["status"] for r in runs))
    collected = sum(1 for r in runs if r.get("collected_at"))
    total_requests = sum(int(r.get("request_count") or 0) for r in runs)
    completed_requests = sum(int((r.get("request_counts") or {}).get("completed") or 0) for r in runs)
    failed_requests = sum(int((r.get("request_counts") or {}).get("failed") or 0) for r in runs)
    pending_capacity = sum(1 for r in runs if r.get("capacity_rejected"))
    return {
        "campaign": campaign["campaign"],
        "suite": campaign["suite"],
        "runs": len(runs),
        "collected_runs": collected,
        "status_counts": status_counts,
        "total_requests": total_requests,
        "completed_requests": completed_requests,
        "failed_requests": failed_requests,
        "pending_capacity_runs": pending_capacity,
    }


def prepare_campaign(args: argparse.Namespace) -> Path:
    campaign_name = batch.safe_name(args.campaign)
    campaign_dir = CAMPAIGN_ROOT / campaign_name
    campaign_path = campaign_dir / "campaign.json"
    if campaign_path.exists() and not args.resume_prepare:
        raise FileExistsError(f"Campaign already exists: {campaign_path} (pass --resume-prepare to continue)")

    tasks = normalize_tasks(args.tasks)
    models = split_list_args(args.models)
    for model in models:
        if model not in LLM_MODELS:
            raise ValueError(f"Unknown model {model!r}; available: {sorted(LLM_MODELS)}")
        if LLM_MODELS[model].get("provider") != "openai":
            raise ValueError(f"Campaign runner only supports provider=openai models, got {model!r}")

    repeats = parse_repeats(args.repeats)
    api_models = parse_api_model_overrides(args.api_model)
    dataset_arg, suite = resolve_dataset_and_suite(args.d, args.suite, input_file=args.input_file)
    results_root = Path(args.results_root)
    if not results_root.is_absolute():
        results_root = (ROOT / results_root).resolve()

    solver_filter = set(split_list_args(args.solvers)) if args.solvers else None
    if solver_filter:
        unknown = solver_filter - set(batch.SUPPORTED_SOLVERS)
        if unknown:
            raise ValueError(f"Unknown solver(s): {sorted(unknown)}")

    if campaign_path.exists():
        campaign = load_campaign(campaign_path)
        existing_keys = {
            (r["task"], r["model"], r["repeat"], r["solver"]): r for r in campaign.get("runs", [])
        }
    else:
        campaign = {
            "campaign": campaign_name,
            "created_at": utc_now(),
            "tasks": tasks,
            "models": models,
            "dataset": dataset_arg,
            "suite": suite,
            "repeats": repeats,
            "limit": args.l,
            "coref": args.coref,
            "results_root": str(results_root),
            "runs": [],
        }
        existing_keys = {}

    campaign_dir.mkdir(parents=True, exist_ok=True)

    for repeat in repeats:
        for task in tasks:
            solvers = [s for s in TASK_SOLVERS[task] if not solver_filter or s in solver_filter]
            for model in models:
                for solver in solvers:
                    key = (task, model, repeat, solver)
                    if key in existing_keys:
                        continue

                    selection_seed = (repeat - 1) if solver == "gpt3_to_plan_random" else None
                    run_id = f"{campaign_name}-{task}-{suite}-r{repeat}"
                    exp_results_dir = (
                        results_root
                        / f"repeat5-{task}-{batch.safe_name(model)}"
                        / suite
                        / f"r{repeat}"
                        / "results"
                    )
                    # Keep the canonical solver folder inside r<R>/results/<solver>/<model>/
                    # so evaluation/evaluate_icaps_repeat5.py discovers it identically to Slurm runs.
                    canonical_result_solver = (
                        f"{solver}_coref" if args.coref not in (None, "", "none") else solver
                    )

                    manifest_path = batch.run_dir(solver, model, run_id) / "manifest.json"
                    if not manifest_path.exists():
                        prep_args = SimpleNamespace(
                            s=solver,
                            m=model,
                            d=dataset_arg,
                            input_file=args.input_file,
                            demo_file=args.demo_file,
                            l=args.l,
                            t=args.t,
                            coref=args.coref,
                            coref_dir=args.coref_dir,
                            run_id=run_id,
                            selection_seed=selection_seed,
                            api_model=api_models.get(model),
                            result_solver=canonical_result_solver,
                            example_train_split=args.example_train_split,
                        )
                        with contextlib.redirect_stdout(io.StringIO()):
                            batch.prepare(prep_args)

                    manifest = batch.load_manifest(manifest_path)
                    run_entry = {
                        "task": task,
                        "model": model,
                        "api_model": manifest.get("model_name"),
                        "solver": solver,
                        "result_solver": canonical_result_solver,
                        "repeat": repeat,
                        "selection_seed": selection_seed,
                        "suite": suite,
                        "datasets": manifest.get("datasets", []),
                        "run_id": run_id,
                        "manifest": str(manifest_path),
                        "input_sha256": manifest.get("input_sha256"),
                        "request_count": manifest.get("request_count", 0),
                        "results_dir": str(exp_results_dir),
                        "batch_id": manifest.get("batch_id"),
                        "status": manifest.get("batch_status") or "prepared",
                        "capacity_rejected": False,
                        "collected_at": manifest.get("collected_at"),
                    }
                    campaign["runs"].append(run_entry)
                    existing_keys[key] = run_entry
                    atomic_write_json(campaign_path, campaign)

    campaign["updated_at"] = utc_now()
    campaign["summary"] = _format_summary(campaign)
    atomic_write_json(campaign_path, campaign)
    print(json.dumps({"campaign_file": str(campaign_path), **campaign["summary"]}, indent=2))
    return campaign_path


def _active_counts_by_model(campaign: dict[str, Any]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for run in campaign["runs"]:
        if run.get("status") in ACTIVE_STATUSES:
            counts[run["model"]] += 1
    return counts


def _reset_manifest_for_capacity_retry(manifest_path: Path, max_retries: int) -> None:
    manifest = batch.load_manifest(manifest_path)
    history = manifest.setdefault("submission_history", [])
    if len(history) >= max_retries:
        raise RuntimeError(
            f"Exhausted {max_retries} capacity retries for {manifest_path}; inspect OpenAI queue before retrying"
        )
    history.append(
        {
            key: manifest.get(key)
            for key in (
                "batch_id",
                "batch_status",
                "input_file_id",
                "submission_started_at",
                "submitted_at",
                "last_checked_at",
                "request_counts",
                "errors",
            )
        }
    )
    for key in (
        "batch_id",
        "batch_status",
        "submission_started_at",
        "submitted_at",
        "request_counts",
        "errors",
        "output_file_id",
        "error_file_id",
    ):
        manifest.pop(key, None)
    batch.write_json(manifest_path, manifest)


def _submit_one(run: dict[str, Any]) -> None:
    manifest_path = Path(run["manifest"])
    batch.submit(SimpleNamespace(manifest=str(manifest_path)))
    manifest = batch.load_manifest(manifest_path)
    run.update(
        batch_id=manifest.get("batch_id"),
        status=manifest.get("batch_status") or "validating",
        capacity_rejected=False,
        request_counts=None,
        errors=None,
        submitted_at=manifest.get("submitted_at"),
    )


def submit_campaign(args: argparse.Namespace) -> dict[str, Any]:
    campaign_path = resolve_campaign_path(args.campaign)
    models_filter = set(split_list_args(args.models)) if getattr(args, "models", None) else None
    tasks_filter = set(normalize_tasks(args.tasks)) if getattr(args, "tasks", None) else None
    repeats_filter = set(parse_repeats(args.repeats)) if getattr(args, "repeats", None) else None
    max_active = getattr(args, "max_active_per_model", 0) or 0
    dry_run = bool(getattr(args, "dry_run", False))

    with file_lock(campaign_path.parent / "campaign.lock"):
        campaign = load_campaign(campaign_path)
        active_by_model = _active_counts_by_model(campaign)
        submitted_now = 0

        for run in campaign["runs"]:
            if not _run_matches_filters(run, models_filter, tasks_filter, repeats_filter):
                continue
            if run.get("batch_id") or run.get("status") != "prepared":
                continue
            if max_active > 0 and active_by_model[run["model"]] >= max_active:
                continue

            if dry_run:
                print(
                    f"[dry-run] would submit {run['task']} {run['model']} r{run['repeat']} "
                    f"{run['solver']} ({run['request_count']} reqs): {run['manifest']}"
                )
                active_by_model[run["model"]] += 1
                submitted_now += 1
                continue

            _submit_one(run)
            active_by_model[run["model"]] += 1
            submitted_now += 1
            campaign["updated_at"] = utc_now()
            campaign["summary"] = _format_summary(campaign)
            atomic_write_json(campaign_path, campaign)

        if not dry_run:
            campaign["updated_at"] = utc_now()
            campaign["summary"] = _format_summary(campaign)
            atomic_write_json(campaign_path, campaign)
        summary = {"submitted_now": submitted_now, **(_format_summary(campaign))}
        print(json.dumps(summary, indent=2))
        return summary


def _refresh_run(run: dict[str, Any], client: Any) -> None:
    manifest_path = Path(run["manifest"])
    manifest = batch.load_manifest(manifest_path)
    batch_id = manifest.get("batch_id") or run.get("batch_id")
    if not batch_id:
        run["status"] = "prepared"
        return
    remote = client.batches.retrieve(batch_id).model_dump()
    is_cap_rejected = capacity_rejected(remote)
    run.update(
        batch_id=remote["id"],
        status=remote["status"],
        request_counts=remote.get("request_counts"),
        errors=remote.get("errors"),
        output_file_id=remote.get("output_file_id"),
        error_file_id=remote.get("error_file_id"),
        capacity_rejected=is_cap_rejected,
        last_checked_at=utc_now(),
    )
    manifest.update(
        batch_status=remote["status"],
        request_counts=remote.get("request_counts"),
        errors=remote.get("errors"),
        output_file_id=remote.get("output_file_id"),
        error_file_id=remote.get("error_file_id"),
        last_checked_at=run["last_checked_at"],
    )
    batch.write_json(manifest_path, manifest)


def _collect_one(run: dict[str, Any], client: Any | None = None, include_partial: bool = False) -> bool:
    if run.get("collected_at"):
        return False
    status = run.get("status")
    if status != "completed" and not (include_partial and status in TERMINAL_STATUSES and not run.get("capacity_rejected")):
        return False

    manifest_path = Path(run["manifest"])
    manifest = batch.load_manifest(manifest_path)
    output_path = manifest_path.parent / "output.jsonl"
    error_path = manifest_path.parent / "error.jsonl"

    if client is not None:
        for label, target in (("output", output_path), ("error", error_path)):
            file_id = run.get(f"{label}_file_id") or manifest.get(f"{label}_file_id")
            if file_id and not target.exists():
                content = client.files.content(file_id).read()
                tmp = target.with_suffix(".jsonl.tmp")
                tmp.write_bytes(content)
                tmp.replace(target)

    if not output_path.exists():
        return False

    batch.collect(
        SimpleNamespace(
            manifest=str(manifest_path),
            output_jsonl=str(output_path),
            output_file_id=None,
            result_solver=run["result_solver"],
            results_dir=run["results_dir"],
        )
    )
    manifest = batch.load_manifest(manifest_path)
    run.update(
        collected_at=manifest.get("collected_at"),
        failure_count=manifest.get("failure_count", 0),
        result_dir=manifest.get("result_dir"),
    )
    print(
        f"COLLECTED {run['task']} {run['model']} r{run['repeat']} {run['solver']}: "
        f"failures={run['failure_count']} -> {run['result_dir']}",
        flush=True,
    )
    return True


def _build_clients(models: list[str], timeout: float = 45.0) -> dict[str, Any]:
    return {
        model: batch.get_openai_client(model).with_options(timeout=timeout, max_retries=0)
        for model in dict.fromkeys(models)
    }


def _print_verbose_runs(campaign: dict[str, Any]) -> None:
    print(f"\nPer-batch details (updated_at={campaign.get('updated_at')}):")
    for r in campaign["runs"]:
        counts = r.get("request_counts") or {}
        done = counts.get("completed", 0)
        fail = counts.get("failed", 0)
        total = counts.get("total") or r.get("request_count", 0)
        collected = "yes" if r.get("collected_at") else "no"
        batch_id = r.get("batch_id") or "-"
        print(
            f"  {r['task']:5s} {r['model']:12s} r{r['repeat']} {r['solver']:26s} "
            f"status={r['status']:11s} reqs={done:>3}/{total:<3} fail={fail:<3} collected={collected:3s} batch={batch_id}"
        )


def status_campaign(args: argparse.Namespace) -> dict[str, Any]:
    campaign_path = resolve_campaign_path(args.campaign)
    offline = bool(getattr(args, "offline", False))
    verbose = bool(getattr(args, "verbose", False))

    if offline:
        campaign = load_campaign(campaign_path)
    else:
        try:
            with file_lock(campaign_path.parent / "campaign.lock"):
                campaign = load_campaign(campaign_path)
                submitted_models = [r["model"] for r in campaign["runs"] if r.get("batch_id")]
                clients = _build_clients(submitted_models)
                for run in campaign["runs"]:
                    if run.get("batch_id") and not run.get("collected_at"):
                        _refresh_run(run, clients[run["model"]])
                campaign["updated_at"] = utc_now()
                campaign["summary"] = _format_summary(campaign)
                atomic_write_json(campaign_path, campaign)
        except BlockingIOError:
            print(
                f"Note: {campaign_path.parent.name} is locked by an active watch/submit process; "
                "showing latest saved status (--offline).",
                file=sys.stderr,
            )
            campaign = load_campaign(campaign_path)

    summary = {"updated_at": campaign.get("updated_at"), **_format_summary(campaign)}
    print(json.dumps(summary, indent=2))
    if verbose:
        _print_verbose_runs(campaign)
    return summary


def collect_campaign(args: argparse.Namespace) -> dict[str, Any]:
    campaign_path = resolve_campaign_path(args.campaign)
    include_partial = bool(getattr(args, "include_partial", False))
    offline = bool(getattr(args, "offline", False))

    with file_lock(campaign_path.parent / "campaign.lock"):
        campaign = load_campaign(campaign_path)
        clients: dict[str, Any] = {}
        if not offline:
            needed_models = [r["model"] for r in campaign["runs"] if r.get("batch_id") and not r.get("collected_at")]
            clients = _build_clients(needed_models)

        collected_now = 0
        for run in campaign["runs"]:
            if run.get("collected_at"):
                continue
            if not offline and run.get("batch_id") and run.get("status") not in TERMINAL_STATUSES:
                _refresh_run(run, clients[run["model"]])
            client = clients.get(run["model"]) if not offline else None
            if _collect_one(run, client=client, include_partial=include_partial):
                collected_now += 1
                campaign["updated_at"] = utc_now()
                campaign["summary"] = _format_summary(campaign)
                atomic_write_json(campaign_path, campaign)

        campaign["updated_at"] = utc_now()
        campaign["summary"] = _format_summary(campaign)
        atomic_write_json(campaign_path, campaign)
        summary = {"collected_now": collected_now, **campaign["summary"]}
        print(json.dumps(summary, indent=2))
        return summary


def run_watch_cycle(
    campaign_path: Path,
    clients: dict[str, Any],
    *,
    max_active_per_model: int = 2,
    max_capacity_retries: int = 3,
    include_partial: bool = False,
) -> tuple[bool, dict[str, Any]]:
    """Run one refresh -> collect -> retry capacity -> submit cycle.

    Returns `(all_done, summary)`. Raises RuntimeError on non-capacity terminal failure.
    """
    campaign = load_campaign(campaign_path)

    # 1. Refresh all submitted, uncollected batches and collect completed ones.
    for run in campaign["runs"]:
        if run.get("batch_id") and not run.get("collected_at"):
            _refresh_run(run, clients[run["model"]])
            _collect_one(run, client=clients[run["model"]], include_partial=include_partial)
            atomic_write_json(campaign_path, campaign)

    # 2. Check for unexpected non-capacity failures.
    unexpected = [
        r
        for r in campaign["runs"]
        if r.get("status") in {"failed", "expired", "cancelled"} and not r.get("capacity_rejected")
    ]
    if unexpected:
        campaign["status"] = "requires_attention"
        campaign["updated_at"] = utc_now()
        campaign["summary"] = _format_summary(campaign)
        atomic_write_json(campaign_path, campaign)
        bad_ids = [f"{r['task']}/{r['model']}/r{r['repeat']}/{r['solver']}({r['status']})" for r in unexpected]
        raise RuntimeError(f"Non-capacity terminal batch failure(s): {', '.join(bad_ids)}")

    # 3. Retry zero-request token_limit_exceeded rejections when model queue has room.
    active_by_model = _active_counts_by_model(campaign)
    for run in campaign["runs"]:
        if not run.get("capacity_rejected"):
            continue
        if max_active_per_model > 0 and active_by_model[run["model"]] >= max_active_per_model:
            continue
        _reset_manifest_for_capacity_retry(Path(run["manifest"]), max_retries=max_capacity_retries)
        _submit_one(run)
        active_by_model[run["model"]] += 1
        atomic_write_json(campaign_path, campaign)

    # 4. Submit remaining prepared batches up to max_active_per_model.
    for run in campaign["runs"]:
        if run.get("batch_id") or run.get("status") != "prepared":
            continue
        if max_active_per_model > 0 and active_by_model[run["model"]] >= max_active_per_model:
            continue
        _submit_one(run)
        active_by_model[run["model"]] += 1
        atomic_write_json(campaign_path, campaign)

    all_done = all(r.get("status") == "completed" and bool(r.get("collected_at")) for r in campaign["runs"])
    campaign["status"] = "completed" if all_done else "running"
    if all_done and not campaign.get("finished_at"):
        campaign["finished_at"] = utc_now()
    campaign["updated_at"] = utc_now()
    campaign["summary"] = _format_summary(campaign)
    atomic_write_json(campaign_path, campaign)
    return all_done, campaign["summary"]


def watch_campaign(args: argparse.Namespace) -> dict[str, Any]:
    campaign_path = resolve_campaign_path(args.campaign)
    with file_lock(campaign_path.parent / "campaign.lock"):
        campaign = load_campaign(campaign_path)
        clients = _build_clients([r["model"] for r in campaign["runs"]])
        while True:
            all_done, summary = run_watch_cycle(
                campaign_path,
                clients,
                max_active_per_model=args.max_active_per_model,
                max_capacity_retries=args.max_capacity_retries,
                include_partial=args.include_partial,
            )
            print(json.dumps({"checked_at": utc_now(), "all_done": all_done, **summary}), flush=True)
            if all_done or args.once:
                return summary
            time.sleep(args.interval)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare", help="Prepare all batch manifests for a repeat campaign")
    prep.add_argument("--campaign", required=True, help="Unique campaign name")
    prep.add_argument(
        "--tasks",
        nargs="+",
        default=["nl2p1", "gpt2p"],
        help="Task groups to include: nl2p1 (or nl2p), gpt2p, all (default: nl2p1 gpt2p)",
    )
    prep.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="OpenAI model keys from src.llm.config.MODELS (default: gpt-5.4 gpt-5.4-mini)",
    )
    prep.add_argument(
        "--solvers",
        nargs="+",
        default=None,
        help="Optional subset of solvers to prepare instead of all solvers in the selected tasks",
    )
    prep.add_argument(
        "-d",
        "--dataset",
        dest="d",
        default="ceasdrl",
        help=(
            "Dataset spec: ceasdrl (default: cooking/wikihow/win2k), ricoreca[_test|_dev|_train|_all], "
            "risec[_test|_dev|_train|_dev_train|_all], comma-separated list, or .jsonl path"
        ),
    )
    prep.add_argument("--suite", default=None, help="Override suite folder name under repeat5-<task>-<model>/<suite>")
    prep.add_argument("--input-file", default=None, help="Explicit procedural JSONL input file")
    prep.add_argument("--demo-file", default=None, help="Explicit procedural JSONL few-shot demo file")
    prep.add_argument("--repeats", default="1-5", help="Repeat indices/ranges, e.g. '1-5' or '1,3,5' (default: 1-5)")
    prep.add_argument("-l", "--limit", dest="l", type=int, default=None, help="Limit documents per dataset")
    prep.add_argument("-t", type=float, default=0, help="Temperature for models supporting custom sampling")
    prep.add_argument("--coref", choices=["none", "llm", "nlp"], default="none")
    prep.add_argument("--coref-dir", default=None)
    prep.add_argument(
        "--api-model",
        nargs="+",
        default=None,
        help="Optional MODEL=SNAPSHOT overrides, e.g. gpt-5.4=gpt-5.4-2026-03-05",
    )
    prep.add_argument("--example-train-split", type=Path, default=None)
    prep.add_argument(
        "--results-root",
        default="results",
        help="Base results root where repeat5-<task>-<model>/ folders will be collected (default: results)",
    )
    prep.add_argument(
        "--resume-prepare",
        action="store_true",
        help="Add any missing runs to an existing campaign without overwriting already-prepared ones",
    )
    prep.set_defaults(func=prepare_campaign)

    sub_p = sub.add_parser("submit", help="Submit prepared batches for a campaign")
    sub_p.add_argument("campaign", help="Campaign name or path to campaign.json")
    sub_p.add_argument("--models", nargs="+", default=None, help="Optional model filter")
    sub_p.add_argument("--tasks", nargs="+", default=None, help="Optional task filter")
    sub_p.add_argument("--repeats", default=None, help="Optional repeat filter, e.g. '1-2'")
    sub_p.add_argument(
        "--max-active-per-model",
        type=int,
        default=2,
        help="Maximum concurrently active batches per model; 0 for unlimited (default: 2)",
    )
    sub_p.add_argument("--dry-run", action="store_true", help="Print batches that would be submitted without calling API")
    sub_p.set_defaults(func=submit_campaign)

    stat_p = sub.add_parser("status", help="Refresh and print campaign status")
    stat_p.add_argument("campaign", help="Campaign name or path to campaign.json")
    stat_p.add_argument("--offline", action="store_true", help="Print cached local status without API calls")
    stat_p.add_argument("-v", "--verbose", action="store_true", help="Also print per-batch status table")
    stat_p.set_defaults(func=status_campaign)

    col_p = sub.add_parser("collect", help="Download and collect completed batches into results/repeat5-*")
    col_p.add_argument("campaign", help="Campaign name or path to campaign.json")
    col_p.add_argument("--offline", action="store_true", help="Collect from already-downloaded output.jsonl files")
    col_p.add_argument(
        "--include-partial",
        action="store_true",
        help="Also collect partial outputs from expired/failed non-capacity batches",
    )
    col_p.set_defaults(func=collect_campaign)

    watch_p = sub.add_parser("watch", help="Poll, throttle-submit, retry capacity rejections, and auto-collect")
    watch_p.add_argument("campaign", help="Campaign name or path to campaign.json")
    watch_p.add_argument("--interval", type=int, default=60, help="Seconds between polls (default: 60)")
    watch_p.add_argument("--once", action="store_true", help="Run a single poll/submit/collect cycle and exit")
    watch_p.add_argument(
        "--max-active-per-model",
        type=int,
        default=2,
        help="Maximum concurrently active batches per model; 0 for unlimited (default: 2)",
    )
    watch_p.add_argument(
        "--max-capacity-retries",
        type=int,
        default=3,
        help="Maximum retries per batch on zero-request token_limit_exceeded rejections (default: 3)",
    )
    watch_p.add_argument("--include-partial", action="store_true")
    watch_p.set_defaults(func=watch_campaign)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
