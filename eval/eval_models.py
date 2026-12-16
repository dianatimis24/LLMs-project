"""Experiment 4 (RC-27): Apples-to-apples 3-tier model comparison on ``held_out``.

Compares all three RootCause model tiers on the 16 ``held_out`` Golden Dataset cases
with input and output guardrails enabled (``header`` chunking, ``hybrid`` retrieval,
fixed LLM-as-judge):

- ``commercial``    — Commercial LLM baseline (``gemini-3.5-flash-lite``, ``few_shot_strict_json``)
- ``base_slm``      — Un-tuned Base SLM (``qwen2.5:7b-instruct-q4_K_M``, ``few_shot_strict_json``)
- ``finetuned_slm`` — QLoRA Fine-Tuned SLM (``zero_shot``, matching training traces)

Reports overall metrics plus a stratified breakdown across the three Milestone 2
held-out subsets defined in ``data/golden_dataset_groups.json``:
``seen_scenario`` (8), ``new_sub_cause`` (4), and ``out_of_scope`` (4).

Exports:
- ``results/exp4_models.json``
- ``results/exp4_models.csv``
- ``results/exp4_models.md``
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import os
import statistics
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from eval.eval_prompts import (
    _raw_slm_metrics,
    aggregate_full,
    first_attempt_schema_valid,
    load_run_record,
    save_run_record,
    score_case_full,
    score_tool_calls,
)
from eval.grounding_eval import (
    LLMJudge,
    RateLimiter,
    RunRecord,
    ThrottledLLM,
    is_transient,
    load_guardrail,
    provider_message,
)
from src.agent import (
    DEFAULT_PROMPT_STRATEGY,
    MAX_ITERATIONS,
    MCPStdioBackend,
    OpenAIChatClient,
    PROMPT_STRATEGIES,
    RootCauseAgent,
)
from src.slm_client import build_llm_client

log = logging.getLogger(__name__)

DEFAULT_GD = Path("data/golden_dataset.json")
DEFAULT_GROUPS_PATH = Path("data/golden_dataset_groups.json")
DEFAULT_OUT_DIR = Path("results")
DEFAULT_OUTPUT_GUARDRAIL = "src.guardrails:verify_diagnosis_output"
DEFAULT_INPUT_GUARDRAIL = "src.guardrails:sanitize_and_validate_input"

TIER_ORDER = ("commercial", "base_slm", "finetuned_slm")
SUBSET_ORDER = ("seen_scenario", "new_sub_cause", "out_of_scope")

CSV_COLUMNS = [
    "tier",
    "label",
    "subset",
    "model",
    "prompt_strategy",
    "max_iterations",
    "n_cases",
    "n_in_scope",
    "n_out_of_scope",
    "n_diagnosed",
    "n_abstained",
    "cause_accuracy",
    "cause_accuracy_rubric",
    "cause_accuracy_judge",
    "snippet_fidelity",
    "attribution_precision",
    "attribution_recall",
    "claim_support_rate",
    "abstention_accuracy",
    "false_abstention_rate",
    "guardrail_catch_rate",
    "tool_calling_accuracy",
    "tool_call_precision_micro",
    "tool_call_recall_micro",
    "tool_call_f1_micro",
    "json_schema_validity_rate",
    "avg_llm_calls",
    "avg_latency_sec",
    "median_latency_sec",
]


@dataclass(frozen=True)
class TierSpec:
    tier: str
    label: str
    model_arg: str
    prompt_strategy: str
    runs_dir: Path
    cached_report: Path | None = None
    cached_strategy: str | None = None
    base_url: str | None = None
    max_iterations: int = MAX_ITERATIONS


def load_held_out_entries(gd_path: Path = DEFAULT_GD) -> list[dict[str, Any]]:
    """Return the 16 ``held_out`` entries from the Golden Dataset, preserving order."""
    entries = json.loads(gd_path.read_text(encoding="utf-8"))
    return [e for e in entries if e.get("split") == "held_out"]


def load_held_out_subsets(groups_path: Path = DEFAULT_GROUPS_PATH) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Load Milestone 2 held-out subset mapping from ``data/golden_dataset_groups.json``."""
    raw = json.loads(groups_path.read_text(encoding="utf-8"))
    subsets: dict[str, list[str]] = raw["held_out_subsets"]
    case_to_subset: dict[str, str] = {}
    for subset_name, case_ids in subsets.items():
        for cid in case_ids:
            case_to_subset[cid] = subset_name
    return subsets, case_to_subset


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def compute_trace_latency_sec(trace_path: Path, record: RunRecord) -> float | None:
    """Compute wall-clock latency in seconds from trace timestamps or ``slm_telemetry``."""
    start = _parse_iso(getattr(record.trace, "started_at", None))
    end = _parse_iso(getattr(record.trace, "finished_at", None))
    if start is not None and end is not None:
        delta = (end - start).total_seconds()
        if delta >= 0:
            return round(delta, 3)

    if trace_path.exists():
        try:
            raw = json.loads(trace_path.read_text(encoding="utf-8"))
            telemetry = raw.get("slm_telemetry") or []
            if telemetry:
                total_ms = sum(float(step.get("latency_ms", 0.0)) for step in telemetry)
                if total_ms > 0:
                    return round(total_ms / 1000.0, 3)
        except Exception:
            pass
    return None


def load_cached_case_scores(
    report_path: Path | None,
    strategy: str | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load pre-scored per-case dicts and run metadata from a grounding or eval_prompts report."""
    if not report_path or not report_path.exists():
        return {}, {}

    data = json.loads(report_path.read_text(encoding="utf-8"))
    run_meta = dict(data.get("run") or {})

    cases_list: list[dict[str, Any]] = []
    if "sets" in data and "held_out" in data["sets"]:
        cases_list = data["sets"]["held_out"].get("cases", [])
    elif "strategies" in data:
        strat_key = strategy
        if not strat_key or strat_key not in data["strategies"]:
            strat_key = next(iter(data["strategies"].keys()), None)
        if strat_key and strat_key in data["strategies"]:
            cases_list = data["strategies"][strat_key].get("cases", [])

    by_id = {c["id"]: dict(c) for c in cases_list if "id" in c}
    return by_id, run_meta


def enrich_or_score_case(
    entry: dict[str, Any],
    record: RunRecord,
    trace_path: Path,
    *,
    subset: str,
    cached_case: dict[str, Any] | None = None,
    judge: Any | None = None,
) -> dict[str, Any]:
    """Produce a complete scored case dict combining grounding, judge, tool-calling,
    first-attempt schema validity, latency, and held-out subset metadata.
    """
    use_cached = (
        judge is None
        and cached_case is not None
        and cached_case.get("id") == entry["id"]
        and cached_case.get("status") == record.output.status
        and cached_case.get("claims_total") == len(record.output.proposed_root_cause)
    )

    if use_cached:
        case = dict(cached_case)
        case.update(score_tool_calls(entry, record.trace))
        case["schema_valid_first_attempt"] = first_attempt_schema_valid(record.trace)
    else:
        case = score_case_full(entry, record, judge=judge)

    case["held_out_subset"] = subset
    case["latency_sec"] = compute_trace_latency_sec(trace_path, record)
    return case


def aggregate_with_ops(cases: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute all ``aggregate_full`` metrics plus operational latency/call statistics."""
    metrics = aggregate_full(cases)
    metrics["n_diagnosed"] = sum(1 for c in cases if c.get("status") == "DIAGNOSED")
    metrics["n_abstained"] = sum(1 for c in cases if c.get("status") == "INSUFFICIENT_EVIDENCE")

    llm_calls = [float(c["llm_calls"]) for c in cases if c.get("llm_calls") is not None]
    metrics["avg_llm_calls"] = round(sum(llm_calls) / len(llm_calls), 3) if llm_calls else None

    latencies = [float(c["latency_sec"]) for c in cases if c.get("latency_sec") is not None]
    metrics["avg_latency_sec"] = round(sum(latencies) / len(latencies), 3) if latencies else None
    metrics["median_latency_sec"] = round(statistics.median(latencies), 3) if latencies else None
    return metrics


def _safe_diff(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return round(a - b, 4)


def compute_stratified_metrics(
    cases: Sequence[dict[str, Any]],
    subsets: dict[str, list[str]],
) -> tuple[dict[str, dict[str, Any]], dict[str, float | None]]:
    """Aggregate metrics per held-out subset and compute the ``seen_scenario`` vs.
    ``new_sub_cause`` generalization gap documented in Milestone 2.
    """
    by_id = {c["id"]: c for c in cases}
    stratified: dict[str, dict[str, Any]] = {}
    for subset_name in SUBSET_ORDER:
        ids = subsets.get(subset_name, [])
        subset_cases = [by_id[cid] for cid in ids if cid in by_id]
        stratified[subset_name] = aggregate_with_ops(subset_cases)

    seen = stratified.get("seen_scenario", {})
    novel = stratified.get("new_sub_cause", {})
    gap = {
        "cause_accuracy_seen_minus_new": _safe_diff(seen.get("cause_accuracy"), novel.get("cause_accuracy")),
        "claim_support_seen_minus_new": _safe_diff(seen.get("claim_support_rate"), novel.get("claim_support_rate")),
        "false_abstention_new_minus_seen": _safe_diff(
            novel.get("false_abstention_rate"), seen.get("false_abstention_rate")
        ),
        "tool_call_f1_seen_minus_new": _safe_diff(
            seen.get("tool_call_f1_micro"), novel.get("tool_call_f1_micro")
        ),
    }
    return stratified, gap


async def _run_tier_live_async(
    spec: TierSpec,
    entries: Sequence[dict[str, Any]],
    *,
    retrieval_mode: str = "hybrid",
    rpm: float | None = None,
    max_retries: int = 5,
    rerun: bool = False,
) -> dict[str, RunRecord]:
    spec.runs_dir.mkdir(parents=True, exist_ok=True)
    out_guardrail = load_guardrail(DEFAULT_OUTPUT_GUARDRAIL)
    in_guardrail = load_guardrail(DEFAULT_INPUT_GUARDRAIL)

    raw_llm = build_llm_client(spec.model_arg, base_url=spec.base_url)
    limiter = RateLimiter(rpm) if rpm else None
    llm = ThrottledLLM(raw_llm, limiter) if limiter else raw_llm

    records: dict[str, RunRecord] = {}
    async with MCPStdioBackend() as backend:
        agent = RootCauseAgent(
            llm,
            backend,
            None,
            max_iterations=spec.max_iterations,
            retrieval_mode=retrieval_mode,
            prompt_strategy=spec.prompt_strategy,
            guardrail=out_guardrail,
            input_guardrail=in_guardrail,
        )

        for entry in entries:
            cid = entry["id"]
            trace_path = spec.runs_dir / f"{cid}.json"
            if trace_path.exists() and not rerun:
                log.info("[%s] Reusing saved run %s", spec.tier, trace_path)
                records[cid] = load_run_record(trace_path)
                continue

            metrics_before = len(_raw_slm_metrics(raw_llm))
            last_exc: Exception | None = None
            for attempt in range(1, max_retries + 1):
                try:
                    res = await agent.arun(entry["user_input"])
                    rec = RunRecord(case_id=cid, output=res.output, trace=res.trace)
                    new_telemetry = [
                        m.model_dump() if hasattr(m, "model_dump") else dict(m)
                        for m in _raw_slm_metrics(raw_llm)[metrics_before:]
                    ]
                    save_run_record(trace_path, rec, new_telemetry)
                    records[cid] = rec
                    log.info(
                        "[%s] %s -> %s (%s, %d LLM calls)",
                        spec.tier, cid, res.output.status, res.trace.termination, res.trace.llm_calls,
                    )
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
                    if not is_transient(exc) or attempt == max_retries:
                        raise
                    wait = min(60.0, 2.0 ** attempt)
                    log.warning(
                        "[%s] %s transient error (attempt %d/%d): %s; retrying in %.1fs",
                        spec.tier, cid, attempt, max_retries, provider_message(exc), wait,
                    )
                    time.sleep(wait)
            if last_exc is not None:
                raise last_exc
    return records


def run_tier_live(
    spec: TierSpec,
    entries: Sequence[dict[str, Any]],
    *,
    retrieval_mode: str = "hybrid",
    rpm: float | None = None,
    max_retries: int = 5,
    rerun: bool = False,
) -> dict[str, RunRecord]:
    """Execute ``RootCauseAgent`` across all held-out entries for one tier."""
    return asyncio.run(
        _run_tier_live_async(
            spec,
            entries,
            retrieval_mode=retrieval_mode,
            rpm=rpm,
            max_retries=max_retries,
            rerun=rerun,
        )
    )


def evaluate_tier(
    spec: TierSpec,
    entries: Sequence[dict[str, Any]],
    subsets: dict[str, list[str]],
    case_to_subset: dict[str, str],
    *,
    run_live: bool = False,
    judge: Any | None = None,
    chunking: str = "header",
    retrieval_mode: str = "hybrid",
    rpm: float | None = None,
    max_retries: int = 5,
    rerun: bool = False,
) -> dict[str, Any]:
    """Run (optional) and score one model tier across all 16 held-out cases."""
    if run_live:
        records = run_tier_live(
            spec,
            entries,
            retrieval_mode=retrieval_mode,
            rpm=rpm,
            max_retries=max_retries,
            rerun=rerun,
        )
    else:
        records = {}
        for entry in entries:
            cid = entry["id"]
            trace_path = spec.runs_dir / f"{cid}.json"
            if not trace_path.exists():
                raise FileNotFoundError(
                    f"Missing saved trace for tier '{spec.tier}' case {cid}: {trace_path}"
                )
            records[cid] = load_run_record(trace_path)

    cached_by_id, cached_meta = (
        ({}, {}) if run_live else load_cached_case_scores(spec.cached_report, spec.cached_strategy)
    )

    scored_cases: list[dict[str, Any]] = []
    for entry in entries:
        cid = entry["id"]
        trace_path = spec.runs_dir / f"{cid}.json"
        scored = enrich_or_score_case(
            entry,
            records[cid],
            trace_path,
            subset=case_to_subset.get(cid, "unknown"),
            cached_case=cached_by_id.get(cid),
            judge=judge,
        )
        scored_cases.append(scored)

    overall_metrics = aggregate_with_ops(scored_cases)
    stratified, gap = compute_stratified_metrics(scored_cases, subsets)

    sample_trace = next(iter(records.values())).trace
    resolved_model = cached_meta.get("model") or getattr(sample_trace, "model", None) or spec.model_arg
    resolved_judge = (
        getattr(judge, "model", None)
        or cached_meta.get("judge_model")
        or ("none" if judge is None else "custom")
    )

    return {
        "tier": spec.tier,
        "label": spec.label,
        "model": resolved_model,
        "prompt_strategy": cached_meta.get("prompt_strategy") or spec.prompt_strategy,
        "max_iterations": getattr(sample_trace, "max_iterations", spec.max_iterations),
        "guardrails": True,
        "chunking": cached_meta.get("chunking", chunking),
        "retrieval_mode": cached_meta.get("retrieval_mode", retrieval_mode),
        "judge_model": resolved_judge,
        "source_runs_dir": str(spec.runs_dir).replace("\\", "/"),
        "source_report": str(spec.cached_report).replace("\\", "/") if spec.cached_report else None,
        "metrics": overall_metrics,
        "stratified": stratified,
        "generalization_gap": gap,
        "cases": scored_cases,
    }


def write_exp4_csv(path: Path, report: dict[str, Any]) -> None:
    """Export flat Experiment 4 summary CSV with overall and per-subset rows for every tier."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for tier_key, tdata in report["tiers"].items():
            blocks = [("all", tdata["metrics"])] + [
                (sub, tdata["stratified"][sub]) for sub in SUBSET_ORDER if sub in tdata["stratified"]
            ]
            for subset_name, m in blocks:
                row = {
                    "tier": tier_key,
                    "label": tdata["label"],
                    "subset": subset_name,
                    "model": tdata["model"],
                    "prompt_strategy": tdata["prompt_strategy"],
                    "max_iterations": tdata["max_iterations"],
                }
                for col in CSV_COLUMNS:
                    if col not in row:
                        row[col] = m.get(col)
                writer.writerow(row)


def _fmt(val: Any) -> str:
    if val is None:
        return "n/a"
    if isinstance(val, float):
        return f"{val:.3f}"
    return str(val)


def render_exp4_markdown(report: dict[str, Any]) -> str:
    """Render a concise Markdown summary of Experiment 4 (overall + stratified tables)."""
    lines: list[str] = [
        "# Experiment 4: Model Tier Comparison (Held-Out Split)",
        "",
        f"Generated: `{report['generated_at']}` | Cases: `{report['n_held_out']}` held-out "
        f"(`{len(report['held_out_subsets']['seen_scenario'])}` seen_scenario, "
        f"`{len(report['held_out_subsets']['new_sub_cause'])}` new_sub_cause, "
        f"`{len(report['held_out_subsets']['out_of_scope'])}` out_of_scope) | "
        f"Guardrails: ON | Retrieval: `header` + `hybrid`",
        "",
        "## Overall Held-Out Comparison (n = 16)",
        "",
        "| Tier | Model | Prompt | Cause Acc | Claim Support | Snippet Fid | Abstention Acc | False Abst | Tool F1 | JSON Valid (1st) | Avg Latency (s) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for tdata in report["tiers"].values():
        m = tdata["metrics"]
        lines.append(
            f"| {tdata['label']} | `{tdata['model']}` | `{tdata['prompt_strategy']}` "
            f"| {_fmt(m.get('cause_accuracy'))} | {_fmt(m.get('claim_support_rate'))} "
            f"| {_fmt(m.get('snippet_fidelity'))} | {_fmt(m.get('abstention_accuracy'))} "
            f"| {_fmt(m.get('false_abstention_rate'))} | {_fmt(m.get('tool_call_f1_micro'))} "
            f"| {_fmt(m.get('json_schema_validity_rate'))} | {_fmt(m.get('avg_latency_sec'))} |"
        )

    lines.extend([
        "",
        "> **Latency comparability note:** `Avg Latency (s)` is reported for operational transparency "
        "only and is **not** apples-to-apples across tiers: Commercial LLM includes `--rpm 12` "
        "client throttling and HTTP 503 retries; Base SLM and Fine-Tuned v1 ran locally in Ollama "
        "(`llama.cpp`); Fine-Tuned v2 ran on a Colab T4 via Python/Transformers (`bnb-4bit`). "
        "Exclude latency from direct cross-tier comparison charts (RC-29) or annotate with this caveat.",
    ])

    lines.extend([
        "",
        "## Stratified Breakdown by Held-Out Subset (Milestone 2 Generalization Audit)",
        "",
        "| Tier | Subset | n | Diagnosed | Cause Acc | Claim Support | Abstention Acc | False Abst | Tool F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for tdata in report["tiers"].values():
        for sub in SUBSET_ORDER:
            m = tdata["stratified"][sub]
            lines.append(
                f"| {tdata['label']} | `{sub}` | {m.get('n_cases', 0)} | {m.get('n_diagnosed', 0)} "
                f"| {_fmt(m.get('cause_accuracy'))} | {_fmt(m.get('claim_support_rate'))} "
                f"| {_fmt(m.get('abstention_accuracy'))} | {_fmt(m.get('false_abstention_rate'))} "
                f"| {_fmt(m.get('tool_call_f1_micro'))} |"
            )

    lines.extend([
        "",
        "## Cross-Split Generalization Gap (`seen_scenario` vs. `new_sub_cause`)",
        "",
        "| Tier | Cause Acc (seen - new) | Claim Support (seen - new) | False Abst (new - seen) | Tool F1 (seen - new) |",
        "|---|---:|---:|---:|---:|",
    ])
    for tdata in report["tiers"].values():
        g = tdata["generalization_gap"]
        lines.append(
            f"| {tdata['label']} | {_fmt(g.get('cause_accuracy_seen_minus_new'))} "
            f"| {_fmt(g.get('claim_support_seen_minus_new'))} "
            f"| {_fmt(g.get('false_abstention_new_minus_seen'))} "
            f"| {_fmt(g.get('tool_call_f1_seen_minus_new'))} |"
        )

    return "\n".join(lines) + "\n"


def default_tier_specs(args: argparse.Namespace) -> list[TierSpec]:
    specs = [
        TierSpec(
            tier="commercial",
            label=args.commercial_label,
            model_arg="commercial",
            prompt_strategy="few_shot_strict_json",
            runs_dir=Path(args.commercial_dir),
            cached_report=Path(args.commercial_report) if args.commercial_report else None,
            cached_strategy="few_shot_strict_json",
            max_iterations=args.max_iterations,
        ),
        TierSpec(
            tier="base_slm",
            label=args.base_label,
            model_arg="base_slm",
            prompt_strategy=args.base_strategy,
            runs_dir=Path(args.base_dir),
            cached_report=Path(args.base_report) if args.base_report else None,
            cached_strategy=args.base_strategy,
            base_url=args.base_slm_url,
            max_iterations=args.max_iterations,
        ),
        TierSpec(
            tier="finetuned_slm",
            label=args.finetuned_label,
            model_arg="finetuned_slm",
            prompt_strategy=args.finetuned_strategy,
            runs_dir=Path(args.finetuned_dir),
            cached_report=Path(args.finetuned_report) if args.finetuned_report else None,
            cached_strategy=args.finetuned_strategy,
            base_url=args.finetuned_base_url,
            max_iterations=args.max_iterations,
        ),
    ]
    if getattr(args, "include_v1", False):
        specs.append(
            TierSpec(
                tier="finetuned_slm_v1",
                label="Fine-Tuned SLM v1 (RC-26, 3-ep GGUF)",
                model_arg="finetuned_slm",
                prompt_strategy="zero_shot",
                runs_dir=Path("results/runs/exp4_finetuned_v1/zero_shot"),
                cached_report=Path("results/runs/exp4_finetuned_v1/summary.json"),
                cached_strategy="zero_shot",
                max_iterations=args.max_iterations,
            )
        )
    return specs


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m eval.eval_models",
        description="Experiment 4 (RC-27): 3-tier held-out benchmark with Milestone 2 subset stratification.",
    )
    p.add_argument("--gd", default=str(DEFAULT_GD), help="Path to Golden Dataset JSON.")
    p.add_argument("--groups", default=str(DEFAULT_GROUPS_PATH), help="Path to golden_dataset_groups.json.")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Directory for exp4_models.{json,csv,md}.")
    p.add_argument("--from-runs", action="store_true", help="Consolidate saved runs without running the agent.")
    p.add_argument(
        "--run-tiers",
        nargs="*",
        choices=list(TIER_ORDER),
        default=[],
        help="Tiers to execute live via RootCauseAgent before scoring.",
    )
    p.add_argument("--rerun", action="store_true", help="Re-run live tiers even if saved trace JSONs exist.")
    p.add_argument("--include-v1", action="store_true", help="Include RC-26 finetuned_slm_v1 as a 4th comparison row.")
    p.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    p.add_argument("--chunking", choices=["header", "naive"], default="header")
    p.add_argument("--mode", choices=["hybrid", "dense"], default="hybrid")

    p.add_argument("--commercial-dir", default="results/runs/exp4_commercial_v2/few_shot_strict_json")
    p.add_argument("--commercial-report", default="results/runs/exp4_commercial_v2/summary.json")
    p.add_argument("--commercial-label", default="Commercial LLM")

    p.add_argument("--base-dir", default="results/grounding_runs/base_slm")
    p.add_argument("--base-report", default="results/grounding_base_slm.json")
    p.add_argument("--base-strategy", choices=list(PROMPT_STRATEGIES), default=DEFAULT_PROMPT_STRATEGY)
    p.add_argument("--base-slm-url", default=None)
    p.add_argument("--base-label", default="Base SLM")

    p.add_argument("--finetuned-dir", default="results/runs/exp4_finetuned_v2/zero_shot")
    p.add_argument("--finetuned-report", default="results/runs/exp4_finetuned_v2/summary.json")
    p.add_argument("--finetuned-strategy", choices=list(PROMPT_STRATEGIES), default="zero_shot")
    p.add_argument("--finetuned-base-url", default=None)
    p.add_argument("--finetuned-label", default="Fine-Tuned SLM v2 (1.5-ep bnb-4bit)")

    p.add_argument("--judge-model", default=None, help="Judge model (default: $ROOTCAUSE_JUDGE_MODEL or $ROOTCAUSE_LLM_MODEL).")
    p.add_argument("--judge-base-url", default=None)
    p.add_argument("--no-judge", action="store_true", help="Disable fresh LLM-as-judge calls.")
    p.add_argument("--rejudge", action="store_true", help="Re-run LLM-as-judge even when cached report verdicts exist.")
    p.add_argument("--rpm", type=float, default=None, help="Shared requests-per-minute throttle.")
    p.add_argument("--max-retries", type=int, default=5)
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def _build_judge(args: argparse.Namespace) -> LLMJudge | None:
    if args.no_judge:
        return None
    from dotenv import load_dotenv
    load_dotenv()
    judge_model = args.judge_model or os.getenv("ROOTCAUSE_JUDGE_MODEL") or os.getenv("ROOTCAUSE_LLM_MODEL")
    judge_url = args.judge_base_url or os.getenv("ROOTCAUSE_JUDGE_BASE_URL") or os.getenv("ROOTCAUSE_LLM_BASE_URL")
    raw_judge = OpenAIChatClient(judge_model, base_url=judge_url, temperature=0.0)
    limiter = RateLimiter(args.rpm) if args.rpm else None
    client = ThrottledLLM(raw_judge, limiter) if limiter else raw_judge
    judge = LLMJudge(client)
    judge.model = raw_judge.model  # type: ignore[attr-defined]
    return judge


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    entries = load_held_out_entries(Path(args.gd))
    subsets, case_to_subset = load_held_out_subsets(Path(args.groups))
    specs = default_tier_specs(args)

    live_tiers = set(args.run_tiers)
    need_fresh_judge = (bool(live_tiers) or args.rejudge) and not args.no_judge
    fresh_judge = _build_judge(args) if need_fresh_judge else None

    tiers_out: dict[str, Any] = {}
    for spec in specs:
        run_live = spec.tier in live_tiers
        tier_judge = fresh_judge if (run_live or args.rejudge or spec.cached_report is None) else None
        tiers_out[spec.tier] = evaluate_tier(
            spec,
            entries,
            subsets,
            case_to_subset,
            run_live=run_live,
            judge=tier_judge,
            chunking=args.chunking,
            retrieval_mode=args.mode,
            rpm=args.rpm,
            max_retries=args.max_retries,
            rerun=args.rerun,
        )

    report = {
        "experiment": "exp4_models",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "golden_dataset": str(Path(args.gd)).replace("\\", "/"),
        "groups_file": str(Path(args.groups)).replace("\\", "/"),
        "n_held_out": len(entries),
        "held_out_subsets": subsets,
        "tiers": tiers_out,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "exp4_models.json"
    csv_path = out_dir / "exp4_models.csv"
    md_path = out_dir / "exp4_models.md"

    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_exp4_csv(csv_path, report)
    md_text = render_exp4_markdown(report)
    md_path.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"Wrote {json_path}, {csv_path}, and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())