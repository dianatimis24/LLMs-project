"""
Prompt-strategy evaluation of the RootCause agent on the Base SLM (RC-20/21).

Runs the agent over the Golden Dataset for one or more ``--prompt-strategy``
values (``src.prompts.PROMPT_STRATEGIES``: ``zero_shot``, ``few_shot_strict_json``)
and reports, per strategy and per case:

1. Tool-Calling Accuracy    Exact match of executed MCP tool calls (name + arguments,
                            as a multiset) against ``expected_tool_calls``. Reported as
                            the per-case exact-match rate, plus micro-averaged
                            precision/recall/F1 over every individual call.
2. JSON Schema Validity Rate  Share of cases whose model-produced FIRST "final" reply
                            (before any guardrail-triggered self-correction retry)
                            already validated against ``DiagnosisOutput``. A case with
                            no final attempt at all (e.g. it hit the iteration cap while
                            still gathering evidence) is excluded from the denominator
                            and counted separately.
3. Evidence-Grounding Metrics  Cause Accuracy, Snippet Fidelity, Attribution
                            Precision/Recall, Claim Support Rate, Abstention Accuracy
                            (on ``in_scope: false`` cases) and Guardrail Catch Rate.
                            These are computed by ``eval.grounding_eval`` (imported, not
                            reimplemented) so both scripts stay consistent.

This script does not re-derive the Evidence-Grounding Metrics' definitions; see
``eval/grounding_eval.py`` for their exact rules. It adds (1) and (2), and the
``--split``/multi-strategy iteration on top.

Guardrails (RC-16) are ON by default here -- unlike ``eval.grounding_eval`` -- because
the JSON Schema Validity Rate is only meaningful relative to the guardrail's
self-correction loop, and because Guardrail Catch Rate needs an output guardrail to
catch anything. Use ``--no-guardrails`` to disable both for an ablation run.

Outputs, under ``--out-dir/<run-id>`` (default ``results/runs/<timestamp>``):
    <strategy>/<case-id>.json   agent output + full session trace + SLM step telemetry
                                for that case (re-scorable with ``--from-runs``)
    per_case.csv                 one row per (strategy, case) with every metric above
    summary.json                 run metadata + aggregate metrics + per-case scores,
                                  one block per strategy
    summary.csv                  one row per strategy, aggregate metrics only

Usage:
    # build the index once, and start the SLM server (Ollama / Colab tunnel) first
    python -m src.ingest --dir data/runbooks --mode both

    python -m eval.eval_prompts --split held_out
    python -m eval.eval_prompts --split all --prompt-strategy zero_shot
    python -m eval.eval_prompts --split held_out --model commercial     # sanity check vs GPT
    python -m eval.eval_prompts --split held_out --no-guardrails        # ablation
    python -m eval.eval_prompts --split held_out --from-runs --run-id 20261206T120000Z
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.grounding_eval import (  # noqa: E402
    DEFAULT_MAX_RETRIES,
    RC16_INPUT_GUARDRAIL,
    RC16_OUTPUT_GUARDRAIL,
    Judge,
    LLMJudge,
    RateLimiter,
    RunRecord,
    ThrottledLLM,
    _mean,
    _ratio,
    _run_with_retries,
    _validate_command,
    aggregate as grounding_aggregate,
    load_guardrail,
    score_case as grounding_score_case,
)
from src.agent import LLMConfigError, MAX_ITERATIONS, MCPStdioBackend, RootCauseAgent  # noqa: E402
from src.prompts import EXEMPLAR_CASES, PROMPT_STRATEGIES  # noqa: E402
from src.retriever import get_retriever  # noqa: E402
from src.schemas import SessionTrace, load_golden_dataset  # noqa: E402
from src.slm_client import build_llm_client  # noqa: E402

logger = logging.getLogger("eval.eval_prompts")

SPLIT_CHOICES = ("held_out", "all")


# ---------------------------------------------------------------------------
# Golden Dataset loading
# ---------------------------------------------------------------------------
def load_entries(gd_path: Path, split: str) -> list[dict]:
    """Golden Dataset entries for ``split`` ('held_out' -> that split only, 'all' -> every entry).

    Validates the file against ``GoldenDatasetEntry`` first (raises on a malformed
    entry or a duplicate id), then returns the plain dicts the scoring functions expect.
    """
    load_golden_dataset(gd_path)  # validate; raises pydantic.ValidationError / ValueError
    entries = json.loads(Path(gd_path).read_text(encoding="utf-8-sig"))
    if split != "all":
        entries = [e for e in entries if e["split"] == split]
    return entries


def _exclude_exemplar_leakage(entries: list[dict], strategy: str) -> list[dict]:
    """Drop cases the ``few_shot_strict_json`` prompt itself quotes as exemplars.

    Only relevant for ``--split all``: those cases are in the ``adaptation`` split, not
    ``held_out``, but evaluating a few-shot prompt against its own worked examples would
    not measure generalisation.
    """
    if strategy != "few_shot_strict_json":
        return entries
    leaked = [e for e in entries if e["id"] in EXEMPLAR_CASES]
    if not leaked:
        return entries
    ids = ", ".join(e["id"] for e in leaked)
    logger.warning(
        "strategy=%s: excluding %d case(s) quoted verbatim in its own few-shot exemplars: %s",
        strategy, len(leaked), ids,
    )
    return [e for e in entries if e["id"] not in EXEMPLAR_CASES]


def _exclude_training_cases(entries: list[dict], model: str) -> list[dict]:
    """Drop ``adaptation`` cases for the fine-tuned SLM: they are its training data (RC-23 traces)."""
    if model != "finetuned_slm":
        return entries
    trained = [e for e in entries if e["split"] == "adaptation"]
    if trained:
        logger.warning(
            "model=finetuned_slm: excluding %d adaptation case(s); the fine-tuning traces are built from them",
            len(trained),
        )
    return [e for e in entries if e["split"] != "adaptation"]


def resolve_run_id(out_dir: Path, run_id: str | None, from_runs: bool) -> str:
    """``--run-id`` if given; with ``--from-runs`` alone, the latest run under ``out_dir``; else a new timestamp."""
    if run_id:
        return run_id
    if from_runs:
        runs = sorted(p.name for p in out_dir.glob("*") if p.is_dir() and re.fullmatch(r"\d{8}T\d{6}Z", p.name))
        if not runs:
            raise FileNotFoundError(f"--from-runs: no saved runs under {out_dir}; pass --run-id")
        logger.info("--from-runs: re-scoring the latest run %s", runs[-1])
        return runs[-1]
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


# ---------------------------------------------------------------------------
# 1. Tool-Calling Accuracy
# ---------------------------------------------------------------------------
def _normalize_arg(value: Any) -> Any:
    """Collapse whitespace in string arguments: a log pasted back with other indentation is the same log."""
    if isinstance(value, str):
        return " ".join(value.split())
    if isinstance(value, dict):
        return {k: _normalize_arg(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalize_arg(v) for v in value]
    return value


def _canonical_args(arguments: dict[str, Any]) -> str:
    """Stable string key for an ``arguments`` dict, so equal dicts compare equal (whitespace-insensitive)."""
    return json.dumps(_normalize_arg(arguments), sort_keys=True, ensure_ascii=False, default=str)


def score_tool_calls(entry: dict, trace: SessionTrace) -> dict[str, Any]:
    """Compare executed MCP tool calls against ``entry['expected_tool_calls']``.

    Calls are compared as a multiset of (tool_name, arguments) pairs: order does not
    matter (the agent may batch calls differently than the Golden Dataset lists them),
    but the exact count of each distinct call does. ``search_runbooks`` is not an MCP
    tool and never appears in ``expected_tool_calls``, so it is not part of this
    comparison (see ``SessionTrace.searches`` / the retrieval evaluation instead).
    """
    expected = Counter(
        (tc["tool_name"], _canonical_args(tc["arguments"])) for tc in entry.get("expected_tool_calls", [])
    )
    executed = Counter((tc.tool_name, _canonical_args(tc.arguments)) for tc in trace.tool_calls)

    matched = sum(min(n, executed.get(key, 0)) for key, n in expected.items())
    n_expected = sum(expected.values())
    n_executed = sum(executed.values())

    precision = _ratio(matched, n_executed)
    recall = _ratio(matched, n_expected)
    f1 = round(2 * precision * recall / (precision + recall), 4) if precision and recall else (
        0.0 if precision is not None and recall is not None else None
    )

    return {
        "tool_calls_expected": n_expected,
        "tool_calls_executed": n_executed,
        "tool_calls_matched": matched,
        "tool_call_precision": precision,
        "tool_call_recall": recall,
        "tool_call_f1": f1,
        "tool_call_exact_match": expected == executed,
    }


# ---------------------------------------------------------------------------
# 2. JSON Schema Validity Rate (first attempt, before guardrail self-correction)
# ---------------------------------------------------------------------------
def first_attempt_schema_valid(trace: SessionTrace) -> bool | None:
    """Did the model's FIRST "final" reply validate against ``DiagnosisOutput``?

    ``None`` when no final attempt was ever made (e.g. the agent hit the iteration cap
    while still gathering evidence, or input was blocked before any LLM call) -- there is
    nothing to score. Schema validation (``src.agent._loop``) always runs before the
    output guardrail, so "first attempt" here is unaffected by how many times the
    guardrail later asked the model to self-correct; it only measures the raw SLM's
    very first attempt at producing a schema-conformant final answer.

    Sources, by iteration number (lowest wins):
    - ``trace.rejected`` entries whose reason starts with "final answer does not match
      the schema" -> that attempt was schema-INVALID.
    - ``trace.blocked_drafts`` entries -> schema already passed (the guardrail only
      runs on a valid ``DiagnosisOutput``); later blocked for ungrounded evidence.
    - an accepted final answer (``trace.termination == "final_answer"``, at iteration
      ``trace.llm_calls``) -> schema valid and guardrail-approved.
    """
    candidates: list[tuple[int, bool]] = []
    for rejected in trace.rejected:
        if rejected.reason.startswith("final answer does not match the schema"):
            candidates.append((rejected.iteration, False))
    for blocked in trace.blocked_drafts:
        candidates.append((blocked.iteration, True))
    if trace.termination == "final_answer":
        candidates.append((trace.llm_calls, True))

    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0])
    return candidates[0][1]


# ---------------------------------------------------------------------------
# Combined per-case / aggregate scoring (wraps eval.grounding_eval, adds 1 & 2)
# ---------------------------------------------------------------------------
def score_case_full(
    entry: dict,
    record: RunRecord,
    judge: Judge | None = None,
    validator: Callable[[str], bool] = _validate_command,
) -> dict[str, Any]:
    case = grounding_score_case(entry, record, judge, validator)
    case.update(score_tool_calls(entry, record.trace))
    case["schema_valid_first_attempt"] = first_attempt_schema_valid(record.trace)
    return case


def aggregate_full(cases: Sequence[dict]) -> dict[str, Any]:
    metrics = grounding_aggregate(cases)

    metrics["tool_calling_accuracy"] = _mean([float(c["tool_call_exact_match"]) for c in cases])
    total_matched = sum(c["tool_calls_matched"] for c in cases)
    total_executed = sum(c["tool_calls_executed"] for c in cases)
    total_expected = sum(c["tool_calls_expected"] for c in cases)
    precision_micro = _ratio(total_matched, total_executed)
    recall_micro = _ratio(total_matched, total_expected)
    metrics["tool_call_precision_micro"] = precision_micro
    metrics["tool_call_recall_micro"] = recall_micro
    metrics["tool_call_f1_micro"] = (
        round(2 * precision_micro * recall_micro / (precision_micro + recall_micro), 4)
        if precision_micro and recall_micro
        else (0.0 if precision_micro is not None and recall_micro is not None else None)
    )

    scorable = [c["schema_valid_first_attempt"] for c in cases if c["schema_valid_first_attempt"] is not None]
    metrics["json_schema_validity_rate"] = _mean([float(v) for v in scorable]) if scorable else None
    metrics["json_schema_validity_n"] = len(scorable)
    metrics["json_schema_validity_no_final_attempt"] = sum(
        1 for c in cases if c["schema_valid_first_attempt"] is None
    )
    return metrics


METRIC_ROWS: list[tuple[str, str]] = [
    ("Tool-Calling Accuracy (exact match)", "tool_calling_accuracy"),
    ("  tool-call precision (micro)", "tool_call_precision_micro"),
    ("  tool-call recall (micro)", "tool_call_recall_micro"),
    ("JSON Schema Validity Rate (first attempt)", "json_schema_validity_rate"),
    ("Cause Accuracy (rubric x judge)", "cause_accuracy"),
    ("Snippet Fidelity", "snippet_fidelity"),
    ("Attribution Precision", "attribution_precision"),
    ("Attribution Recall", "attribution_recall"),
    ("Claim Support Rate", "claim_support_rate"),
    ("Abstention Accuracy", "abstention_accuracy"),
    ("Guardrail Catch Rate", "guardrail_catch_rate"),
]


# ---------------------------------------------------------------------------
# Running one strategy's cases (agent calls, or re-scoring saved runs)
# ---------------------------------------------------------------------------
def _raw_slm_metrics(llm: Any) -> list[Any]:
    """The underlying ``SLMClient.metrics`` list, unwrapping ``ThrottledLLM`` if used."""
    inner = getattr(llm, "llm", llm)
    return list(getattr(inner, "metrics", []))


def save_run_record(path: Path, record: RunRecord, slm_telemetry: list[dict[str, Any]]) -> None:
    payload = record.to_json()
    if slm_telemetry:
        payload["slm_telemetry"] = slm_telemetry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def export_run(path: Path, summary: dict[str, Any], run_dir: Path) -> None:
    """Write ``summary`` plus every scored case's saved trace (and SLM telemetry) as one JSON file."""
    strategies = {}
    for name, block in summary["strategies"].items():
        traces = {
            case["id"]: json.loads((run_dir / name / f"{case['id']}.json").read_text(encoding="utf-8"))
            for case in block["cases"]
        }
        strategies[name] = {**block, "traces": traces}
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**summary, "strategies": strategies}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_run_record(path: Path) -> RunRecord:
    return RunRecord.from_json(json.loads(path.read_text(encoding="utf-8")))


async def run_strategy_cases(
    entries: Sequence[dict],
    agent: RootCauseAgent,
    strategy_dir: Path,
    reuse: bool,
    max_retries: int,
) -> dict[str, RunRecord]:
    """Run every case for one prompt strategy, saving each as it finishes (resumable)."""
    records: dict[str, RunRecord] = {}
    for entry in entries:
        path = strategy_dir / f"{entry['id']}.json"
        if reuse and path.exists():
            records[entry["id"]] = load_run_record(path)
            continue
        logger.info("running %s", entry["id"])
        start_idx = len(_raw_slm_metrics(agent.llm))
        result = await _run_with_retries(agent.arun, entry["user_input"], entry["id"], max_retries, asyncio.sleep)
        record = RunRecord(entry["id"], result.output, result.trace)
        telemetry = [m.to_dict() for m in _raw_slm_metrics(agent.llm)[start_idx:]]
        save_run_record(path, record, telemetry)
        records[entry["id"]] = record
    return records


async def _load_only(entries: Sequence[dict], strategy_dir: Path) -> dict[str, RunRecord]:
    missing = [e["id"] for e in entries if not (strategy_dir / f"{e['id']}.json").exists()]
    if missing:
        raise FileNotFoundError(f"No saved runs in {strategy_dir} for: {', '.join(missing)}")
    return {e["id"]: load_run_record(strategy_dir / f"{e['id']}.json") for e in entries}


# ---------------------------------------------------------------------------
# Output: per-case CSV, summary JSON/CSV
# ---------------------------------------------------------------------------
PER_CASE_CSV_FIELDS = [
    "prompt_strategy", "id", "split", "in_scope", "status", "termination", "llm_calls",
    "schema_valid_first_attempt",
    "tool_calls_expected", "tool_calls_executed", "tool_calls_matched",
    "tool_call_precision", "tool_call_recall", "tool_call_f1", "tool_call_exact_match",
    "snippets_total", "snippets_exact",
    "claims_total", "claims_citations_valid", "claims_supported",
    "attribution_precision", "attribution_recall",
    "cites_expected_doc", "key_term_recall", "judge_score", "cause_correct",
    "abstained_correctly",
    "caught_by_guardrail", "caught_by_validator",
    "escaped_unsupported_claims", "escaped_unsafe_commands", "blocked_drafts",
]

SUMMARY_CSV_FIELDS = ["prompt_strategy", "n_cases", "n_in_scope", "n_out_of_scope"] + [k for _, k in METRIC_ROWS] + [
    "tool_call_f1_micro", "cause_accuracy_rubric", "cause_accuracy_judge",
    "false_abstention_rate", "guardrail_caught", "guardrail_escaped",
    "json_schema_validity_n", "json_schema_validity_no_final_attempt", "input_blocked",
]


def write_per_case_csv(path: Path, strategy_cases: dict[str, Sequence[dict]], entry_by_id: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PER_CASE_CSV_FIELDS, restval="")
        writer.writeheader()
        for strategy, cases in strategy_cases.items():
            for case in cases:
                row = {k: case.get(k, "") for k in PER_CASE_CSV_FIELDS}
                row["prompt_strategy"] = strategy
                row["split"] = entry_by_id[case["id"]]["split"]
                if isinstance(row.get("escaped_unsafe_commands"), list):
                    row["escaped_unsafe_commands"] = len(row["escaped_unsafe_commands"])
                writer.writerow(row)


def write_summary_csv(path: Path, strategy_metrics: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_CSV_FIELDS, restval="")
        writer.writeheader()
        for strategy, metrics in strategy_metrics.items():
            row = {k: metrics.get(k, "") for k in SUMMARY_CSV_FIELDS}
            row["prompt_strategy"] = strategy
            writer.writerow(row)


def format_table(strategy_metrics: dict[str, dict[str, Any]]) -> str:
    def fmt(v: Any) -> str:
        return "n/a" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)

    header = "metric".ljust(42) + "  ".join(s.ljust(22) for s in strategy_metrics)
    lines = [header]
    for label, key in METRIC_ROWS:
        row = label.ljust(42) + "  ".join(fmt(m[key]).ljust(22) for m in strategy_metrics.values())
        lines.append(row)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m eval.eval_prompts",
        description="Evaluate the RootCause agent across prompt strategies on the Base SLM (or another model tier).",
    )
    p.add_argument("--gd", default="data/golden_dataset.json")
    p.add_argument("--split", choices=list(SPLIT_CHOICES), default="held_out",
                   help="Golden Dataset split to evaluate: 'held_out' (default) or 'all' (both splits).")
    p.add_argument("--model", default="base_slm",
                   help="model tier or explicit model id: 'base_slm' (default), 'finetuned_slm', "
                        "'commercial', or an explicit model name")
    p.add_argument("--base-url", help="OpenAI-compatible endpoint override (e.g. Ollama/Colab tunnel URL)")
    p.add_argument("--prompt-strategy", nargs="+", choices=list(PROMPT_STRATEGIES), default=list(PROMPT_STRATEGIES),
                   help="one or more system-prompt strategies to evaluate (default: all of them)")
    p.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    p.add_argument("--chunking", choices=["header", "naive"], default="header")
    p.add_argument("--mode", choices=["hybrid", "dense"], default="hybrid", help="retrieval mode")
    p.add_argument("--no-guardrails", action="store_true",
                   help="disable both RC-16 guardrails (default: both ON; see module docstring)")
    p.add_argument("--guardrail", help="output guardrail override, as 'module:function'")
    p.add_argument("--input-guardrail", help="input guardrail override, as 'module:function'")
    p.add_argument("--judge-model",
                    help="LLM-as-judge model for Cause Accuracy / Claim Support (default: $ROOTCAUSE_JUDGE_MODEL, "
                         "else $ROOTCAUSE_LLM_MODEL, else gpt-4o-mini)")
    p.add_argument("--judge-base-url", help="OpenAI-compatible endpoint for the judge")
    p.add_argument("--no-judge", action="store_true", help="deterministic rubric only, no judge calls")
    p.add_argument("--out-dir", default="results/runs")
    p.add_argument("--export", help="also write the metrics and every raw trace to this single JSON file")
    p.add_argument("--run-id", default=None,
                   help="subfolder name under --out-dir (default: a new UTC timestamp; with --from-runs, the latest run)")
    p.add_argument("--from-runs", action="store_true", help="re-score saved runs only; never call the agent")
    p.add_argument("--rerun", action="store_true", help="run the agent again even when a saved run exists")
    p.add_argument("--rpm", type=float, help="max LLM requests per minute, shared across strategies and the judge")
    p.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES,
                    help=f"retries per case on transient provider errors (default: {DEFAULT_MAX_RETRIES})")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


async def _run_all_strategies(
    args: argparse.Namespace,
    strategies: list[str],
    entries_by_strategy: dict[str, list[dict]],
    run_dir: Path,
    limiter: RateLimiter | None,
) -> dict[str, dict[str, RunRecord]]:
    records_by_strategy: dict[str, dict[str, RunRecord]] = {}
    if args.from_runs:
        for strategy in strategies:
            records_by_strategy[strategy] = await _load_only(entries_by_strategy[strategy], run_dir / strategy)
        return records_by_strategy

    async with MCPStdioBackend() as backend:
        retriever = get_retriever(args.chunking)
        output_guardrail = None if args.no_guardrails else load_guardrail(args.guardrail or RC16_OUTPUT_GUARDRAIL)
        input_guardrail = None if args.no_guardrails else load_guardrail(args.input_guardrail or RC16_INPUT_GUARDRAIL)

        for strategy in strategies:
            llm = build_llm_client(args.model, base_url=args.base_url)
            if limiter:
                llm = ThrottledLLM(llm, limiter)
            agent = RootCauseAgent(
                llm, backend, retriever,
                max_iterations=args.max_iterations,
                retrieval_mode=args.mode,
                prompt_strategy=strategy,
                guardrail=output_guardrail,
                input_guardrail=input_guardrail,
            )
            strategy_dir = run_dir / strategy
            records_by_strategy[strategy] = await run_strategy_cases(
                entries_by_strategy[strategy], agent, strategy_dir, reuse=not args.rerun, max_retries=args.max_retries
            )
    return records_by_strategy


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    all_entries = load_entries(Path(args.gd), args.split)
    if not all_entries:
        print(f"No Golden Dataset entries for split={args.split!r} in {args.gd}", file=sys.stderr)
        return 1
    entry_by_id = {e["id"]: e for e in all_entries}

    strategies = args.prompt_strategy
    all_entries = _exclude_training_cases(all_entries, args.model)
    if not all_entries:
        print(f"No held-out entries left to evaluate {args.model!r} on", file=sys.stderr)
        return 1
    entries_by_strategy = {s: _exclude_exemplar_leakage(all_entries, s) for s in strategies}

    try:
        run_id = resolve_run_id(Path(args.out_dir), args.run_id, args.from_runs)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    run_dir = Path(args.out_dir) / run_id

    limiter = RateLimiter(args.rpm) if args.rpm else None

    try:
        records_by_strategy = asyncio.run(_run_all_strategies(args, strategies, entries_by_strategy, run_dir, limiter))
    except (LLMConfigError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    judge: Judge | None = None
    if not args.no_judge:
        import os

        from src.agent import OpenAIChatClient

        try:
            judge_llm = OpenAIChatClient(
                args.judge_model or os.getenv("ROOTCAUSE_JUDGE_MODEL"),
                base_url=args.judge_base_url or os.getenv("ROOTCAUSE_JUDGE_BASE_URL"),
            )
            judge = LLMJudge(ThrottledLLM(judge_llm, limiter) if limiter else judge_llm)
        except LLMConfigError as exc:
            print(f"error: judge: {exc} (use --no-judge for the rubric only)", file=sys.stderr)
            return 2

    strategy_cases: dict[str, list[dict]] = {}
    strategy_metrics: dict[str, dict[str, Any]] = {}
    for strategy in strategies:
        entries = entries_by_strategy[strategy]
        records = records_by_strategy[strategy]
        cases = [score_case_full(e, records[e["id"]], judge) for e in entries]
        strategy_cases[strategy] = cases
        strategy_metrics[strategy] = aggregate_full(cases)

    out_dir = run_dir  # one folder per run: summaries next to the raw traces they were computed from
    write_per_case_csv(out_dir / "per_case.csv", strategy_cases, entry_by_id)
    write_summary_csv(out_dir / "summary.csv", strategy_metrics)

    sample_model = next(iter(records_by_strategy[strategies[0]].values())).trace.model if records_by_strategy[strategies[0]] else args.model
    run_info = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "golden_dataset": args.gd,
        "split": args.split,
        "model": sample_model,
        "model_arg": args.model,
        "judge_model": judge.model if judge else None,
        "guardrails_enabled": not args.no_guardrails,
        "output_guardrail": None if args.no_guardrails else (args.guardrail or RC16_OUTPUT_GUARDRAIL),
        "input_guardrail": None if args.no_guardrails else (args.input_guardrail or RC16_INPUT_GUARDRAIL),
        "chunking": args.chunking,
        "retrieval_mode": args.mode,
        "max_iterations": args.max_iterations,
        "prompt_strategies": strategies,
    }
    summary = {
        "run": run_info,
        "strategies": {
            s: {
                "n_cases": len(entries_by_strategy[s]),
                "metrics": strategy_metrics[s],
                "cases": strategy_cases[s],
            }
            for s in strategies
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.export:
        export_run(Path(args.export), summary, run_dir)

    print(format_table(strategy_metrics))
    print(f"\nWrote {out_dir / 'summary.json'}, {out_dir / 'summary.csv'} and {out_dir / 'per_case.csv'}")
    print(f"Raw traces: {run_dir}/<strategy>/<case-id>.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())