"""RC-21: eval/eval_prompts.py (tool-calling accuracy, first-attempt schema validity, run layout)."""

from __future__ import annotations

import json

import pytest

from eval import eval_prompts as ep
from eval.grounding_eval import RunRecord
from src.schemas import (
    INSUFFICIENT_EVIDENCE,
    BlockedDraft,
    DiagnosisOutput,
    RejectedAction,
    SessionTrace,
    TraceToolCall,
)

GD_PATH = "data/golden_dataset.json"
GD = json.loads(open(GD_PATH, encoding="utf-8").read())
HELD_OUT = [e for e in GD if e["split"] == "held_out"]


def make_trace(**kw):
    base = dict(session_id="s", user_input="x", model="m", max_iterations=3, started_at="t")
    base.update(kw)
    return SessionTrace(**base)


def call(name, args, iteration=1):
    return TraceToolCall(tool_name=name, arguments=args, output={}, is_error=False, iteration=iteration)


def entry_with(*calls):
    return {"expected_tool_calls": [{"tool_name": n, "arguments": a} for n, a in calls]}


# -- 1. Tool-Calling Accuracy --------------------------------------------------------------------


def test_tool_calls_match_as_a_multiset_ignoring_order():
    entry = entry_with(("parse_stack_trace", {"raw_log": "boom"}), ("lookup_error_code", {"code": "1", "service": "S"}))
    trace = make_trace(tool_calls=[call("lookup_error_code", {"service": "S", "code": "1"}),
                                   call("parse_stack_trace", {"raw_log": "boom"}, 2)])
    score = ep.score_tool_calls(entry, trace)
    assert score["tool_call_exact_match"] and score["tool_call_f1"] == 1.0


def test_extra_or_wrong_calls_lower_precision_and_recall():
    entry = entry_with(("lookup_error_code", {"code": "1", "service": "S"}))
    trace = make_trace(tool_calls=[call("lookup_error_code", {"code": "2", "service": "S"}),
                                   call("check_service_dependencies", {"service_name": "S"})])
    score = ep.score_tool_calls(entry, trace)
    assert not score["tool_call_exact_match"]
    assert score["tool_calls_matched"] == 0 and score["tool_call_precision"] == 0.0 and score["tool_call_recall"] == 0.0


def test_string_arguments_match_up_to_whitespace():
    log = "2026-11-14T12:10:53Z ERROR [S]\n\tat a.b(c.java:1)"
    entry = entry_with(("parse_stack_trace", {"raw_log": log}))
    pasted = make_trace(tool_calls=[call("parse_stack_trace", {"raw_log": "  " + log.replace("\t", "    ") + "\n"})])
    assert ep.score_tool_calls(entry, pasted)["tool_call_exact_match"]
    changed = make_trace(tool_calls=[call("parse_stack_trace", {"raw_log": log.replace("ERROR", "WARN")})])
    assert not ep.score_tool_calls(entry, changed)["tool_call_exact_match"]


# -- 2. JSON Schema Validity Rate (first attempt) -----------------------------------------------------


def test_first_attempt_schema_validity():
    accepted = make_trace(termination="final_answer", llm_calls=3)
    assert ep.first_attempt_schema_valid(accepted) is True

    invalid_then_fixed = make_trace(
        termination="final_answer", llm_calls=3,
        rejected=[RejectedAction(iteration=2, reason="final answer does not match the schema: x")])
    assert ep.first_attempt_schema_valid(invalid_then_fixed) is False

    blocked_then_capped = make_trace(
        termination="guardrail_blocked", llm_calls=3,
        blocked_drafts=[BlockedDraft(iteration=2, violations=["v"], draft={})])
    assert ep.first_attempt_schema_valid(blocked_then_capped) is True

    assert ep.first_attempt_schema_valid(make_trace(termination="iteration_cap", llm_calls=3)) is None


# -- case selection ---------------------------------------------------------------------------------------


def test_finetuned_model_is_never_evaluated_on_its_training_cases():
    entries = ep.load_entries(GD_PATH, "all")
    kept = ep._exclude_training_cases(entries, "finetuned_slm")
    assert kept and all(e["split"] == "held_out" for e in kept)
    assert ep._exclude_training_cases(entries, "base_slm") == entries


def test_few_shot_exemplar_cases_are_excluded_only_for_few_shot():
    entries = ep.load_entries(GD_PATH, "all")
    few = ep._exclude_exemplar_leakage(entries, "few_shot_strict_json")
    assert {e["id"] for e in entries} - {e["id"] for e in few} == set(ep.EXEMPLAR_CASES)
    assert ep._exclude_exemplar_leakage(entries, "zero_shot") == entries


# -- run layout -------------------------------------------------------------------------------------------


def test_resolve_run_id(tmp_path):
    assert ep.resolve_run_id(tmp_path, "my-run", from_runs=True) == "my-run"
    with pytest.raises(FileNotFoundError):
        ep.resolve_run_id(tmp_path, None, from_runs=True)
    for name in ("20261201T100000Z", "20261206T120000Z", "notes"):
        (tmp_path / name).mkdir()
    assert ep.resolve_run_id(tmp_path, None, from_runs=True) == "20261206T120000Z"
    new = ep.resolve_run_id(tmp_path, None, from_runs=False)
    assert new not in {"20261201T100000Z", "20261206T120000Z"} and new.endswith("Z")


def _save_abstentions(run_dir):
    for entry in HELD_OUT:
        output = DiagnosisOutput(status=INSUFFICIENT_EVIDENCE, proposed_root_cause=[], confidence_note="n",
                                 remediation_steps=[])
        trace = make_trace(termination="final_answer", llm_calls=1, final_status=INSUFFICIENT_EVIDENCE)
        ep.save_run_record(run_dir / "zero_shot" / f"{entry['id']}.json", RunRecord(entry["id"], output, trace), [])


def test_from_runs_rescore_writes_summaries_inside_the_run_folder(tmp_path, capsys):
    run_dir = tmp_path / "20261206T120000Z"
    _save_abstentions(run_dir)
    code = ep.main(["--gd", GD_PATH, "--out-dir", str(tmp_path), "--from-runs", "--no-judge",
                    "--prompt-strategy", "zero_shot"])
    assert code == 0
    for name in ("summary.json", "summary.csv", "per_case.csv"):
        assert (run_dir / name).exists()
        assert not (tmp_path / name).exists()
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["run"]["run_id"] == "20261206T120000Z"
    metrics = summary["strategies"]["zero_shot"]["metrics"]
    assert metrics["json_schema_validity_rate"] == 1.0
    assert "Tool-Calling Accuracy" in capsys.readouterr().out


def test_export_writes_metrics_and_raw_traces_to_one_file(tmp_path):
    _save_abstentions(tmp_path / "run1")
    out = tmp_path / "exported.json"
    code = ep.main(["--gd", GD_PATH, "--out-dir", str(tmp_path), "--run-id", "run1", "--from-runs", "--no-judge",
                    "--prompt-strategy", "zero_shot", "--export", str(out)])
    assert code == 0
    block = json.loads(out.read_text(encoding="utf-8"))["strategies"]["zero_shot"]
    assert block["metrics"]["json_schema_validity_rate"] == 1.0
    assert set(block["traces"]) == {e["id"] for e in HELD_OUT}
    assert all("trace" in t and "output" in t for t in block["traces"].values())


def test_from_runs_without_saved_runs_fails_cleanly(tmp_path):
    assert ep.main(["--gd", GD_PATH, "--out-dir", str(tmp_path), "--from-runs", "--no-judge"]) == 2
