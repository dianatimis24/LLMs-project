"""Unit tests for eval/eval_models.py (RC-27)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from eval import eval_models
from eval.eval_prompts import load_run_record


SAMPLE_TRACE = Path("results/grounding_runs/commercial_guardrails/INC-001.json")


def test_load_held_out_entries_and_subsets_align():
    entries = eval_models.load_held_out_entries()
    subsets, case_to_subset = eval_models.load_held_out_subsets()

    assert len(entries) == 16
    assert set(subsets.keys()) == set(eval_models.SUBSET_ORDER)
    assert len(subsets["seen_scenario"]) == 8
    assert len(subsets["new_sub_cause"]) == 4
    assert len(subsets["out_of_scope"]) == 4
    assert {e["id"] for e in entries} == set(case_to_subset.keys())


def test_compute_trace_latency_uses_iso_timestamps(tmp_path: Path):
    base = load_run_record(SAMPLE_TRACE)
    updated_trace = base.trace.model_copy(
        update={
            "started_at": "2026-12-15T10:00:00+00:00",
            "finished_at": "2026-12-15T10:00:04.500000+00:00",
        }
    )
    rec = eval_models.RunRecord(case_id=base.case_id, output=base.output, trace=updated_trace)
    assert eval_models.compute_trace_latency_sec(tmp_path / "missing.json", rec) == 4.5


def test_enrich_preserves_cached_judge_verdicts_and_adds_tool_metrics():
    entries = eval_models.load_held_out_entries()
    inc001 = next(e for e in entries if e["id"] == "INC-001")
    rec = load_run_record(SAMPLE_TRACE)
    cached_by_id, _ = eval_models.load_cached_case_scores(
        Path("results/grounding_commercial_guardrails.json")
    )
    cached = cached_by_id["INC-001"]

    enriched = eval_models.enrich_or_score_case(
        inc001,
        rec,
        SAMPLE_TRACE,
        subset="seen_scenario",
        cached_case=cached,
        judge=None,
    )
    assert enriched["judge_score"] == cached["judge_score"]
    assert enriched["claims_supported"] == cached["claims_supported"]
    assert enriched["held_out_subset"] == "seen_scenario"
    assert "tool_call_f1" in enriched
    assert "schema_valid_first_attempt" in enriched
    assert enriched["latency_sec"] is not None


def test_from_runs_consolidates_repo_artifacts_and_writes_outputs(tmp_path: Path):
    rc = eval_models.main(["--from-runs", "--out-dir", str(tmp_path)])
    assert rc == 0

    json_path = tmp_path / "exp4_models.json"
    csv_path = tmp_path / "exp4_models.csv"
    md_path = tmp_path / "exp4_models.md"
    assert json_path.exists() and csv_path.exists() and md_path.exists()

    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["n_held_out"] == 16
    assert list(report["tiers"].keys()) == ["commercial", "base_slm", "finetuned_slm"]

    for tier_data in report["tiers"].values():
        assert tier_data["metrics"]["n_cases"] == 16
        assert tier_data["metrics"]["tool_call_f1_micro"] is not None
        assert tier_data["metrics"]["json_schema_validity_rate"] is not None
        assert set(tier_data["stratified"].keys()) == set(eval_models.SUBSET_ORDER)
        assert "cause_accuracy_seen_minus_new" in tier_data["generalization_gap"]

    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 12