"""Tests for eval/plot_results.py chart generation."""

from __future__ import annotations

from pathlib import Path

from eval.plot_results import generate_all_charts

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def test_generate_all_charts_creates_expected_pngs(tmp_path: Path) -> None:
    paths = generate_all_charts(results_dir=RESULTS_DIR, out_dir=tmp_path)
    expected = {
        "exp1_retrieval.png",
        "exp2_guardrails_ablation.png",
        "exp3_prompt_gains.png",
        "exp4_model_comparison.png",
        "exp4_finetune_loss.png",
    }
    assert {p.name for p in paths} == expected
    for p in paths:
        assert p.exists()
        assert p.stat().st_size > 10_000
