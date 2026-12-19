"""Generate presentation-ready matplotlib PNG charts for Experiments 1–4.

Reads structured JSON evaluation outputs in ``results/`` and writes PNG
charts into ``results/charts/``:

1. ``exp1_retrieval.png``          — Recall@3 & Section-Anchor Hit Rate@3
2. ``exp2_guardrails_ablation.png`` — Guardrails OFF vs. ON (Commercial LLM)
3. ``exp3_prompt_gains.png``        — Zero-Shot vs. Few-Shot + Strict-JSON (Base SLM)
4. ``exp4_model_comparison.png``    — 3-tier comparison (Metrics + Latency)
5. ``exp4_finetune_loss.png``       — QLoRA training & validation loss curves

Usage:
    python -m eval.plot_results
    python -m eval.plot_results --results-dir results --out-dir results/charts
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_RESULTS_DIR = Path("results")
DEFAULT_OUT_DIR = Path("results/charts")

# Colorblind-friendly palette
BLUE = "#2563EB"
TEAL = "#0D9488"
AMBER = "#D97706"
SLATE = "#64748B"
RED = "#DC2626"
PURPLE = "#7C3AED"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
        }
    )


def _clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _annotate_bars(
    ax: plt.Axes,
    bars: Any,
    fmt: str = "{:.3f}",
    fontsize: float = 8.5,
    offset: float = 0.015,
    na_indices: set[int] | None = None,
) -> None:
    na_indices = na_indices or set()
    for idx, bar in enumerate(bars):
        h = bar.get_height()
        label = "n/a" if idx in na_indices else fmt.format(h)
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + offset,
            label,
            ha="center",
            va="bottom",
            fontsize=fontsize,
            color="#1E293B",
        )


def plot_exp1_retrieval(results_dir: Path, out_dir: Path) -> Path:
    """Exp 1: Retrieval Recall@3 & Section-Anchor Hit Rate across 4 configs."""
    data = json.loads((results_dir / "exp1_retrieval.json").read_text(encoding="utf-8"))
    summary = data["summary"]

    label_map = {
        "naive_dense": "Naive\n+ Dense",
        "header_dense": "Header\n+ Dense",
        "naive_hybrid": "Naive\n+ Hybrid",
        "header_hybrid": "Header\n+ Hybrid",
    }
    configs = [label_map.get(row["config"], row["config"]) for row in summary]
    recall_at_3 = [float(row["recall_at_3"]) for row in summary]
    anchor_hit = [float(row["anchor_hit_rate_at_3"]) for row in summary]

    x = np.arange(len(configs))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    b1 = ax.bar(x - width / 2, recall_at_3, width, label="Recall@3", color=BLUE)
    b2 = ax.bar(
        x + width / 2,
        anchor_hit,
        width,
        label="Section-Anchor Hit Rate@3",
        color=TEAL,
    )

    _annotate_bars(ax, b1, fmt="{:.3f}", offset=0.018)
    _annotate_bars(ax, b2, fmt="{:.3f}", offset=0.018)

    ax.set_xticks(x)
    ax.set_xticklabels(configs)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Experiment 1: Retrieval Recall@3 vs. Section-Anchor Hit Rate@3")
    ax.legend(loc="upper right")
    _clean_spines(ax)

    fig.text(
        0.5,
        0.01,
        "Note: Naive 500-char chunks carry section_anchor='naive_chunk', so Section-Anchor Hit Rate@3 is 0.000 by design (n=32 in-scope).",
        ha="center",
        fontsize=8.5,
        color="#475569",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out_path = out_dir / "exp1_retrieval.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_exp2_guardrails(results_dir: Path, out_dir: Path) -> Path:
    """Exp 2: Guardrail blocking ablation on Commercial LLM (held_out, n=16)."""
    no_g = json.loads(
        (results_dir / "grounding_commercial_no_guardrail.json").read_text(encoding="utf-8")
    )["sets"]["held_out"]["metrics"]
    with_g = json.loads(
        (results_dir / "grounding_commercial_guardrails.json").read_text(encoding="utf-8")
    )["sets"]["held_out"]["metrics"]

    metrics = [
        ("Cause\nAccuracy", "cause_accuracy"),
        ("Snippet\nFidelity", "snippet_fidelity"),
        ("Claim\nSupport", "claim_support_rate"),
        ("False\nAbstention", "false_abstention_rate"),
        ("Guardrail\nCatch Rate", "guardrail_catch_rate"),
    ]
    labels = [m[0] for m in metrics]
    vals_off = [float(no_g[m[1]] or 0.0) for m in metrics]
    vals_on = [float(with_g[m[1]] or 0.0) for m in metrics]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    b1 = ax.bar(x - width / 2, vals_off, width, label="Guardrails OFF", color=SLATE)
    b2 = ax.bar(x + width / 2, vals_on, width, label="Guardrails ON (RC-16)", color=BLUE)

    _annotate_bars(ax, b1, fmt="{:.3f}", offset=0.018)
    _annotate_bars(ax, b2, fmt="{:.3f}", offset=0.018)

    claim_diff = float(with_g["claim_support_rate"]) - float(no_g["claim_support_rate"])
    catch_diff = float(with_g["guardrail_catch_rate"]) - float(no_g["guardrail_catch_rate"])
    abst_diff = float(with_g["false_abstention_rate"]) - float(no_g["false_abstention_rate"])

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Experiment 2: Guardrail Blocking Ablation (Commercial LLM, held_out n=16)")
    ax.legend(loc="upper right")
    _clean_spines(ax)

    fig.text(
        0.5,
        0.01,
        f"Nov 26 run, pre-RC-20 agent code. Guardrails ON: Claim Support {claim_diff:+.3f}, "
        f"Catch Rate {catch_diff:+.3f}, False Abstention {abst_diff:+.3f}.",
        ha="center",
        fontsize=8.5,
        color="#475569",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out_path = out_dir / "exp2_guardrails_ablation.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_exp3_prompts(results_dir: Path, out_dir: Path) -> Path:
    """Exp 3: Zero-Shot vs. Few-Shot + Strict-JSON gains on Base SLM."""
    summary = json.loads(
        (results_dir / "runs/20261208T080000Z/summary.json").read_text(encoding="utf-8")
    )["strategies"]
    zs = summary["zero_shot"]["metrics"]
    fs = summary["few_shot_strict_json"]["metrics"]

    metrics = [
        ("JSON Valid\n(1st Attempt)", "json_schema_validity_rate"),
        ("Tool-Call\nF1 (micro)", "tool_call_f1_micro"),
        ("Tool Acc\n(exact)", "tool_calling_accuracy"),
        ("Claim\nSupport", "claim_support_rate"),
        ("Cause\nAccuracy", "cause_accuracy"),
        ("False\nAbstention", "false_abstention_rate"),
    ]
    labels = [m[0] for m in metrics]
    vals_zs = [float(zs[m[1]] or 0.0) for m in metrics]
    vals_fs = [float(fs[m[1]] or 0.0) for m in metrics]
    zs_na = {i for i, m in enumerate(metrics) if zs[m[1]] is None}

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9.8, 5.0))
    b1 = ax.bar(x - width / 2, vals_zs, width, label="Zero-Shot (n=40)", color=SLATE)
    b2 = ax.bar(
        x + width / 2,
        vals_fs,
        width,
        label="Few-Shot + Strict-JSON (n=38)",
        color=TEAL,
    )

    _annotate_bars(ax, b1, fmt="{:.3f}", offset=0.018, na_indices=zs_na)
    _annotate_bars(ax, b2, fmt="{:.3f}", offset=0.018)

    json_diff = float(fs["json_schema_validity_rate"]) - float(zs["json_schema_validity_rate"])
    f1_diff = float(fs["tool_call_f1_micro"]) - float(zs["tool_call_f1_micro"])
    fs_false_abst = float(fs["false_abstention_rate"])

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Experiment 3: Prompt Strategy Gains on Base SLM (Qwen-2.5-7B-Instruct)")
    ax.legend(loc="upper left")
    _clean_spines(ax)

    fig.text(
        0.5,
        0.01,
        f"Few-Shot + Strict-JSON improves JSON validity ({json_diff:+.3f}) and Tool F1 ({f1_diff:+.3f}), "
        f"but False Abstention remains {fs_false_abst:.3f}.",
        ha="center",
        fontsize=8.5,
        color="#475569",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out_path = out_dir / "exp3_prompt_gains.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_exp4_models(results_dir: Path, out_dir: Path) -> Path:
    """Exp 4: Tier comparison across accuracy metrics and latency (incl. FT v1 & v2)."""
    data = json.loads((results_dir / "exp4_models.json").read_text(encoding="utf-8"))
    tiers_data = data["tiers"]

    tiers = [
        ("commercial", "Commercial LLM\n(gemini-3.5-flash-lite)", BLUE),
        ("base_slm", "Base SLM\n(qwen2.5:7b)", SLATE),
        ("finetuned_slm_v1", "Fine-Tuned SLM v1\n(QLoRA 3-ep GGUF)", PURPLE),
        ("finetuned_slm", "Fine-Tuned SLM v2\n(QLoRA 1.5-ep bnb-4bit)", AMBER),
    ]
    metrics = [
        ("Tool-Calling\nAccuracy", "tool_calling_accuracy"),
        ("Diagnosis Cause\nAccuracy", "cause_accuracy"),
        ("Claim Support\nRate", "claim_support_rate"),
        ("Abstention\nAccuracy", "abstention_accuracy"),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.2, 5.6), gridspec_kw={"width_ratios": [2.5, 1.1]}
    )

    x = np.arange(len(metrics))
    width = 0.20
    for idx, (key, label, color) in enumerate(tiers):
        m = tiers_data[key]["metrics"]
        vals = [float(m[mk] or 0.0) for _, mk in metrics]
        offset = (idx - 1.5) * width
        bars = ax1.bar(x + offset, vals, width, label=label, color=color)
        _annotate_bars(ax1, bars, fmt="{:.3f}", fontsize=7.5, offset=0.015)

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in metrics])
    ax1.set_ylim(0, 1.22)
    ax1.set_ylabel("Score (0.0 – 1.0)")
    ax1.set_title("Exp 4: Model Tier Quality & Grounding (held_out, n=16)")
    ax1.legend(loc="upper left", fontsize=8.0, ncol=2)
    _clean_spines(ax1)

    # Latency panel with explicit comparability caveat
    lat_labels = ["Comm.\nLLM", "Base\nSLM", "FT SLM\nv1", "FT SLM\nv2"]
    lat_vals = [float(tiers_data[k]["metrics"]["avg_latency_sec"]) for k, _, _ in tiers]
    lat_colors = [c for _, _, c in tiers]

    lx = np.arange(len(lat_labels))
    lbars = ax2.bar(lx, lat_vals, width=0.52, color=lat_colors)
    _annotate_bars(ax2, lbars, fmt="{:.1f}s", fontsize=8.5, offset=1.2)
    ax2.set_xticks(lx)
    ax2.set_xticklabels(lat_labels)
    ax2.set_ylim(0, max(lat_vals) * 1.32)
    ax2.set_ylabel("Avg Latency per Case (s)")
    ax2.set_title("Operational Latency*")
    _clean_spines(ax2)

    ax2.text(
        0.03,
        0.97,
        "*Not apples-to-apples:\n"
        "• Comm.: --rpm 12 + 503 retries\n"
        "• Base & FT v1: local Ollama\n"
        "• FT v2: Colab T4 (bnb-4bit)",
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=7.6,
        color="#334155",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )

    fig.tight_layout()
    out_path = out_dir / "exp4_model_comparison.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_exp4_loss(results_dir: Path, out_dir: Path) -> Path:
    """Exp 4: QLoRA training & validation loss curve from finetune_training_log.json."""
    v1 = json.loads(
        (results_dir / "finetune_training_log.json").read_text(encoding="utf-8")
    )
    v2_path = results_dir / "finetune_v2_training_log.json"
    v2 = json.loads(v2_path.read_text(encoding="utf-8")) if v2_path.exists() else None

    ncols = 2 if v2 is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.2 * ncols, 4.8), sharey=True)
    if ncols == 1:
        axes = [axes]

    def _plot_run(ax: plt.Axes, log_data: dict[str, Any], title: str) -> None:
        steps = [p["step"] for p in log_data["train_history"]]
        train_loss = [p["loss"] for p in log_data["train_history"]]
        eval_steps = [0] + [p["step"] for p in log_data["eval_history"]]
        eval_loss = [log_data["summary"]["pre_train_eval_loss"]] + [
            p["eval_loss"] for p in log_data["eval_history"]
        ]

        ax.plot(steps, train_loss, color=BLUE, linewidth=1.8, label="Train Loss")
        ax.plot(
            eval_steps,
            eval_loss,
            color=RED,
            marker="o",
            markersize=5,
            linewidth=2.0,
            label="Validation Loss",
        )

        best_idx = int(np.argmin(eval_loss))
        best_step = eval_steps[best_idx]
        best_val = eval_loss[best_idx]
        ax.scatter([best_step], [best_val], color=TEAL, s=75, zorder=5)
        if best_step >= max(steps) * 0.6:
            text_x = best_step - max(steps) * 0.36
        else:
            text_x = best_step + max(steps) * 0.08
        ax.annotate(
            f"Best val: {best_val:.3f}\n(step {best_step})",
            xy=(best_step, best_val),
            xytext=(text_x, best_val + 0.14),
            arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.2},
            fontsize=8.5,
            fontweight="bold",
            color=TEAL,
        )

        ax.set_title(title)
        ax.set_xlabel("Optimizer Step")
        ax.set_ylim(0, 0.85)
        ax.legend(loc="upper right")
        _clean_spines(ax)

    _plot_run(axes[0], v1, "QLoRA v1 (3 Epochs, 60 Steps)")
    axes[0].set_ylabel("Cross-Entropy Loss (Assistant Turns)")
    if v2 is not None:
        _plot_run(axes[1], v2, "QLoRA v2 (1.5 Epochs, 30 Steps)")

    fig.suptitle("Experiment 4: QLoRA Fine-Tuning Loss Curves (Qwen-2.5-7B-Instruct)", y=0.99, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path = out_dir / "exp4_finetune_loss.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_all_charts(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> list[Path]:
    """Generate all Experiment 1–4 PNG charts and return their file paths."""
    _apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_exp1_retrieval(results_dir, out_dir),
        plot_exp2_guardrails(results_dir, out_dir),
        plot_exp3_prompts(results_dir, out_dir),
        plot_exp4_models(results_dir, out_dir),
        plot_exp4_loss(results_dir, out_dir),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Experiment 1–4 PNG charts.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    paths = generate_all_charts(results_dir=args.results_dir, out_dir=args.out_dir)
    for p in paths:
        print(f"Generated {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
