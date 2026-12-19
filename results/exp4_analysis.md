# Experiment 4: Analysis, Trade-Offs, and Case Studies

This document synthesizes the 3-tier `held_out` evaluation (`n = 16`: `8` seen_scenario, `4` new_sub_cause, `4` out_of_scope; guardrails ON; `header` + `hybrid` retrieval; judge `gemini-3.5-flash-lite`). Auto-generated metric tables live in [`results/exp4_models.md`](exp4_models.md) and per-case evidence tables for the fine-tuned model live in [`results/grounding_finetuned.md`](grounding_finetuned.md).

![Experiment 4: Model Tier Quality, Grounding, and Latency Comparison](charts/exp4_model_comparison.png)

## Executive Summary

1. **Fine-tuning reduced over-abstention and improved claim grounding, without improving overall cause accuracy:** Compared to Base SLM (`few_shot_strict_json`), QLoRA Fine-Tuned SLM v2 (`zero_shot`) cut **False Abstention Rate from `0.917` to `0.667`** (diagnosing 4/12 in-scope cases vs. 1/12 for Base SLM) and raised **Claim Support Rate from `0.500` to `0.667`** (6/9 claims supported vs. 1/2), while keeping **1.000 Snippet Fidelity** and **1.000 Abstention Accuracy** on all 4 out-of-scope cases. However, **Diagnosis Cause Accuracy stayed at `0.083`**—identical to Base SLM—and **Tool-Calling Accuracy (`0.125` vs. `0.063`)** reflects a single-case difference (`2/16` vs. `1/16`) at `n = 16`.
2. **v1 vs. v2 trade-off (cause accuracy vs. grounding):** Fine-Tuned SLM v1 (`3` epochs, GGUF) reached slightly higher **Cause Accuracy (`0.125`)** and lower **False Abstention (`0.583`)**, but with **`0.000` Claim Support Rate** (0/10 claims supported—hollow evidence passing the guardrail). Fine-Tuned SLM v2 (`1.5` epochs, `bnb-4bit`) reversed that grounding failure (`0.667` Claim Support) at the cost of fewer diagnoses (`4/12` vs. `5/12`) and `0.083` Cause Accuracy.
3. **A substantial gap remains vs. the Commercial LLM:** `gemini-3.5-flash-lite` (`few_shot_strict_json`) still leads clearly on **Diagnosis Cause Accuracy (`0.500`)**, **Claim Support Rate (`0.846`)**, and **Tool-Call F1 (`0.533` vs. `0.373`)**, mainly because the 7B SLMs frequently pass imprecise arguments to `lookup_error_code` (receiving `unknown_code`) or hit the 3-iteration guardrail cap.

## QLoRA Fine-Tuning Progression (v1 vs. v2)

![Experiment 4: QLoRA Training and Validation Loss Curves](charts/exp4_finetune_loss.png)

- **v1 (`3` epochs, `60` steps, `results/finetune_training_log.json`):** Trained on 160 adaptation traces (32 validation) with `lora_r=16`, `lora_alpha=32`, `lr=2e-4`. Validation loss dropped from `0.634` pre-train to **`0.149` at step 20 (epoch 1.0)**, then climbed to **`0.203` at step 60** while training loss fell to `0.124`—indicating overfitting after epoch 1.
- **v2 (`1.5` epochs, `30` steps, `results/finetune_v2_training_log.json`):** Reduced learning rate to `1.5e-4`, increased `warmup_ratio` (`0.1`) and `weight_decay` (`0.05`), and enabled `load_best_model_at_end=True`. Validation loss decreased monotonically through step 30 (**`0.161`**), avoiding the v1 overfitting tail.
- **Untested hypothesis (quantization vs. training):** Because v2 changed both the training schedule/hyperparameters and the serving format (`bnb-4bit` in Python/Transformers vs. v1's GGUF export in `llama-server`), we cannot isolate from this experiment alone how much of v2's Claim Support gain (`0.000 → 0.667`) came from avoiding overfitting versus avoiding GGUF quantization mismatch.

## Latency, Cost, and Deployment Trade-Offs

| Dimension | Commercial LLM (`gemini-3.5-flash-lite`) | Base SLM (`qwen2.5:7b-instruct-q4_K_M`) | Fine-Tuned SLM v1 (GGUF) | Fine-Tuned SLM v2 (`bnb-4bit`) |
|---|---|---|---|---|
| **Prompt Overhead** | High (`few_shot_strict_json`) | High (`few_shot_strict_json`) | Low (`zero_shot`) | Low (`zero_shot`) |
| **Serving Runtime** | Cloud API (`--rpm 12` + 503 retries) | Local Ollama (`llama.cpp`) | Local Ollama (`llama-server` GGUF) | Colab T4 (`bnb-4bit` Transformers) |
| **Avg Latency / Case** | `13.599s` (`14.335s` median) | `15.455s` | `12.583s` | `58.989s` |
| **Marginal API Cost** | Per-token billing + rate limits | \$0 (local hardware) | \$0 inference | \$0 inference (~44 min T4 training) |
| **Data Privacy** | Logs sent to external API | Fully local | Fully local | Local once exported |

- **Latency comparability caveat:** Latency numbers are **not** apples-to-apples across tiers because the serving stacks differ (`--rpm 12` throttling and 503 retries on the Commercial API vs. local `llama.cpp` vs. Colab T4 `bnb-4bit`).
- **Untested hypothesis (v2 GGUF latency):** Fine-Tuned SLM v2 removes few-shot prompt tokens via `zero_shot`, and v1 demonstrated `12.583s/case` in Ollama GGUF; however, v2 itself was never benchmarked in GGUF, so whether a GGUF export of v2 would match v1's latency or outperform the API remains an untested hypothesis.

## Qualitative Before/After Case Studies

Compare [`results/grounding_finetuned.md`](grounding_finetuned.md) with [`results/grounding_base_slm.md`](grounding_base_slm.md) and [`results/grounding_commercial_guardrails.md`](grounding_commercial_guardrails.md):

### 1. `INC-001` (`seen_scenario` — PostgreSQL `53300` Connection Pool Exhaustion)
- **Base SLM (`few_shot_strict_json`):** Abstained (`INSUFFICIENT_EVIDENCE`).
- **Commercial LLM (`few_shot_strict_json`):** Terminated with `invalid_output` (`INSUFFICIENT_EVIDENCE`) after 3 LLM calls.
- **Fine-Tuned SLM v2 (`zero_shot`):** **`DIAGNOSED`** (`final_answer`, `½` cause accuracy, `1/2` claims supported). Retrieved `RUNBOOK-PG-01#Common-Error-Signatures` and `RUNBOOK-PG-01#Service-Overview`, executed `lookup_error_code` (`max_connections_limit=100`, `superuser_reserved_connections=3`), and surfaced connection pool exhaustion—outperforming both Base SLM and Commercial LLM on this case.

### 2. `INC-038` (`new_sub_cause` — AuthService Expired Upstream TLS Certificate)
- **Base SLM:** Abstained (`INSUFFICIENT_EVIDENCE`).
- **Fine-Tuned SLM v2:** **`DIAGNOSED`** (`final_answer`, `½` cause accuracy, `1/2` claims supported), citing `RUNBOOK-API-03#Root-Cause-Analysis` for `APIGateway` rejecting HTTPS connections due to an expired upstream `AuthService` certificate. (v1 reached `✓` cause accuracy here, but with `0/2` supported claims.)

### 3. `INC-036` (`new_sub_cause` — AuthService JWKS Key Rotation Cache Mismatch)
- **Base SLM:** `DIAGNOSED` (`✓` cause accuracy, `✗ (1/2)` claims supported).
- **Fine-Tuned SLM v2:** `DIAGNOSED` with **`✓ (2/2)` claims supported**, matching the Commercial LLM's `✓ (2/2)` grounding score on this case, though the rubric/judge penalized missing the exact invalidation detail (`✗` cause accuracy).

### 4. `INC-004` (`seen_scenario` — PostgreSQL Deadlock `40P01`)
- **Base SLM:** Abstained (`INSUFFICIENT_EVIDENCE`).
- **Fine-Tuned SLM v2:** Diagnosed (`2/3` claims supported), breaking through Base SLM's abstention, but passed `DeadlockDetected` instead of `40P01` to `lookup_error_code` (returning `unknown_code`), whereas the Commercial LLM looked up `40P01` directly and achieved `✓` cause accuracy with `2/2` claims supported.

## Remaining Limitations & Next Steps

1. **Tool-argument precision (`lookup_error_code`):** In `INC-004`, `INC-036`, and `INC-038`, Fine-Tuned SLM v2 passed exception names or generic strings rather than exact catalog error codes, producing `unknown_code` outputs that weaken claim support and cause accuracy.
2. **Guardrail rejections within 3 iterations:** 7 of 12 in-scope cases in v2 still terminated via `guardrail_blocked` (5) or `invalid_output` (2). Exporting v2 to GGUF for local latency benchmarking and addressing `unknown_code` argument habits in training data are the main next steps.
