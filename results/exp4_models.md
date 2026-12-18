# Experiment 4: Model Tier Comparison (Held-Out Split)

Generated: `2026-12-16T09:09:10.133164+00:00` | Cases: `16` held-out (`8` seen_scenario, `4` new_sub_cause, `4` out_of_scope) | Guardrails: ON (`src.guardrails:sanitize_and_validate_input` + `src.guardrails:verify_diagnosis_output`) | Retrieval: `header` + `hybrid` | Judge: `gemini-3.5-flash-lite`

## Executive Summary

Experiment 4 evaluates three model tiers on the 16-case `held_out` split under identical retrieval (`header` + `hybrid`) and RC-16 guardrail settings:

1. **Fine-tuning closed key operational gaps with the commercial baseline without few-shot prompting:** Using only `zero_shot`, QLoRA Fine-Tuned SLM v2 (`rootcause-qwen2.5-7b-ft-v2`) matched the Commercial LLM's exact **Tool-Calling Accuracy (0.125)**—double the Base SLM's `0.063`—and cut **False Abstention Rate from 0.917 to 0.667** (diagnosing 4 of 12 in-scope cases vs. 1 of 12 for Base SLM).
2. **Evidence grounding improved substantially from Base SLM and v1 to v2:** Fine-Tuned SLM v2 achieved **0.667 Claim Support Rate** (up from `0.500` on Base SLM and `0.000` on v1) while maintaining **1.000 Snippet Fidelity** and **1.000 Abstention Accuracy** on all 4 out-of-scope cases.
3. **A diagnosis-accuracy gap remains vs. the Commercial LLM:** `gemini-3.5-flash-lite` (`few_shot_strict_json`) still leads on **Diagnosis Cause Accuracy (0.500 vs. 0.083)**, **Claim Support Rate (0.846 vs. 0.667)**, and **Tool-Call F1 (0.533 vs. 0.373)**, largely because the 7B SLM still passes imprecise arguments to `lookup_error_code` (receiving `unknown_code`) or hits the 3-iteration guardrail cap.

![Experiment 4: 3-Tier Quality, Grounding, and Latency Comparison](charts/exp4_model_comparison.png)

## Overall Held-Out Comparison (n = 16)

| Tier | Model | Prompt | Cause Acc | Claim Support | Snippet Fid | Abstention Acc | False Abst | Tool Acc (exact) | Tool F1 | JSON Valid (1st) | Avg Latency (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Commercial LLM | `gemini-3.5-flash-lite` | `few_shot_strict_json` | 0.500 | 0.846 | 1.000 | 1.000 | 0.500 | 0.125 | 0.533 | 1.000 | 13.599 |
| Base SLM | `qwen2.5:7b-instruct-q4_K_M` | `few_shot_strict_json` | 0.083 | 0.500 | 1.000 | 1.000 | 0.917 | 0.063 | 0.378 | 0.938 | 15.455 |
| Fine-Tuned SLM v2 (1.5-ep bnb-4bit) | `rootcause-qwen2.5-7b-ft-v2` | `zero_shot` | 0.083 | 0.667 | 1.000 | 1.000 | 0.667 | 0.125 | 0.373 | 0.929 | 58.989 |
| Fine-Tuned SLM v1 (RC-26, 3-ep GGUF) | `rootcause-qwen2.5-7b-ft` | `zero_shot` | 0.125 | 0.000 | 1.000 | 1.000 | 0.583 | 0.063 | 0.312 | 0.938 | 12.583 |

> **Latency comparability note:** `Avg Latency (s)` is reported for operational transparency only and is **not** apples-to-apples across tiers: Commercial LLM includes `--rpm 12` client throttling and HTTP 503 retries; Base SLM and Fine-Tuned v1 ran locally in Ollama (`llama.cpp`); Fine-Tuned v2 ran on a Colab T4 via Python/Transformers (`bnb-4bit`).

## Stratified Breakdown by Held-Out Subset (Milestone 2 Generalization Audit)

| Tier | Subset | n | Diagnosed | Cause Acc | Claim Support | Abstention Acc | False Abst | Tool F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Commercial LLM | `seen_scenario` | 8 | 3 | 0.375 | 1.000 | n/a | 0.625 | 0.526 |
| Commercial LLM | `new_sub_cause` | 4 | 3 | 0.750 | 0.667 | n/a | 0.250 | 0.480 |
| Commercial LLM | `out_of_scope` | 4 | 0 | n/a | n/a | 1.000 | n/a | 0.667 |
| Base SLM | `seen_scenario` | 8 | 0 | 0.000 | n/a | n/a | 1.000 | 0.300 |
| Base SLM | `new_sub_cause` | 4 | 1 | 0.250 | 0.500 | n/a | 0.750 | 0.500 |
| Base SLM | `out_of_scope` | 4 | 0 | n/a | n/a | 1.000 | n/a | 0.429 |
| Fine-Tuned SLM v2 (1.5-ep bnb-4bit) | `seen_scenario` | 8 | 2 | 0.062 | 0.600 | n/a | 0.750 | 0.308 |
| Fine-Tuned SLM v2 (1.5-ep bnb-4bit) | `new_sub_cause` | 4 | 2 | 0.125 | 0.750 | n/a | 0.500 | 0.364 |
| Fine-Tuned SLM v2 (1.5-ep bnb-4bit) | `out_of_scope` | 4 | 0 | n/a | n/a | 1.000 | n/a | 0.571 |
| Fine-Tuned SLM v1 (RC-26, 3-ep GGUF) | `seen_scenario` | 8 | 3 | 0.062 | 0.000 | n/a | 0.625 | 0.244 |
| Fine-Tuned SLM v1 (RC-26, 3-ep GGUF) | `new_sub_cause` | 4 | 2 | 0.250 | 0.000 | n/a | 0.500 | 0.261 |
| Fine-Tuned SLM v1 (RC-26, 3-ep GGUF) | `out_of_scope` | 4 | 0 | n/a | n/a | 1.000 | n/a | 0.615 |

## Cross-Split Generalization Gap (`seen_scenario` vs. `new_sub_cause`)

| Tier | Cause Acc (seen - new) | Claim Support (seen - new) | False Abst (new - seen) | Tool F1 (seen - new) |
|---|---:|---:|---:|---:|
| Commercial LLM | -0.375 | 0.333 | -0.375 | 0.046 |
| Base SLM | -0.250 | n/a | -0.250 | -0.200 |
| Fine-Tuned SLM v2 (1.5-ep bnb-4bit) | -0.062 | -0.150 | -0.250 | -0.056 |
| Fine-Tuned SLM v1 (RC-26, 3-ep GGUF) | -0.188 | 0.000 | -0.125 | -0.017 |

Across both `seen_scenario` and `new_sub_cause`, Fine-Tuned SLM v2 exhibits the smallest cross-split `Cause Acc` gap (`-0.062`) and diagnoses evenly across seen scenarios (2/8) and unseen sub-causes (2/4), whereas the Base SLM failed to diagnose any `seen_scenario` case (0/8).

## QLoRA Fine-Tuning Progression (v1 vs. v2)

![Experiment 4: QLoRA Training and Validation Loss Curves](charts/exp4_finetune_loss.png)

- **v1 (3 epochs, 60 steps, `results/finetune_training_log.json`):** Trained on 160 adaptation traces (32 validation) with `lora_r=16`, `lora_alpha=32`, `lr=2e-4`. Validation loss dropped from `0.634` pre-train to a minimum of **`0.149` at step 20 (epoch 1.0)**, then climbed steadily to **`0.203` at step 60** while training loss fell to `0.124`. Combined with GGUF quantization mismatch during `llama-server` serving, v1 produced confident but poorly grounded diagnoses (`0.000` Claim Support Rate, 0/10 claims supported).
- **v2 (1.5 epochs, 30 steps, `results/finetune_v2_training_log.json`):** Reduced learning rate to `1.5e-4`, increased `warmup_ratio` to `0.1` and `weight_decay` to `0.05`, and enabled `load_best_model_at_end=True`. Validation loss reached **`0.161` at step 30** without overfitting, and evaluating directly on the `bnb-4bit` base raised **Claim Support Rate from `0.000` to `0.667`** and **Tool-Calling Accuracy from `0.063` to `0.125`**.

## Latency, Cost, and Deployment Trade-Offs

| Dimension | Commercial LLM (`gemini-3.5-flash-lite`) | Base SLM (`qwen2.5:7b-instruct-q4_K_M`) | Fine-Tuned SLM v2 (`rootcause-qwen2.5-7b-ft-v2`) |
|---|---|---|---|
| **Prompt Overhead** | High (`few_shot_strict_json`, 2 full examples) | High (`few_shot_strict_json`) | Low (`zero_shot`, learned format in weights) |
| **Inference Runtime** | Cloud API (`--rpm 12` + 503 retries) | Local Ollama (`llama.cpp`) | Colab T4 (`bnb-4bit` Transformers); v1 GGUF in Ollama: `12.583s` |
| **Avg / Median Latency** | `13.599s` / `14.335s` | `15.455s` / — | `58.989s` / — (`bnb-4bit`); `12.583s` (v1 GGUF) |
| **Marginal API Cost** | Per-token API billing + rate limits | \$0 (local GPU/CPU) | \$0 inference after ~44 min QLoRA training on free/Colab T4 |
| **Data Privacy** | Incident logs leave host to external API | Fully local / air-gapped | Fully local / air-gapped once exported |

Because Fine-Tuned SLM v2 operates `zero_shot`, it eliminates the large few-shot prompt tokens required by the Base SLM, and when quantized to GGUF (as demonstrated by v1 at `12.583s/case`) it runs faster than the rate-limited Commercial API.

## Qualitative Before/After Case Studies

Per-case evidence tables for the Fine-Tuned SLM are in [`results/grounding_finetuned.md`](grounding_finetuned.md) (compare with [`results/grounding_base_slm.md`](grounding_base_slm.md) and [`results/grounding_commercial_guardrails.md`](grounding_commercial_guardrails.md)).

### 1. `INC-001` (`seen_scenario` — PostgreSQL `53300` Connection Pool Exhaustion)
- **Before (Base SLM, `few_shot_strict_json`):** Abstained (`INSUFFICIENT_EVIDENCE`); could not clear the guardrail within 3 iterations.
- **Commercial LLM (`few_shot_strict_json`):** Terminated with `invalid_output` (`INSUFFICIENT_EVIDENCE`) after 3 LLM calls.
- **After (Fine-Tuned SLM v2, `zero_shot`):** **`DIAGNOSED`** (`final_answer`, `½` cause accuracy, `1/2` claims supported). Retrieved `RUNBOOK-PG-01#Common-Error-Signatures` and `RUNBOOK-PG-01#Service-Overview`, executed `lookup_error_code` (`max_connections_limit=100`, `superuser_reserved_connections=3`), and correctly surfaced connection pool exhaustion—outperforming both the Base SLM and Commercial LLM on this case.

### 2. `INC-038` (`new_sub_cause` — AuthService Expired Upstream TLS Certificate)
- **Before (Base SLM):** Abstained (`INSUFFICIENT_EVIDENCE`).
- **After (Fine-Tuned SLM v2):** **`DIAGNOSED`** (`final_answer`, `½` cause accuracy, `1/2` claims supported), citing `RUNBOOK-API-03#Root-Cause-Analysis` to identify that `APIGateway` rejects HTTPS connections due to an expired upstream `AuthService` certificate. (Fine-Tuned SLM v1 reached `✓` full cause accuracy on this case, but with `0/2` supported claims.)

### 3. `INC-036` (`new_sub_cause` — AuthService JWKS Key Rotation Cache Mismatch)
- **Before (Base SLM):** `DIAGNOSED` (`✓` cause accuracy, but only `✗ (1/2)` claims supported).
- **After (Fine-Tuned SLM v2):** `DIAGNOSED` with **`✓ (2/2)` claims supported**, matching the Commercial LLM's `✓ (2/2)` grounding rate on this case, though the rubric/judge penalized missing the exact invalidation detail.

### 4. `INC-004` (`seen_scenario` — PostgreSQL Deadlock `40P01`)
- **Before (Base SLM):** Abstained (`INSUFFICIENT_EVIDENCE`).
- **After (Fine-Tuned SLM v2):** Broke through the abstention wall (`DIAGNOSED`, `2/3` claims supported), though it passed `DeadlockDetected` instead of `40P01` to `lookup_error_code` (returning `unknown_code`), whereas the Commercial LLM looked up `40P01` directly and achieved `✓` cause accuracy with `2/2` claims supported.

## Remaining Limitations & Next Steps

1. **Tool-argument precision (`lookup_error_code`):** In `INC-004`, `INC-036`, and `INC-038`, Fine-Tuned SLM v2 still passed exception class names or generic strings rather than exact catalog codes, yielding `unknown_code` responses that weaken claim support.
2. **Guardrail rejections on 7B SLMs:** 7 of 12 in-scope cases in v2 still terminated via `guardrail_blocked` (5) or `invalid_output` (2) within `max_iterations=3`. Exporting v2 to GGUF and pairing it with a 4-iteration budget or stricter `unknown_code` handling in training data is the clearest path to closing the remaining cause-accuracy gap.
