# Experiment 4: Model Tier Comparison (Held-Out Split)

Generated: `2026-12-16T09:09:10.133164+00:00` | Cases: `16` held-out (`8` seen_scenario, `4` new_sub_cause, `4` out_of_scope) | Guardrails: ON | Retrieval: `header` + `hybrid`

## Overall Held-Out Comparison (n = 16)

| Tier | Model | Prompt | Cause Acc | Claim Support | Snippet Fid | Abstention Acc | False Abst | Tool F1 | JSON Valid (1st) | Avg Latency (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Commercial LLM | `gemini-3.5-flash-lite` | `few_shot_strict_json` | 0.500 | 0.846 | 1.000 | 1.000 | 0.500 | 0.533 | 1.000 | 13.599 |
| Base SLM | `qwen2.5:7b-instruct-q4_K_M` | `few_shot_strict_json` | 0.083 | 0.500 | 1.000 | 1.000 | 0.917 | 0.378 | 0.938 | 15.455 |
| Fine-Tuned SLM v2 (1.5-ep bnb-4bit) | `rootcause-qwen2.5-7b-ft-v2` | `zero_shot` | 0.083 | 0.667 | 1.000 | 1.000 | 0.667 | 0.373 | 0.929 | 58.989 |
| Fine-Tuned SLM v1 (RC-26, 3-ep GGUF) | `rootcause-qwen2.5-7b-ft` | `zero_shot` | 0.125 | 0.000 | 1.000 | 1.000 | 0.583 | 0.312 | 0.938 | 12.583 |

> **Latency comparability note:** `Avg Latency (s)` is reported for operational transparency only and is **not** apples-to-apples across tiers: Commercial LLM includes `--rpm 12` client throttling and HTTP 503 retries; Base SLM and Fine-Tuned v1 ran locally in Ollama (`llama.cpp`); Fine-Tuned v2 ran on a Colab T4 via Python/Transformers (`bnb-4bit`). Exclude latency from direct cross-tier comparison charts (RC-29) or annotate with this caveat.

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
