# Experiment 4: fine-tuned SLM v1, error log

**Recommendation for Monday:** use the RC-27 buffer. The fine-tuned model diagnoses far more often than the base model, but its evidence is mostly hollow and the guardrail lets it through.

Held-out split, 16 cases (12 in scope, 4 out of scope). Traces and metrics: `results/runs/exp4_finetuned_v1.json`. Judge: `gemini-3.5-flash-lite`. `zero_shot` is the headline column because the training traces use that prompt.

| Metric | Base `zero_shot` | **Fine-tuned `zero_shot`** | Base `few_shot` | Fine-tuned `few_shot` |
|---|---|---|---|---|
| Tool-Calling Accuracy (exact) | 0.000 | **0.063** | 0.063 | 0.063 |
| Tool-call F1 | 0.187 | **0.312** | 0.378 | 0.328 |
| JSON Schema Validity (first attempt) | 0.750 | **0.938** | 0.938 | 1.000 |
| Cause Accuracy | 0.000 | **0.125** | 0.083 | 0.208 |
| Snippet Fidelity | n/a | **1.000** | 1.000 | 1.000 |
| Claim Support Rate | n/a | **0.000** | 0.500 | 0.125 |
| Abstention Accuracy | 1.000 | **1.000** | 1.000 | 1.000 |
| False Abstention Rate | 1.000 | **0.583** | 0.917 | 0.667 |
| Guardrail Catch Rate | 1.000 | **0.500** | 0.957 | 0.500 |

Base numbers are the same 16 cases from the Experiment 3 run. With 16 cases, one case moves a rate by 6 to 8 points.

## Failure modes

1. **Hollow evidence passes the guardrail.** In `zero_shot`, the judge supported none of the 10 claims in final answers. 6 of them cite only a `lookup_error_code` result of `unknown_code` as tool evidence. Some quotes are just a heading ("TLS Version Mismatch"). One claim says "the registry entry says CrashLoopBackOff is caused by a liveness probe failure" when the registry returned nothing (INC-028). None of the training claims cite an `unknown_code` result.
2. **Confident wrong diagnoses, which the base model never gave.** 3 of the 5 `zero_shot` diagnoses are wrong (INC-029, INC-030, INC-036). INC-038 is correct and INC-028 partly.
3. **Wrong lookup arguments.** `lookup_error_code` matched 4 of 13 expected calls (`zero_shot`), and 10 of its 13 calls returned `unknown_code`. Examples: service `Container` for `InventoryService`, `Gateway` for `APIGateway`, `api-gateway` for `APIGateway`, code `57014` for `REDIS_TIMEOUT`.
4. **Quote copying errors.** 5 `zero_shot` and 5 `few_shot` violations are quotes that are not exact substrings, including a typo ("non-relication" for "non-replication"). Two rejected remediation commands are also garbled (`redis-cli -ax200 ...`).
5. **Formatting.** Mostly fixed. Left over: an invented `mcp_citations` field (INC-012) and one reply with neither `actions` nor `final` (INC-001, `few_shot`).
6. **Tool use under `few_shot` got worse than base** (recall 0.306 against 0.389; only 5 lookups). The model was not trained on that prompt.

**Missed abstentions:** none. All 4 out-of-scope cases abstained with both prompts.

## Suggested actions

1. **A stricter guardrail is not enough on its own.** Rejecting `unknown_code` as a claim's only tool evidence would block INC-029 (wrong), but also INC-038 (correct) and INC-028 (partly correct). The other two wrong diagnoses cite `check_service_dependencies`, so it would not touch them.
2. **Retraining data:** pass service and code exactly as the input gives them; after `unknown_code`, abstain or use other evidence; quote whole sentences.
3. **Retraining setup:** validation loss was lowest around step 20 (0.149) and higher at the released step 60 (0.203), so stop earlier.
4. **Check first:** failure 4 may come from how the model is served (below). Run a few cases on the 4-bit base it was trained on, in Colab, before blaming the training.

Do not write new training traces from the held-out cases listed here.

## How this run was served

The adapter was converted to GGUF with llama.cpp and loaded by `llama-server` on top of Ollama's `qwen2.5:7b-instruct-q4_K_M` (steps in `data/finetune/README.md`). Training used the `bnb-4bit` base, so the quantization differs. The base numbers above were served by Ollama itself.
