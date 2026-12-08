# Experiment 3: Prompt Strategies on the Base SLM

## Summary

`few_shot_strict_json` beats `zero_shot` on JSON validity and tool use, but the untuned Qwen-2.5-7B is still not usable as a diagnostic agent: it abstains on 87% of the in-scope cases (27 of 31) and reaches 0.065 cause accuracy. `zero_shot` abstains on all of them. The main blockers are citation and tool-argument habits that the few-shot prompt already describes explicitly, which is the case for QLoRA fine-tuning in Week 11.

## Setup

- Model: `qwen2.5:7b-instruct-q4_K_M` on Ollama (local), temperature 0, context 8192, output cap 1536 tokens
- Judge: `gemini-3.5-flash-lite` (free tier)
- Strategies (`src/prompts.py`): `zero_shot`, `few_shot_strict_json`
- Agent: `chunking = header`, `retrieval_mode = hybrid`, `max_iterations = 3`, input and output guardrails on
- Golden dataset: `data/golden_dataset.json`. `zero_shot` runs all 40 cases. `few_shot_strict_json` runs 38, because INC-005 and INC-019 are its in-prompt examples. The comparison below uses the 38 shared cases (31 in scope, 7 out of scope).
- Command: `python -m eval.eval_prompts --model base_slm --split all --rpm 8`
- Raw logs: `results/runs/20261208T080000Z/` (one JSON per case and strategy, `per_case.csv`, `summary.{csv,json}`)
- 10-case debugging benchmark: `results/grounding_base_slm.{md,json}`

The output cap was added partway through the run, after one `few_shot_strict_json` reply generated until the request timed out. The 46 cases finished before that stayed well under the cap (longest reply: 963 tokens).

## Results

### Shared cases (n = 38)

| Metric | `zero_shot` | `few_shot_strict_json` |
|---|---|---|
| **JSON Schema Validity** (first attempt) | 0.737 (28/38) | 0.895 (34/38) |
| **Tool Accuracy** (exact match per case) | 0.000 (0/38) | 0.079 (3/38) |
| Tool-call precision (micro) | 0.194 | 0.402 |
| Tool-call recall (micro) | 0.192 | 0.415 |
| **Claim Support Rate** | n/a (0 claims) | 0.500 (4/8) |
| **Abstention Accuracy** (out of scope) | 1.000 | 1.000 |
| False Abstention Rate (in scope) | 1.000 | 0.871 |
| Cause Accuracy (rubric × judge) | 0.000 | 0.065 |
| Snippet Fidelity | n/a | 1.000 |
| Attribution Precision | n/a | 0.354 |
| Attribution Recall | 0.000 | 0.065 |
| Guardrail Catch Rate | 1.000 | 0.925 |
| Guardrail caught / escaped | 43 / 0 | 49 / 4 |

### `held_out` split (n = 16: 12 in scope, 4 out of scope)

| Metric | `zero_shot` | `few_shot_strict_json` |
|---|---|---|
| JSON Schema Validity | 0.750 | 0.938 |
| Tool Accuracy (exact match per case) | 0.000 | 0.063 |
| Tool-call F1 (micro) | 0.187 | 0.378 |
| Claim Support Rate | n/a | 0.500 |
| Abstention Accuracy | 1.000 | 1.000 |
| False Abstention Rate | 1.000 | 0.917 |
| Cause Accuracy | 0.000 | 0.083 |

**Reading the abstention row.** An accuracy of 1.000 does not show that the model knows when to abstain. It abstains almost everywhere, so out-of-scope cases come out right by default. Read it together with the false abstention rate.

**Reading the `zero_shot` column.** The `zero_shot` prompt does not say that every claim needs both a RAG and a tool citation, but the guardrail enforces it. Part of its 0 diagnoses comes from that gap, not only from the model.

### How cases ended

| | `zero_shot` (n = 40) | `few_shot_strict_json` (n = 38) |
|---|---|---|
| `DIAGNOSED` | 0 | 4 |
| `INSUFFICIENT_EVIDENCE` | 40 | 34 |
| Ended `final_answer` | 4 | 15 |
| Ended `guardrail_blocked` | 25 | 19 |
| Ended `invalid_output` | 11 | 4 |

The four diagnoses are INC-003, INC-013, INC-035 and INC-036. Only INC-035 and INC-036 are correct, and each of the four contains one unsupported claim that passed the guardrail.

## Failure modes

### 1. Citing the RAG search as a tool

Claims cite `search_runbooks` in `tool_citations`. It is a retrieval action, not one of the four MCP tools, so the guardrail rejects the citation. In `few_shot_strict_json`, 24 violations are of this kind. It appears in the last rejected draft of 14 of the 19 blocked cases, and in 11 of those it is the only violation.

The few-shot prompt says literally "search_runbooks is NOT an MCP tool: its results go only in rag_citations, never in tool_citations". The model does it anyway.

### 2. Citations to things that do not exist

Without the stricter rules, `zero_shot` invents document ids (`RAG-1`, `N/A`, `API-2`, `runbook_1`; more than 20 violations for invented or never-retrieved ids), cites tools it never ran (including `kubectl`), and produces quotes that are not in the retrieved text (7). The few-shot prompt almost entirely removes the invented ids, but its rejected drafts still contain 7 non-verbatim quotes.

### 3. Wrong or missing tool arguments

Matched calls over expected calls, with the number of calls actually made. `zero_shot` counts are over 40 cases, `few_shot_strict_json` over 38.

| MCP tool | `zero_shot` matched/expected (made) | `few_shot_strict_json` matched/expected (made) |
|---|---|---|
| `parse_stack_trace` | 5/24 (21) | 19/22 (21) |
| `lookup_error_code` | 8/34 (30) | 11/32 (16) |
| `check_service_dependencies` | 6/11 (37) | 6/11 (21) |
| `validate_remediation_command` | 1/30 (11) | 3/29 (39) |

The examples in the prompt largely fix `parse_stack_trace`. The other three tools need values the model has to choose, and it chooses badly:

- Service names: `database` instead of `CatalogService` (INC-005); `notification-service` instead of `NotificationService` (INC-016); `OrderService` instead of `ShippingService` (INC-018).
- Error codes: the downstream code `57014` instead of `REDIS_TIMEOUT` (INC-014); `Cassandra CorruptSSTableException` instead of `CorruptSSTableException` (INC-009).
- Commands: it validates commands other than the ones the runbook gives. `zero_shot` proposed mutating ones such as `psql -c "ALTER SYSTEM SET max_connections TO 150;" -U postgres` (INC-001).
- Calls too often or not at all: `check_service_dependencies` is called two to three times as often as expected, `lookup_error_code` only half as often as expected under few-shot.

### 4. Output schema errors

First-attempt rejections include claims that are not objects, claims with no citation, `confidence_note` nested inside a claim, extra fields in `tool_citations` (`matched_rule`), replies with neither `actions` nor `final`, and more than four actions in one reply. Few-shot lowers the rate from 26% to 11% but does not remove it.

## Motivation for QLoRA fine-tuning (Week 11)

Prompting helped: validity +16 points, tool-call precision and recall roughly doubled, and the first correct diagnoses. The remaining errors persist even where the prompt states the rule or shows an example, so more prompt text is unlikely to close the gap. Targets for the adaptation traces (RC-23):

| Target behaviour | Baseline (`few_shot_strict_json`, 38 cases) |
|---|---|
| Never put `search_runbooks` in `tool_citations` | 24 violations |
| Cite only calls that were executed, and quote chunks verbatim | 26 unexecuted-call violations (24 are the ones above), 7 quote violations |
| Pass the exact service name and error code | `lookup_error_code` 11/32 matched |
| Validate the runbook's command, then recommend it | `validate_remediation_command` 3/29 matched |
| Valid JSON schema on the first attempt | 0.895 |
| Diagnose when the evidence is there | false abstention 0.871 |

Evaluate the fine-tuned model on `held_out` only, since the training traces come from the `adaptation` split. Watch abstention accuracy closely: a model that learns to diagnose more can lose the 1.000 it has now.

Retrieval is not the main limit: only 2 of the 31 searches on in-scope cases returned nothing under few-shot (all 8 searches on out-of-scope cases returned nothing, as they should). This does not show that the other searches returned the right section.

## Comparison with the commercial model (Week 9)

Same splits, guardrails on. Commercial numbers are from `results/grounding_commercial_guardrails.md`; base SLM numbers use `few_shot_strict_json`.

| Metric | Commercial `fixed10` | Base SLM `fixed10` | Commercial `held_out` | Base SLM `held_out` |
|---|---|---|---|---|
| Cause Accuracy | 0.188 | 0.000 | 0.208 | 0.083 |
| Claim Support Rate | 0.750 | n/a | 0.800 | 0.500 |
| Abstention Accuracy | 1.000 | 1.000 | 1.000 | 1.000 |
| False Abstention Rate | 0.625 | 1.000 | 0.667 | 0.917 |
| Attribution Recall | 0.188 | 0.000 | 0.167 | 0.042 |

This is not a like-for-like model comparison:

- The commercial runs predate RC-19 and RC-20. They used the earlier single prompt, and the citation format, snippet check and action argument parsing have changed since.
- The base SLM goes through `SLMClient` (JSON extraction and repair), the commercial model through `OpenAIChatClient`.
- `gemini-3.5-flash-lite` judged its own answers in the commercial run.

Rerunning the commercial model on the current code would be needed for a clean comparison.
