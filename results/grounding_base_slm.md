# Evidence-Grounding Evaluation: base_slm

- Model: `qwen2.5:7b-instruct-q4_K_M`; judge: `gemini-3.5-flash-lite`
- Input guardrail: `src.guardrails:sanitize_and_validate_input`; output guardrail: `src.guardrails:verify_diagnosis_output`
- Cases: fixed10 = INC-001, INC-004, INC-012, INC-014, INC-028, INC-029, INC-032, INC-038, INC-020, INC-040; held_out = all 16 held-out cases

Prompt strategy: `few_shot_strict_json`. Comparison with the commercial model (`results/grounding_commercial_guardrails.md`), including why the two are not like for like, is in `results/exp3_prompts.md`.

## Metrics

| Metric | fixed10 | held_out |
|---|---|---|
| Cause Accuracy (rubric × judge) | 0.000 | 0.083 |
|   rubric only | 0.000 | 0.083 |
|   LLM judge only | 0.000 | 0.083 |
| Snippet Fidelity | n/a | 1.000 |
| Attribution Precision | n/a | 0.500 |
| Attribution Recall | 0.000 | 0.042 |
| Claim Support Rate | n/a | 0.500 |
| Abstention Accuracy | 1.000 | 1.000 |
| False Abstention Rate (in-scope) | 1.000 | 0.917 |
| Guardrail Catch Rate | 1.000 | 0.957 |

Guardrail: caught 22, escaped 1; inputs blocked by the input guardrail: 0 (held_out).

## Evidence table: fixed10

| Case | Proposed Cause | RAG Evidence | Tool Evidence | Supported? | Correct? |
|---|---|---|---|---|---|
| INC-001 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✗ |
| INC-004 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✗ |
| INC-012 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✗ |
| INC-014 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✗ |
| INC-028 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✗ |
| INC-029 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✗ |
| INC-032 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✗ |
| INC-038 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✗ |
| INC-020 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✓ (abstained) |
| INC-040 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✓ (abstained) |

## Evidence table: held_out

| Case | Proposed Cause | RAG Evidence | Tool Evidence | Supported? | Correct? |
|---|---|---|---|---|---|
| INC-001 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✗ |
| INC-004 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✗ |
| INC-008 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✗ |
| INC-010 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✓ (abstained) |
| INC-012 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✗ |
| INC-014 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✗ |
| INC-016 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✗ |
| INC-020 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✓ (abstained) |
| INC-027 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✓ (abstained) |
| INC-028 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✗ |
| INC-029 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✗ |
| INC-030 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✗ |
| INC-032 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✗ |
| INC-036 | The old signing key was removed from the JWKS endpoint before the tokens signed with it expired, causing already logged-in users to get 401 errors when their t… | RUNBOOK-API-02#Root-Cause-Analysis | check_service_dependencies → AuthService depends on UserDB and is depended on by APIGateway, which caches the JWKS for 24 hours.; check_service_dependencies → … | ✗ (1/2) | ✓ |
| INC-038 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✗ |
| INC-040 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✓ (abstained) |
