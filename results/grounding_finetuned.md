# Evidence-Grounding Evaluation: finetuned_slm (v2)

- Model: `rootcause-qwen2.5-7b-ft-v2`; judge: `gemini-3.5-flash-lite`
- Input guardrail: `src.guardrails:sanitize_and_validate_input`; output guardrail: `src.guardrails:verify_diagnosis_output`
- Cases: fixed10 = INC-001, INC-004, INC-012, INC-014, INC-028, INC-029, INC-032, INC-038, INC-020, INC-040; held_out = all 16 held-out cases

Prompt strategy: `zero_shot` (matching QLoRA training traces). Full 3-tier comparison is in `results/exp4_models.md`.

## Metrics

| Metric | fixed10 | held_out |
|---|---|---|
| Cause Accuracy (rubric × judge) | 0.125 | 0.083 |
|   rubric only | 0.250 | 0.167 |
|   LLM judge only | 0.250 | 0.167 |
| Snippet Fidelity | 1.000 | 1.000 |
| Attribution Precision | 0.556 | 0.667 |
| Attribution Recall | 0.208 | 0.222 |
| Claim Support Rate | 0.571 | 0.667 |
| Abstention Accuracy | 1.000 | 1.000 |
| False Abstention Rate (in-scope) | 0.625 | 0.667 |
| Guardrail Catch Rate | 0.750 | 0.812 |

Guardrail: caught 13, escaped 3; inputs blocked by the input guardrail: 0 (held_out).

## Evidence table: fixed10

| Case | Proposed Cause | RAG Evidence | Tool Evidence | Supported? | Correct? |
|---|---|---|---|---|---|
| INC-001 | OrderService uses a connection pool with max_connections=100, reserving 3 out of 100 for superuser connections. [RAG: RUNBOOK-PG-01#Service-Overview] [MCP: loo… | RUNBOOK-PG-01#Common-Error-Signatures, RUNBOOK-PG-01#Service-Overview | lookup_error_code → found: category Database Capacity, severity SEV-2, owner Checkout-DB-Team, max_connections_limit=100, superuser_reserved_connections=3 | ✗ (1/2) | ½ |
| INC-004 | DeadlockDetected is a known error for OrderService [RAG: RUNBOOK-PG-02#Common-Error-Signatures] [MCP: lookup_error_code] High concurrency on a small set of pop… | RUNBOOK-PG-02#Common-Error-Signatures, RUNBOOK-PG-02#Root-Cause-Analysis | lookup_error_code → unknown_code: category, severity and owner are missing; there are no configured limits for this error. | ✗ (2/3) | ✗ |
| INC-012 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✗ |
| INC-014 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✗ |
| INC-028 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✗ |
| INC-029 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✗ |
| INC-032 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✗ |
| INC-038 | APIGateway rejects all HTTPS connections from clients because the upstream certificate of AuthService expired. [RAG: RUNBOOK-API-03#Root-Cause-Analysis] [MCP: … | RUNBOOK-API-03#Root-Cause-Analysis | lookup_error_code → unknown_code: category=null, severity=null, owner=null, configured_limits={} | ✗ (1/2) | ½ |
| INC-020 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✓ (abstained) |
| INC-040 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✓ (abstained) |

## Evidence table: held_out

| Case | Proposed Cause | RAG Evidence | Tool Evidence | Supported? | Correct? |
|---|---|---|---|---|---|
| INC-001 | OrderService uses a connection pool with max_connections=100, reserving 3 out of 100 for superuser connections. [RAG: RUNBOOK-PG-01#Service-Overview] [MCP: loo… | RUNBOOK-PG-01#Common-Error-Signatures, RUNBOOK-PG-01#Service-Overview | lookup_error_code → found: category Database Capacity, severity SEV-2, owner Checkout-DB-Team, max_connections_limit=100, superuser_reserved_connections=3 | ✗ (1/2) | ½ |
| INC-004 | DeadlockDetected is a known error for OrderService [RAG: RUNBOOK-PG-02#Common-Error-Signatures] [MCP: lookup_error_code] High concurrency on a small set of pop… | RUNBOOK-PG-02#Common-Error-Signatures, RUNBOOK-PG-02#Root-Cause-Analysis | lookup_error_code → unknown_code: category, severity and owner are missing; there are no configured limits for this error. | ✗ (2/3) | ✗ |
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
| INC-036 | AuthService publishes a new signing key and starts using it immediately, but APIGateway still has the old JWKS cached for up to 24 hours. [RAG: RUNBOOK-API-02#… | RUNBOOK-API-02#Root-Cause-Analysis | lookup_error_code → unknown_code: category=null, severity=null, owner=null, configured_limits={} | ✓ (2/2) | ✗ |
| INC-038 | APIGateway rejects all HTTPS connections from clients because the upstream certificate of AuthService expired. [RAG: RUNBOOK-API-03#Root-Cause-Analysis] [MCP: … | RUNBOOK-API-03#Root-Cause-Analysis | lookup_error_code → unknown_code: category=null, severity=null, owner=null, configured_limits={} | ✗ (1/2) | ½ |
| INC-040 | INSUFFICIENT_EVIDENCE | — | — | n/a | ✓ (abstained) |
