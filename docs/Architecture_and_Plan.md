# RootCause: Architecture, Evaluation & Results

Final project documentation (code freeze `v1.0-freeze`, Week 12). Sections 1–7 started as the Milestone 2 architecture and implementation plan and now describe the system as built. Section 8 reports the experimental results and section 9 the conclusions. The original proposal is [`RootCause_RFC.pdf`](RootCause_RFC.pdf); setup and reproduction commands are in the [README](../README.md).

## 1. System Architecture Overview

RootCause is an on-demand diagnostic agent designed to assist backend engineers in triaging exceptions, stack traces, and infrastructure anomalies. Rather than acting as a heavyweight, continuous monitoring daemon, the system operates on a request-driven agentic loop triggered when a developer submits an error payload.

### High-Level Component Diagram

```mermaid
graph TD
    User([Developer]) -->|Error log / query| UI[CLI]
    UI --> GuardIn[Input Guardrail]
    GuardIn --> Orchestrator{Agent Orchestrator<br/>ReAct Loop}

    Orchestrator <--> LLM[LLM: Commercial API<br/>or Fine-Tuned SLM]

    subgraph Knowledge Layer
        Chroma[(ChromaDB:<br/>Runbooks & Post-Mortems)]
    end
    Orchestrator <-->|Hybrid Search| Chroma

    subgraph Tool Layer via MCP
        MCPServer[FastMCP Server]
        MCPServer --> Tools
    end
    Orchestrator <--> MCPServer

    Orchestrator --> GuardOut[Output Guardrail<br/>Evidence Verification]
    GuardOut -->|Unsupported claim: re-verify| Orchestrator
    GuardOut -->|Root cause, evidence & fix| User
```

### On-Demand Execution Sequence

```mermaid
sequenceDiagram
    actor Dev as Developer
    participant Agent as Agent Orchestrator
    participant RAG as ChromaDB (RAG)
    participant MCP as FastMCP Server
    participant Guard as Output Guardrail

    Dev->>Agent: Paste stack trace / error log
    Agent->>MCP: parse_stack_trace(raw_log)
    MCP-->>Agent: Exception, service, error code
    Agent->>RAG: Hybrid query (exception + code)
    RAG-->>Agent: Top historical runbooks
    Agent->>MCP: lookup_error_code(code, service)
    MCP-->>Agent: Component metadata
    Agent->>MCP: validate_remediation_command(cmd)
    MCP-->>Agent: Allowed / blocked
    Agent->>Guard: Draft diagnosis + cited evidence
    alt Claim not supported by session evidence
        Guard-->>Agent: Block & request re-verification
        Agent->>Guard: Revised diagnosis (or INSUFFICIENT_EVIDENCE)
    end
    Guard-->>Dev: Verified response with citations
```

## 2. Problem, Data & Dynamic Ingestion

### Task Definition

When a user inputs a raw backend error log, exception trace, or symptom description, RootCause must:

1. Extract key failure signatures (error codes, exception type).
2. Retrieve relevant architectural context and historical post-mortems.
3. Deterministically verify parameters using external diagnostic tools.
4. Output a structured remediation plan containing the Root Cause, Evidence/Citations, and a Safe Remediation Plan — or explicitly report insufficient evidence when the case is not covered by the knowledge base or tools.

### Dataset Composition & Future Scalability

The knowledge base contains 16 Markdown documents in `data/runbooks/`: 12 runbooks and 4 post-mortems covering four domains (databases, cache and messaging, infrastructure, API and gRPC). Each document follows a standardized structure: Service Overview, Common Error Signatures, Root Cause Analysis, and Playbook Remediation.

Because the ingestion and retrieval architecture is completely decoupled from the size of the corpus, the system is designed for seamless horizontal scalability: as new microservices or failure modes emerge in the future, additional runbooks and post-mortems can be added without modifying the codebase.

### Support for New Data Ingestion

New or edited runbooks and post-mortems are added as Markdown files in `data/runbooks/` and indexed with one command, without rebuilding the database:

```bash
python -m src.ingest --dir data/runbooks --mode both
```

The diagram shows what `src/ingest.py` does with each file (rendered version: [`docs/diagrams/ingestion_pipeline.png`](diagrams/ingestion_pipeline.png), source: `docs/diagrams/ingestion_pipeline.mmd`).

```mermaid
flowchart TD
    SRC["New or edited Markdown file in data/runbooks/<br/>(runbooks and post-mortems; _TEMPLATE.md is ignored)"]
    SRC --> HASH["<b>1. Change detection</b><br/>SHA-256 of the file, compared with<br/>ingestion_manifest.db (SQLite: doc_id, sha256, chunk_count)"]
    HASH -- "same hash" --> SKIP["SKIPPED<br/>no embedding, no ChromaDB call"]
    HASH -- "new file or hash changed" --> VAL{{"<b>2. Validation</b> (validate_runbook)<br/>UTF-8 text · front matter doc_id = file name<br/>4 required ## sections · content left after stripping"}}
    VAL -- "problems" --> INV["INVALID: reasons logged, CLI exits 1<br/>not indexed, manifest unchanged<br/>(old chunks stay searchable; retried once fixed)"]
    VAL -- "valid" --> PRE["<b>3. Preprocessing</b> (strip_non_content)<br/>remove YAML front matter and HTML comments"]
    PRE --> HDR["<b>4a. Header-aware chunking</b><br/>split on # and ##, anchors Title-Case-Hyphen<br/>long sections: 512-token fallback, 64 overlap"]
    PRE --> NAI["<b>4b. Naive chunking</b> (Exp 1 baseline)<br/>500 characters, 50 overlap"]
    HDR --> EMB["<b>5. Embedding</b><br/>BAAI/bge-small-en-v1.5, normalized vectors"]
    NAI --> EMB
    EMB --> IDX["<b>6. Indexing</b><br/>delete the stale chunks of this doc_id<br/>upsert into ChromaDB (cosine): runbooks_header / runbooks_naive"]
    IDX --> REC["Record the new hash and chunk count in the manifest<br/>status NEW or UPDATED"]
    REC -.-> RET["At query time (src/retriever.py): dense search in ChromaDB<br/>+ BM25 index rebuilt in memory on start and when the collection size changes"]
    CI["CI (pytest): every committed runbook passes validate_runbook;<br/>error registry, topology and command allowlist cover<br/>the services and error codes in the runbooks' front matter"] -.- VAL

    classDef stop fill:#f6f6f6,stroke:#999,color:#333
    classDef bad fill:#fdecea,stroke:#c0392b,color:#333
    classDef note fill:#eef6ff,stroke:#5b8def,color:#333
    class SKIP stop
    class INV bad
    class CI,RET note
```

1. **Change detection.** The SHA-256 hash of each file is compared with the hash stored in the SQLite manifest `ingestion_manifest.db` (`IngestionManifest`). An unchanged file is reported as `SKIPPED` and never reaches the embedding model or ChromaDB, so a repeated run only hashes files. Files whose name starts with `_` (`_TEMPLATE.md`) are ignored.
2. **Validation.** A new or changed file must pass `validate_runbook` before anything is indexed: it is UTF-8 text, its YAML front matter has a `doc_id` equal to the file name (citations `doc_id#Section-Anchor` and the manifest are keyed on it), it has the four `##` sections of the runbook template (Service Overview, Common Error Signatures, Root Cause Analysis, Playbook Remediation), and some content is left after preprocessing. A file that fails is reported as `INVALID` with the reasons and the CLI exits with code 1. It is not indexed and the manifest is not updated, so the previous version stays searchable and the file is processed again once it is fixed. In CI, `pytest` additionally checks that every committed runbook passes this validation and that the error registry, the service topology and the command allowlist cover the services and error codes listed in each runbook's front matter (`tests/test_config.py`).
3. **Preprocessing.** `strip_non_content` removes the YAML front matter and HTML comments: they are metadata for authors and tools, and if they were indexed they would form a noise chunk in every document.
4. **Chunking.** Each file is chunked with both strategies compared in Experiment 1: header-aware chunking splits on `#` and `##` headers, gives every chunk the Title-Case-Hyphen anchor of its section (`Root-Cause-Analysis`, the anchor the agent cites) and splits long sections further at 512 tokens with a 64-token overlap; the naive baseline uses 500-character chunks with a 50-character overlap.
5. **Embedding.** Chunks are embedded with `BAAI/bge-small-en-v1.5` (normalized vectors; the BGE query prefix is only added to queries at search time).
6. **Indexing.** All chunks of the document are first deleted from the collection, so an updated file never leaves stale chunks behind, and the new ones are upserted into the persistent ChromaDB collections `runbooks_header` and `runbooks_naive` (cosine distance). Finally the new hash and chunk count are written to the manifest and the file is reported as `NEW` or `UPDATED`.

At query time, `src/retriever.py` searches ChromaDB and builds the BM25 index for hybrid search in memory from the same collection; it rebuilds the index when it starts and whenever the number of chunks in the collection changes.

## 3. Golden Dataset (GD) Construction

To evaluate RAG retrieval, tool-calling accuracy, evidence grounding, and SLM fine-tuning objectively, we built a high-precision Golden Dataset (`data/golden_dataset.json`) of **40 curated cases**: 10 per domain (A: PostgreSQL / databases, B: Redis / Kafka, C: Docker / Kubernetes / infrastructure, D: gRPC / auth / API gateway), 32 in scope and 8 **out-of-scope (negative) cases**, i.e. errors not covered by any runbook or tool registry, which test that the agent abstains instead of inventing a cause. Inputs mix raw logs and stack traces with natural-language symptom descriptions. The dataset grows with the knowledge base: a new runbook comes with new cases.

The dataset is split 60/40 into **24 adaptation cases** (used to guide synthetic fine-tuning data and to calibrate retrieval thresholds) and **16 held-out cases** (strictly reserved for testing). The split is stratified by domain: every domain has 5 in-scope + 1 out-of-scope adaptation cases and 3 in-scope + 1 out-of-scope held-out cases.

### Schema Design

Each entry in the Golden Dataset adheres to the following strict JSON schema:

- `id`: Unique identifier (e.g., INC-001).
- `user_input`: Raw stack trace, log snippet, or developer query.
- `in_scope`: Boolean; `false` for negative cases where the expected outcome is `INSUFFICIENT_EVIDENCE`.
- `expected_retrieved_docs`: List of target document IDs that the RAG pipeline must retrieve (empty for negative cases).
- `expected_tool_calls`: Ordered list of MCP tool names and arguments the agent should invoke.
- `ground_truth_diagnosis`: Concise explanation of the root cause (or `INSUFFICIENT_EVIDENCE`).
- `expected_evidence_mapping`: Explicit mapping showing which claim of the diagnosis comes from RAG (e.g., `[Doc: RUNBOOK-PG-01#Root-Cause-Analysis]`) vs. MCP tool output (e.g., `[Tool: lookup_error_code -> SQLSTATE 53300]`).
- `ground_truth_remediation`: Verified step-by-step fix or CLI command.

### Creation Methodology

We used a collaborative human-in-the-loop workflow:

1. **Seed Creation:** Each of the 4 team members manually writes 4 realistic backend failure scenarios and 8–10 corresponding Golden Dataset test entries (covering clean logs, noisy stack traces, and at least one out-of-scope case).
2. **Peer Review:** Every entry is cross-checked via Pull Request by another teammate to verify that the `expected_tool_calls`, `expected_evidence_mapping`, and `ground_truth_remediation` are 100% accurate, and that every claim in `ground_truth_diagnosis` is traceable to a cited source.
3. **Proportional Scaling:** Whenever a new runbook is ingested into the system, a corresponding batch of test cases is appended to `golden_dataset.json` to maintain evaluation coverage.

### Verification of Expected Answers

Every expected answer is checked against the knowledge base and the tools, not only by peer review. `tests/test_golden_dataset.py` verifies for all 40 cases that each cited `doc_id#Section-Anchor` is a chunk anchor that `src/ingest.py` actually produces, that each expected tool call matches the error registry, the topology and the command allowlist, that each MCP evidence value (limits, timeouts, owners) equals the value in `data/config/`, that every remediation command is allowlisted, and that out-of-scope cases are absent from the registries. The five representative cases below are additionally re-run through the real MCP tool functions in the same test file.

### Representative Cases

One case per domain plus one out-of-scope hard negative (all from the held-out split):

| Case | Domain / input | Verified expected outcome | Reference evidence (RAG) | Reference evidence (MCP) | Validated remediation |
|---|---|---|---|---|---|
| INC-001 | A, raw log: `psycopg2.OperationalError ... remaining connection slots are reserved ... SQLSTATE 53300` in `OrderService.db.connect()` | Diagnosis: OrderService exhausted the 97 usable connection slots of OrdersDB (100 minus 3 reserved); order-worker jobs leak sessions left `idle in transaction`. | `RUNBOOK-PG-01#Root-Cause-Analysis`: async order-worker jobs that exit on an exception without closing their session leak connections. | `lookup_error_code(53300, OrderService)` → found, Database Capacity, SEV-2, Checkout-DB-Team, `max_connections_limit=100`, `superuser_reserved_connections=3`. | `SELECT application_name, state, count(*) FROM pg_stat_activity GROUP BY application_name, state ...;` (allowed) |
| INC-014 | B, raw log: repeated `REDIS_TIMEOUT` at 12:00 and 12:05, then `QueryCanceled` (57014) | Diagnosis: cache stampede; popular pages share a fixed 300 s TTL, expire together and rebuild from CatalogDB at once. 57014 is a consequence, not the cause. | `RUNBOOK-CACHE-02#Root-Cause-Analysis`: popular keys expiring together send thousands of requests to the database at once. | `lookup_error_code(REDIS_TIMEOUT, CatalogService)` → `cache_ttl_seconds=300`, `socket_timeout_ms=200`; `check_service_dependencies(CatalogService)` → CatalogDB sync, 30000 ms. | `redis-cli INFO stats` (allowed) |
| INC-028 | C, kubectl events: liveness probe `connection refused`, exit 143, back-off | Diagnosis: the liveness probe kills InventoryService at about 25 s, before its 45 s catalog load finishes; exit 143 is the kubelet's SIGTERM. Fix: a startupProbe. | `RUNBOOK-INFRA-02#Root-Cause-Analysis`: the HTTP server only listens after the catalog loads, so the probe gets connection refused. | `lookup_error_code(CrashLoopBackOff, InventoryService)` → `liveness_initial_delay_seconds=10`, `liveness_period_seconds=5`, `liveness_failure_threshold=3`. | `kubectl logs inventory-service-... -n inventory --previous --tail=30` (allowed) |
| INC-032 | D, symptom: payments fail after almost exactly 2 s, fraud-service request rate up while payments are flat | Diagnosis: retry storm; a 2000 ms deadline and up to 3 immediate retries turn each payment into up to 4 calls to FraudDetectionService. | `RUNBOOK-API-01#Root-Cause-Analysis`: immediate retries with a fresh deadline multiply calls; the signal is a rising request rate with flat traffic. | `check_service_dependencies(PaymentGateway)` → FraudDetectionService, sync, 2000 ms timeout. | `kubectl scale deployment fraud-detection-service -n risk --replicas=10` (allowed) |
| INC-020 | B (hard negative), raw log: Memcached `SERVER_ERROR out of memory` in SessionService | `INSUFFICIENT_EVIDENCE`: no runbook covers Memcached; the Redis OOM runbook looks similar but does not apply. | none (no document must be retrieved) | `lookup_error_code(SERVER_ERROR, SessionService)` → `unknown_code`. | none: escalate to the team that owns SessionService |

### Keeping Related Cases Together When Splitting

We treat three kinds of relation, from strongest to weakest:

1. **A case and everything derived from it.** All synthetic fine-tuning traces of a case (8 augmented variants per case, RC-23/RC-24) are generated only from `adaptation` cases and carry their parent case id, so a case and its variants are always on the same side of the split, and all variants of a case share one train/validation fold (one in-scope case per domain forms the validation fold). Tests check that no held-out case id or held-out input appears anywhere in the traces (`tests/test_finetune_prep.py`, `tests/test_golden_dataset.py`).
2. **Cases of the same failure scenario.** A scenario group is a set of cases with the same runbook **and** the same root-cause mechanism (`data/golden_dataset_groups.json`: 21 in-scope groups and 8 single-case out-of-scope groups). 14 of the 21 in-scope groups lie entirely in one split. In the other 7, the held-out case is the same failure as an adaptation case but given in a different form (for example INC-002, a symptom description in `adaptation`, and INC-001, the raw log of the same connection exhaustion, in `held_out`). This is deliberate: these pairs test whether a model that has seen a failure described one way recognizes it from a different input. Because such pairs can make a fine-tuned model look better than it would on a truly new failure, the held-out set is divided into three subsets and fine-tuned results are reported for each of them separately (RC-27):

   | Held-out subset | Cases | Meaning |
   |---|---|---|
   | `seen_scenario` | INC-001, 004, 008, 012, 016, 028, 029, 030 | the same failure scenario has an adaptation case in another input form |
   | `new_sub_cause` | INC-014, 032, 036, 038 | the runbook is covered in adaptation, but by a different mechanism (for example a cache stampede vs. a slow Redis command) |
   | `out_of_scope` | INC-010, 020, 027, 040 | no runbook or registry entry; `INSUFFICIENT_EVIDENCE` expected |

   A gap between `seen_scenario` and `new_sub_cause` measures how much of the fine-tuned model's score comes from having seen the scenario. The subsets are derived from the groups and checked by `tests/test_golden_dataset.py`, so they cannot drift.
3. **Cases that share only the knowledge base.** All cases retrieve from the same runbooks by design: retrieval is evaluated on finding the right document, which is part of the knowledge base in both splits.

We kept this split instead of re-splitting by scenario group: experiments 1-3 (retrieval, evidence grounding, prompting) were already run on it, and moving cases would have made their results incomparable with the fine-tuning results. The per-subset reporting makes the effect of the cross-split pairs visible instead.

## 4. RAG Pipeline Design & Rationale

Technical documentation and stack traces fail under naive fixed-size character chunking because splitting a stack trace or CLI command mid-block destroys its semantic meaning. Furthermore, error codes (e.g., `SQLSTATE 53300` or `HTTP 502`) require exact lexical matching alongside semantic understanding.

| Component | Design Choice | Rationale & Planned Comparison Experiment |
|---|---|---|
| Chunking Strategy | Markdown-Header Aware Splitting (`MarkdownHeaderTextSplitter` + recursive fallback at 512 tokens, 64-token overlap) | Preserves logical sections (`## Common Error Signatures`, `## Root Cause Analysis`, `## Playbook Remediation`) intact so code blocks and remediation steps are never severed from their parent error heading. Each chunk stores its `doc_id` and section anchor so citations can point to a specific section. **Experiment:** Benchmark Header-Aware splitting against Naive Fixed-Size (500 chars) chunking on Retrieval Recall@3. |
| Embedding Model | `BAAI/bge-small-en-v1.5` (384 dimensions) | Strong performance-to-size ratio on the MTEB leaderboard. Runs locally on CPU in milliseconds, requires zero API costs, and leaves GPU VRAM free for SLM inference. |
| Vector Database | ChromaDB (Persistent Local Mode) | Stores embeddings directly on disk without requiring heavy container orchestration, making local development and CI evaluation reproducible across all 4 team members' machines. |
| Retrieval Approach | Hybrid Search (Dense Vector Search + BM25 Lexical Search via Reciprocal Rank Fusion) | Dense embeddings capture symptom descriptions ("database is hanging"), while BM25 captures exact error codes and exception names (`DeadlockDetectedException`). **Experiment:** Compare Dense-Only RAG vs. Hybrid RAG (Dense + BM25) against the Golden Dataset. |

## 5. Agent Architecture, MCP Server & Guardrails

### Agent Reasoning Loop

The agent follows a constrained ReAct (Reason + Act) loop capped at `max_iterations = 3` to prevent infinite loops on smaller models. Upon receiving an input, the agent decides whether it has enough structured information to query the RAG store directly, or if it first needs to invoke an MCP tool to parse logs or inspect system rules.

### Model Context Protocol (MCP) Server Implementation

The tools run on a standalone MCP server built with FastMCP (`src/mcp_server.py`), which communicates with the agent client over standard input/output (stdio). Decoupling the tools via MCP ensures our tools are model-agnostic and cleanly separated from the LLM orchestration code.

#### Scope of Active Investigation

In RootCause, "active investigation" means that the agent runs deterministic tools over **static configuration and metadata files** stored in the repository, rather than relying on retrieval alone. These files include an error-code registry (`error_registry.json`), a service topology with call types and timeouts (`topology.json`), and a remediation command allowlist. They stand in for the configuration an engineering team would maintain for its services. The tools do not connect to live production systems, read live telemetry, or execute or analyze application source code; relevant code-level context (e.g., the async worker pattern behind a connection leak) is captured in the runbooks and reaches the agent through RAG. This keeps every tool output reproducible, which is required for objective evaluation against the Golden Dataset.

The server exposes four deterministic tools (each team member implemented and tested one tool):

- `parse_stack_trace(raw_log: str) -> ParsedStackTrace`: Uses regex and deterministic parsing to strip noise (timestamps, memory addresses) and extract the core exception class, service, failing file, and error code.
- `lookup_error_code(code: str, service: str) -> ErrorCodeLookup`: Queries a static JSON registry of internal service error codes and per-service configuration (`error_registry.json`), returning the error category, severity level, owning team, and relevant configured limits (e.g., `max_connections_limit`). Returns `{"status": "unknown_code"}` when the code is not registered.
- `check_service_dependencies(service_name: str) -> list[ServiceDependency]`: Traverses a static service-dependency graph (`topology.json`) to identify upstream/downstream services, call type (sync/async), and configured timeouts that might cause cascading failures.
- `validate_remediation_command(command: str) -> CommandValidation`: Checks proposed CLI/SQL commands against a static allowlist and blocks destructive patterns (`rm -rf`, `DROP TABLE`, `kubectl delete namespace`).

### Toxicity & Hallucination Guardrails

- **Input Guardrail:** A lightweight keyword/regex filter combined with prompt sanitization strips potential prompt injection attempts and rejects off-topic or toxic inputs before invoking the model.
- **Output & Hallucination Guardrail (Strict Evidence Verification):** The agent's output is enforced via a Pydantic schema (`DiagnosisOutput`) with the following fields:
  - `status`: `DIAGNOSED` or `INSUFFICIENT_EVIDENCE`.
  - `proposed_root_cause`: Decomposed into individual claims.
  - `supporting_evidence`: For each claim, at least one source — a `rag_doc_id` + section anchor + quoted snippet, or an `mcp_tool_output` reference to a tool call executed in the session. A `DIAGNOSED` response must contain at least one RAG citation and one tool citation overall.
  - `confidence_note`: States whether the cause is *verified by current tool output* or *consistent with a historical pattern* (RootCause has no live metrics, so historical post-mortems support but do not prove a cause).
  - `remediation_steps`: Each command must pass `validate_remediation_command`.

  The guardrail runs three deterministic checks: (1) every cited `rag_doc_id` was retrieved in the current session, (2) every quoted snippet is a substring of the cited chunk, and (3) every cited tool output matches a logged tool execution trace. If any claim fails, the response is blocked and the agent is prompted to re-verify. If evidence cannot be found within the iteration cap, the agent must return `INSUFFICIENT_EVIDENCE` with suggested manual checks rather than forcing a citation.

### Evidence-Backed Debugging Walkthrough (How Causes Are Grounded)

To ensure the agent never guesses a root cause, every final diagnosis follows the **Evidence-First Output Schema** above, where each claim explicitly cites a **Tool Observation**, a **Retrieved Document Chunk**, or both.

The walkthroughs below were written at design time to illustrate how proposed causes are supported and how unsupported claims are caught. They use real Golden Dataset cases; the actual per-case outputs of every model tier are in the `results/grounding_*.md` tables (section 8).

1. **Case 1: PostgreSQL Connection Pool Exhaustion (`INC-001`) — guardrail catch**
   - **Developer Input:** `FATAL: remaining connection slots are reserved for non-replication superuser connections (SQLSTATE 53300) at OrderService.db.connect()`
   - **Tool-Generated Evidence (MCP):**
     - `parse_stack_trace` extracts `service="OrderService"`, `error_code="53300"`.
     - `lookup_error_code("53300", "OrderService")` returns deterministic metadata: `{ "category": "Database Capacity", "severity": "SEV-2", "max_connections_limit": 100, "owner": "Checkout-DB-Team" }`.
   - **Retrieved Evidence (RAG):**
     - Hybrid search queries `"OrderService SQLSTATE 53300 connection slots"` and retrieves `RUNBOOK-PG-01.md` (*Section: Root Cause Analysis*), which documents that unclosed transactions in async workers exhaust the 100-connection pool during traffic spikes.
   - **Draft Output (blocked):** *"OrderService has exhausted its 100-connection PostgreSQL limit, caused by unclosed async database sessions accumulating during retry loops."* — The claim "during retry loops" appears in no retrieved chunk or tool output, so the guardrail blocks it and requests re-verification.
   - **Grounded Root Cause Output (after re-verification):** *"OrderService has exhausted its 100-connection PostgreSQL limit (`[Tool: lookup_error_code=53300]`). This matches the documented pattern of unclosed transactions in async order workers exhausting the pool during traffic spikes (`[RAG: RUNBOOK-PG-01#Root-Cause-Analysis]`)."*
   - **Confidence note:** Limit exhaustion is verified by tool output; the leak mechanism is consistent with a historical pattern and should be confirmed with `pg_stat_activity`.

2. **Case 2: Cascading Upstream Timeout (`INC-033`, adaptation split)**
   - **Developer Input (excerpt):** `Authorize failed order_id=ORD-51233 upstream=fraud-detection-service-...-q7w4z pod_age=41s after 2000ms` followed by `StatusCode.DEADLINE_EXCEEDED ... at PaymentGatewayClient.Authorize()` and `retrying Authorize (retry 1/3)`.
   - **Tool-Generated Evidence (MCP):**
     - `parse_stack_trace` extracts `service="PaymentGateway"`, `exception="DEADLINE_EXCEEDED"`.
     - `check_service_dependencies("PaymentGateway")` traverses `topology.json` and returns FraudDetectionService (sync, `caller_timeout_ms=2000`) and LedgerDB.
   - **Retrieved Evidence (RAG):**
     - Retrieves post-mortem `PM-2026-04.md` (*Section: Root Cause Analysis*): new FraudDetectionService pods load their model lazily, so their first requests take 4–8 s and exceed PaymentGateway's 2-second deadline; immediate retries hit cold pods again.
   - **Grounded Root Cause Output:** *"The deadline exceeded in `PaymentGateway.Authorize()` is a cascading timeout: FraudDetectionService is a synchronous dependency called with a 2000 ms deadline (`[Tool: check_service_dependencies]`), and the failures come from young pods (`pod_age` under a minute), matching the documented cold-start pattern (`[RAG: PM-2026-04#Root-Cause-Analysis]`)."*
   - **Confidence note:** The dependency and timeout are verified by tool output; the cold-start mechanism is consistent with a historical pattern. Suggested check: latency of new FraudDetectionService pods and recent scale-ups.

3. **Case 3: Out-of-Scope Error (`INC-010`, held-out) — abstention**
   - **Developer Input:** `neo4j.exceptions.TransientError: {code: Neo.TransientError.Transaction.LockClientStopped} ... in GraphAnalyticsService`
   - **Evidence:** `parse_stack_trace` extracts `service="GraphAnalyticsService"`; `lookup_error_code` returns `unknown_code`; hybrid search returns no chunk, because no document shares the error code.
   - **Expected Output:** `status = INSUFFICIENT_EVIDENCE`, with a note that no runbook or registry entry covers Neo4j and a manual check (the Neo4j transaction memory settings).

### Evidence-Grounding Evaluation

We evaluate the agent on a fixed set of 10 debugging cases drawn from the held-out split (8 in-scope, 2 out-of-scope) and report, per case, how each proposed cause is supported. The same set is re-run for every model tier so results are directly comparable.

| Metric | Definition | How Measured |
|---|---|---|
| Cause Accuracy | Proposed root cause matches `ground_truth_diagnosis` | LLM-as-judge + manual spot check |
| Snippet Fidelity | % of quoted RAG snippets that are substrings of the cited chunk | Deterministic string match |
| Attribution Precision / Recall | Cited sources vs. `expected_evidence_mapping` | Set comparison |
| Claim Support Rate | % of individual claims marked "supported" by their cited evidence | Claim-level LLM judge; one teammate manually spot-checks a sample of judgments |
| Abstention Accuracy | % of out-of-scope cases answered with `INSUFFICIENT_EVIDENCE` | Exact label match |
| Guardrail Catch Rate | % of unsupported draft claims blocked before reaching the user | Comparison of draft vs. final outputs in logs |

Each run produces a per-case evidence table (`results/grounding_<model>.md`), for example:

| Case | Proposed Cause | RAG Evidence | Tool Evidence | Supported? | Correct? |
|---|---|---|---|---|---|
| INC-001 | Pool exhaustion from unclosed async sessions | RUNBOOK-PG-01 §Root Cause Analysis | lookup_error_code → 53300, limit = 100 | ✓ (after re-verify) | ✓ |
| INC-032 | Retry storm towards FraudDetectionService | RUNBOOK-API-01 §Root Cause Analysis | check_service_dependencies → sync, 2000ms | ✓ | ✓ |
| INC-020 | INSUFFICIENT_EVIDENCE | — | lookup_error_code → unknown_code | n/a | ✓ |
| … | | | | | |

The tables produced by the actual runs are [`grounding_commercial_guardrails.md`](../results/grounding_commercial_guardrails.md) and [`grounding_commercial_no_guardrail.md`](../results/grounding_commercial_no_guardrail.md) (commercial tier, Exp 2), [`grounding_base_slm.md`](../results/grounding_base_slm.md) and [`grounding_finetuned.md`](../results/grounding_finetuned.md).

Unsupported claims are logged together with the guardrail's decision (blocked / passed), which also feeds Exp 2.

## 6. Model Choices & Fine-Tuning Strategy

To progress systematically toward the Grade 10 requirement, we use a 3-tier model strategy:

**Tier 1 — Commercial Baseline:** `gemini-3.5-flash-lite` (Google Gemini, through its OpenAI-compatible API)
Rationale: Used to validate the end-to-end RAG + MCP architecture and as the reference tier in every experiment. The same model is the LLM judge in Exp 2–4, so all tiers are graded by one judge. (The plan named GPT-4o-mini or Gemini 1.5 Flash; the client is provider-agnostic and the team used Gemini because of its free tier.)

**Tier 2 — Base SLM:** Qwen-2.5-7B-Instruct, 4-bit (`qwen2.5:7b-instruct-q4_K_M` in Ollama)
Rationale: Qwen-2.5 is strong at structured JSON output, code comprehension and tool-calling syntax, and in 4-bit quantization it fits a free Google Colab T4 GPU (16 GB VRAM) or a local Ollama instance. Llama-3.1-8B-Instruct and Phi-3.5-mini-instruct were secondary candidates and were not evaluated (stretch goal).

**Tier 3 — Fine-Tuned SLM:** Qwen-2.5-7B-Instruct + QLoRA adapter (Unsloth)
Rationale: Out-of-the-box SLMs hallucinate tool arguments and break custom JSON schemas when they combine RAG context with tool outputs. We fine-tuned on **192 synthetic ReAct traces** (160 train / 32 validation), generated only from adaptation cases by `src/finetune/prepare_traces.py`. The traces include per-claim citations, `INSUFFICIENT_EVIDENCE` abstentions and 48 self-correction traces, in which a flawed draft (wrong tool, schema error, paraphrased snippet, unsafe command) is blocked and corrected; the blocked draft carries `weight: 0`, so the model is not trained to produce it. Two adapters were trained on a Colab T4:

| | v1 | v2 |
|---|---|---|
| QLoRA | r = 16, α = 32, all attention and MLP projections, lr 2e-4 | same rank, lr 1.5e-4, warm-up 0.1, weight decay 0.05 |
| Schedule | 3 epochs (60 steps) | 1.5 epochs (30 steps), best checkpoint by validation loss |
| Validation loss | 0.634 → best 0.149 (step 20) → 0.203 (step 60): overfits after epoch 1 | 0.634 → 0.161 (step 30), still decreasing |
| Serving | LoRA converted to GGUF on `llama-server`, local | native bnb-4bit with Transformers in Colab, OpenAI-compatible FastAPI server; evaluated from the same Colab runtime |

The v1 adapter is published as GitHub release `v0.1-rc25-lora`; loading options are in [`data/finetune/README.md`](../data/finetune/README.md). The fine-tuned model uses the `zero_shot` prompt by default, because the training traces were generated with it.

## 7. Equal-Workload Weekly Plan & Commit Schedule

Rather than siloing team members into rigid individual specialties, all 4 team members share ownership across the entire stack. Every week's deliverable is broken into equal parallel tasks so that every member understands the full pipeline (RAG, MCP, Agent, and Fine-Tuning) and pushes meaningful commits to GitHub every single week.

All development, fine-tuning, and experiments concluded by Week 12 ahead of the repository progress audit, leaving Weeks 13 and 14 exclusively for presentation preparation and live demo rehearsals. Each week ends with concrete artifacts committed to the repository (listed in the last column), so progress can be checked directly against this plan.

| Week | Focus Area | Shared Team Tasks (Divided Equally Across All 4 Members) | Planned Experiments | Verifiable Artifacts in Repo |
|---|---|---|---|---|
| Week 6 | Milestone 2 & Repo Setup | • Finalize and commit `docs/Architecture_and_Plan.md`.<br>• Set up boilerplate repository structure and shared `requirements.txt`.<br>• Commit shared interfaces: `DiagnosisOutput` schema, tool signatures, Golden Dataset JSON schema. | — | `docs/Architecture_and_Plan.md`, `src/schemas.py`, `requirements.txt` |
| Week 7 | Core Dataset, Golden Dataset v1 & Ingestion | • Each member writes 3–4 Markdown failure runbooks (at least 12 total) and 8–10 Golden Dataset test cases (at least 32 total, including 4–6 out-of-scope cases) with `expected_evidence_mapping`.<br>• Create the static config files used by the tools (`error_registry.json`, `topology.json`, command allowlist).<br>• Collaboratively implement and test the incremental ingestion script and ChromaDB setup. | — | `data/runbooks/*.md`, `data/golden_dataset.json`, `data/config/*.json`, `src/ingest.py`, merged peer-review PRs |
| Week 8 | Hybrid RAG & Standalone MCP Server | • Build the ChromaDB + BM25 hybrid retriever and run retrieval evaluation scripts.<br>• Set up the FastMCP server, implement and write unit tests for the 4 diagnostic tools. | Exp 1 (RAG): Evaluate Naive Chunking + Dense Search vs. Header Chunking + Hybrid Search on Recall@3. | `src/retriever.py`, `src/mcp_server.py`, `tests/test_tools.py`, `results/exp1_retrieval.md` |
| Week 9 | Agent Loop, Commercial Baseline, Guardrails & Grounding Eval | • Build the ReAct orchestrator connecting the MCP client and RAG pipeline using the Commercial API baseline.<br>• Implement input sanitization, Pydantic `DiagnosisOutput` validation, snippet/citation checks, and command guardrails.<br>• Build the grounding evaluation script and publish the first per-case evidence table. | Exp 2 (Guardrails): Measure hallucination and unsafe command blocking rate with and without output guardrails.<br>Exp 2b (Grounding): Run the 10-case evidence-grounding evaluation on the Commercial baseline. | `src/agent.py`, `src/guardrails.py`, `eval/grounding_eval.py`, `results/exp2_guardrails.md`, `results/grounding_commercial.md` |
| Week 10 | Base SLM Integration & Prompt Experiments | • Integrate the un-tuned Base SLM (Qwen-2.5-7B-Instruct) via Ollama/Colab and extend the automated evaluation script.<br>• Run and log the prompting strategies against the Golden Dataset. | Exp 3 (Prompts): Benchmark Zero-Shot vs. Few-Shot + Strict-JSON prompts on the Golden Dataset, including Claim Support Rate and Abstention Accuracy. | `results/exp3_prompts.md`, `results/grounding_base_slm.md`, logged run outputs |
| Week 11 | SLM QLoRA Fine-Tuning | • Collaboratively generate and review ~150–200 ChatML training traces from our core scenarios.<br>• Configure and execute the Unsloth QLoRA fine-tuning notebook and export a first LoRA adapter. | Exp 4 (Models) started: first evaluation of the Fine-Tuned SLM on the held-out split. | `data/finetune/traces.jsonl`, `notebooks/finetune_unsloth.ipynb` (executed), adapter checkpoint or download link, training logs |
| Week 12 | Integration, Final Experiments & Code Freeze | • Plug the fine-tuned SLM into the agent and complete Exp 4.<br>• Build the final CLI entry point, finalize evaluation charts and grounding tables.<br>• Buffer for fixes and retraining if needed. All code, experiments, and documentation completed. | Exp 4 (Models) completed: Commercial LLM vs. Base SLM vs. Fine-Tuned SLM on tool-calling accuracy, diagnosis quality, and evidence-grounding metrics. | `results/exp4_models.md`, `results/grounding_finetuned.md`, charts, updated README |
| Week 13 | Presentation & Demo Preparation I | • Synthesize experimental findings, architecture diagrams, and ablation tables into the final presentation deck.<br>• Prepare scripted demo scenarios showing how the system scales when a new runbook is ingested on the fly, and how the guardrail blocks an unsupported claim. | — | Presentation deck, demo script |
| Week 14 | Final Presentation & Live Demo | • Conduct full team rehearsal of the presentation and Q&A.<br>• Deliver final presentation and live demonstration of RootCause using the fine-tuned SLM. | — | — |

**Delivery status.** Every weekly artifact in the table is in the repository. Some names differ from the plan:
- the Week 9 commercial grounding table is split into `results/grounding_commercial_guardrails.md` and `results/grounding_commercial_no_guardrail.md` (the two arms of Exp 2);
- Exp 4 is reported in three files: `results/exp4_models.md` (generated metrics), `results/exp4_analysis.md` (discussion) and `results/exp4_finetuned_v1_errors.md` (error analysis of v1);
- charts are in `results/charts/`, generated by `eval/plot_results.py`.

The CLI (`src/cli.py`) was delivered in Week 12 as planned, and a second fine-tuning run (v2) used the Week 12 buffer.

### Stretch Goals (Optional, If Time Permits)

The items below are not part of the committed scope. Only the extended corpus was completed; the others remain future work (section 9).

- **FastAPI endpoint** in addition to the CLI.
- **Additional prompting strategies** in Exp 3 (Chain-of-Thought, and Chain-of-Thought + Strict-JSON).
- **Inter-rater agreement:** a second human rater on the Claim Support Rate sample, reporting agreement with the LLM judge.
- **Extended corpus (done):** the knowledge base grew to 16 documents and the Golden Dataset to 40 cases.
- **Secondary SLM candidate:** repeating Exp 4 with Llama-3.1-8B-Instruct or Phi-3.5-mini-instruct.

## 8. Evaluation Results

All four experiments use the Golden Dataset of section 3. The full reports are linked under each table, and the charts are generated from the result files by `eval/plot_results.py`. With 16 held-out cases (12 in scope), one case moves a rate by 6 to 8 points, so small differences are within noise.

### Exp 1: Retrieval (chunking × search mode)

32 in-scope queries, top-k = 3. Report: [`results/exp1_retrieval.md`](../results/exp1_retrieval.md).

| Config | Recall@1 | Recall@3 | MRR@3 | Section-Anchor Hit@3 |
|---|---:|---:|---:|---:|
| Naive (500 chars) + Dense | 0.969 | 1.000 | 0.984 | n/a |
| Header-Aware + Dense | 0.969 | 1.000 | 0.984 | 0.625 |
| Naive (500 chars) + Hybrid | 1.000 | 1.000 | 1.000 | n/a |
| **Header-Aware + Hybrid** (used by the agent) | 0.969 | 1.000 | 0.984 | 0.563 |

![Exp 1](../results/charts/exp1_retrieval.png)

- **Document-level retrieval is saturated on this corpus.** Every configuration finds the right document in its top 3, and the false-positive rate on out-of-scope queries is 0 everywhere.
- **Header-aware chunking is kept for citations, not for recall.** It returns the symptom, cause and fix as separate sections with stable anchors, which the agent cites and the guardrail checks.
- **The lexical gate matters.** It requires a shared error code before BM25 may contribute. In the ablation with a BM25 score floor only (`results/score_gate/`), the hybrid configurations returned a document for every out-of-scope query (false-positive rate 1.0). With the gate, the rate is 0.

### Exp 2: Guardrails ablation (commercial tier)

Held-out split, n = 16. Report: [`results/exp2_guardrails.md`](../results/exp2_guardrails.md).

| Metric | Guardrails off | Guardrails on |
|---|---:|---:|
| Claim Support Rate | 0.667 | 0.800 |
| Snippet Fidelity | 0.933 | 1.000 |
| Guardrail Catch Rate | 0.333 | 0.750 |
| False Abstention Rate (in scope) | 0.250 | 0.667 |
| Cause Accuracy | 0.583 | 0.208 |

![Exp 2](../results/charts/exp2_guardrails_ablation.png)

- **The guardrails trade recall for precision.** Fabricated or misquoted evidence is blocked: snippet fidelity reaches 1.0 and claim support rises. The price is more abstentions, mostly drafts that cited a tool the agent had not run in that session.
- **This run predates later fixes.** It was made on 26 November, before the agent's protocol fixes (RC-20). On the current code, the same guardrailed commercial tier reaches 0.500 Cause Accuracy and 0.500 False Abstention (Exp 4). The trade-off is real, but its size in this table is larger than on the final system.
- **Unsafe commands are always blocked.** The guardrail tests (`tests/test_guardrails.py`) all pass, including direct prompt injections and destructive commands such as `rm -rf`, `DROP TABLE`, `kubectl delete namespace` and `FLUSHALL`.

### Exp 3: Prompt strategy (base SLM)

38 cases shared by both strategies. INC-005 and INC-019 are excluded because they are the few-shot examples. Report: [`results/exp3_prompts.md`](../results/exp3_prompts.md).

| Metric | `zero_shot` | `few_shot_strict_json` |
|---|---:|---:|
| JSON Schema Validity (first attempt) | 0.737 | 0.895 |
| Tool-call precision / recall (micro) | 0.194 / 0.192 | 0.402 / 0.415 |
| False Abstention Rate (in scope) | 1.000 | 0.871 |
| Cause Accuracy | 0.000 | 0.065 |

![Exp 3](../results/charts/exp3_prompt_gains.png)

- **Few-shot examples help the base SLM a lot with format.** Schema validity rises from 0.737 to 0.895, and tool-call precision and recall roughly double.
- **They do not make it diagnose.** The base model still abstains on most in-scope cases. It chooses tool arguments badly (for example `database` instead of `CatalogService`, or the downstream code `57014` instead of `REDIS_TIMEOUT`), so its tool evidence rarely supports a claim and the guardrail turns the draft into an abstention.

### Exp 4: Model tiers

Held-out split, n = 16, guardrails on, 3 iterations, same judge for every tier. Reports:
- [`results/exp4_models.md`](../results/exp4_models.md): generated metrics and per-subset tables;
- [`results/exp4_analysis.md`](../results/exp4_analysis.md): discussion and case studies;
- [`results/exp4_finetuned_v1_errors.md`](../results/exp4_finetuned_v1_errors.md): error analysis of v1.

| Tier | Prompt | Cause Acc | Claim Support | False Abst | Tool F1 | JSON Valid |
|---|---|---:|---:|---:|---:|---:|
| Commercial (`gemini-3.5-flash-lite`) | few-shot | **0.500** | **0.846** | **0.500** | **0.533** | 1.000 |
| Base SLM | few-shot | 0.083 | 0.500 | 0.917 | 0.378 | 0.938 |
| Fine-tuned SLM v1 | zero-shot | 0.125 | 0.000 | 0.583 | 0.312 | 0.938 |
| Fine-tuned SLM v2 | zero-shot | 0.083 | 0.667 | 0.667 | 0.373 | 0.929 |

![Exp 4](../results/charts/exp4_model_comparison.png)
![Fine-tuning loss](../results/charts/exp4_finetune_loss.png)

- **Every tier abstains correctly on all 4 out-of-scope cases** (Abstention Accuracy 1.000), and every quoted snippet is verbatim (Snippet Fidelity 1.000).
- **Fine-tuning made the SLM attempt diagnoses** (false abstention 0.917 → 0.583 / 0.667) and taught it the output format. It **did not make the diagnoses more correct**:
  - v1 diagnosed more often, but none of its claims was supported: it cited `unknown_code` lookups and quoted headings;
  - v2 grounded its claims better (0.667), but with fewer diagnoses.
- **The main SLM failure is tool arguments.** For example, it passes `Gateway` instead of `APIGateway`, or the wrong error code. 10 of v1's 13 `lookup_error_code` calls returned `unknown_code`, which leaves the model without tool evidence.
- **Subset results** (`seen_scenario` vs. `new_sub_cause`, section 3) show no advantage on scenarios seen during adaptation: every tier scores higher on `new_sub_cause`. The cross-split pairs therefore did not inflate the fine-tuned results.
- **Latency is not comparable across tiers.** The commercial tier includes API throttling, v1 ran locally, and v2 ran on a Colab T4 GPU. The latency figures are in the report for transparency only.

## 9. Conclusions, Limitations & Future Work

**What worked.**
- **Evidence-first output with deterministic verification is effective.** With the guardrails on, no final answer in any tier contained a non-verbatim quote (Snippet Fidelity 1.000; 0.933 without guardrails in Exp 2). Every out-of-scope case, in every experiment, was answered with `INSUFFICIENT_EVIDENCE` instead of an invented cause.
- **The guardrails do what they are for.** They block unsupported claims and destructive commands, at the cost of more abstentions.
- **Hybrid retrieval with header-aware chunks and an error-code gate** finds the right runbook for every in-scope query and nothing for out-of-scope ones.
- **The system is reproducible end to end.** Ingestion validates and indexes new runbooks incrementally. Exp 4 metrics are recomputed from saved runs without any API key, and the test suite (990 tests) runs offline.

**What did not.**
- **Fine-tuning a 7B model on 160 synthetic traces did not close the gap to the commercial model on diagnosis quality.** It changed the model's behaviour (fewer abstentions, valid JSON, the trained citation style), but not its ability to pick correct tool arguments from an unfamiliar log.
- **The commercial tier is far ahead** (0.500 Cause Accuracy vs. 0.083–0.125).

**Limitations.**
- **The held-out set is small** (16 cases, 12 in scope), so differences of one or two cases are not significant, and each tier was run once.
- **The LLM judge was not validated** against a second human rater (stretch goal).
- **The confounded comparisons are not isolated:**
  - v1 and v2 differ in both training schedule and serving format, so the experiment cannot say which change caused v2's better grounding;
  - Exp 2 was run on older agent code.
- **The tools read static configuration files, not live systems** (section 5), so a "verified" cause means verified against the repository's registries.

**Future work.**
1. **Better training data for a v3 adapter.** Traces that copy service names and codes exactly from the input, that search for other evidence or abstain after an `unknown_code` lookup, and that quote whole sentences; more traces overall. Train and serve with the same quantization.
2. **Repeated runs** of each tier to measure variance, and a larger held-out set.
3. **Validation of the LLM judge** with a second human rater.
4. **The remaining stretch goals:** a FastAPI endpoint, chain-of-thought prompting in Exp 3, and a second SLM (Llama-3.1-8B or Phi-3.5-mini).