# RootCause: Evidence-Grounded Backend Incident Diagnosis

RootCause is an LLM agent that takes a backend error log or a symptom description and returns a **root-cause diagnosis in which every claim is cited**. Each claim points either to a runbook section retrieved through RAG or to the output of a diagnostic tool. When the evidence is not strong enough, the agent answers `INSUFFICIENT_EVIDENCE` instead of guessing.

The system combines:
- **Hybrid RAG:** BM25 and BGE dense embeddings fused with Reciprocal Rank Fusion (RRF), over header-aware runbook chunks;
- **A ReAct agent** that decides at each step whether to search, call a tool, or answer;
- **Four diagnostic tools** exposed through a **FastMCP** server;
- **Input and output guardrails** that check prompt safety, citation grounding and command safety;
- **A QLoRA fine-tuned Qwen-2.5-7B-Instruct**, compared with a commercial LLM and the base SLM on a 40-case Golden Dataset.

> University project: *LLMs*, UBB Cluj, 2026–2027. Code freeze tag: `v1.0-freeze`.

## Contents
1. [Architecture](#1-architecture)
2. [Repository layout](#2-repository-layout)
3. [Setup](#3-setup)
4. [Usage: ingest and diagnose](#4-usage-ingest-and-diagnose)
5. [Reproducing the experiments](#5-reproducing-the-experiments)
6. [Fine-tuned model](#6-fine-tuned-model)
7. [Results summary](#7-results-summary)
8. [Tests](#8-tests)
9. [Documentation and reports](#9-documentation-and-reports)

---

## 1. Architecture

```mermaid
flowchart LR
    U[Error log / symptom<br/>src.cli] --> IG[Input guardrail<br/>sanitize & validate]
    IG --> A[ReAct agent<br/>src.agent]
    A -- search_runbooks --> R[Hybrid retriever<br/>BM25 + BGE + RRF]
    R --> C[(ChromaDB<br/>runbooks_header / runbooks_naive)]
    A -- tool calls --> M[FastMCP server<br/>src.mcp_server]
    M --> T1[parse_stack_trace]
    M --> T2[lookup_error_code]
    M --> T3[check_service_dependencies]
    M --> T4[validate_remediation_command]
    A --> L{{LLM tier<br/>commercial / base SLM / fine-tuned SLM}}
    A --> OG[Output guardrail<br/>citations + command allowlist]
    OG -- rejected draft --> A
    OG --> D[Cited diagnosis<br/>or INSUFFICIENT_EVIDENCE]
    I[src.ingest<br/>validate + SHA-256 manifest] --> C
```

| Component | Module | What it does |
|---|---|---|
| Ingestion | `src/ingest.py` | Validates each runbook: UTF-8, front-matter `doc_id`, and the required `##` sections. Chunks valid runbooks header-aware (or naive, for the Exp 1 comparison) and embeds them with `BAAI/bge-small-en-v1.5` into ChromaDB. A SHA-256 manifest skips unchanged files. Invalid files are reported and not indexed. |
| Retrieval | `src/retriever.py` | Dense-only or hybrid (BM25 + dense with RRF) search, with relevance thresholds and a lexical gate. The gate requires a shared error code, so out-of-scope queries return nothing. |
| Tools / MCP | `src/mcp_server.py` | FastMCP server with the 4 diagnostic tools, backed by `data/config/` (error registry, service topology, command allowlist). |
| Agent | `src/agent.py`, `src/prompts.py` | ReAct loop with a strict JSON protocol (`{thought, actions}` or `{thought, final}`), up to 3 iterations by default, and two prompt strategies: `zero_shot` and `few_shot_strict_json`. |
| Guardrails | `src/guardrails.py` | **Input:** prompt-injection, toxicity and off-topic checks, plus log sanitization. **Output:** every claim must cite a retrieved runbook section or a tool that actually ran, with snippets quoted verbatim. Remediation commands must pass the allowlist (`rm -rf`, `DROP TABLE`, `FLUSHALL`, … are blocked). |
| LLM clients | `src/slm_client.py` | OpenAI-compatible clients for the 3 tiers: commercial API, base SLM (Ollama) and fine-tuned SLM (`llama-server` or a Colab endpoint). |
| CLI | `src/cli.py` | User-facing entry point. Takes input from a file, an argument or stdin. Prints a human-readable report or `--json`, and reports setup errors clearly. |
| Fine-tuning data | `src/finetune/prepare_traces.py` | Generates the ChatML ReAct traces used for QLoRA, including self-correction traces in which the blocked drafts carry `weight: 0`. |

More detail, including the ingestion diagram and the design rationale, is in [`docs/Architecture_and_Plan.md`](docs/Architecture_and_Plan.md) and the original RFC [`docs/RootCause_RFC.pdf`](docs/RootCause_RFC.pdf).

## 2. Repository layout

```
data/
  runbooks/                 16 runbooks and post-mortems (+ _TEMPLATE.md for new ones)
  config/                   error_registry.json, topology.json, command_allowlist.json
  golden_dataset.json       40 cases (32 in-scope, 8 out-of-scope), adaptation / held_out split
  golden_dataset_groups.json  scenario groups and the held-out subsets used in Exp 4
  gd_batches/               per-domain sources merged into the Golden Dataset
  finetune/                 traces.jsonl (192 traces), curation files, adapter README
src/                        ingest, retriever, MCP server, agent, guardrails, prompts, clients, CLI
eval/                       experiment scripts (Exp 1-4) and chart generation
notebooks/                  QLoRA v1 (finetune_unsloth.ipynb) and v2 + serving (finetune_v2_and_serve.ipynb)
results/                    reports (.md), metrics (.json/.csv), raw runs, charts/
docs/                       Architecture_and_Plan.md, RFC, diagrams/
tests/                      pytest suite
```

## 3. Setup

**Requirements:** Python 3.12 or newer (tested on 3.12, 3.13 and 3.14). No GPU is needed for ingestion, the commercial tier or the tests. The local SLM tiers need [Ollama](https://ollama.com) or a GPU server (see [section 6](#6-fine-tuned-model)).

```bash
git clone https://github.com/dianatimis24/LLMs-project.git
cd LLMs-project
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# Linux / macOS:         source .venv/bin/activate
pip install -r requirements.txt
```

The first ingestion downloads the embedding model `BAAI/bge-small-en-v1.5` from Hugging Face (~130 MB).

### Environment variables (`.env`)

Create a `.env` file in the repository root. It is git-ignored: **never commit it**.

```dotenv
# Commercial tier (any OpenAI-compatible API). The experiments used Gemini:
OPENAI_API_KEY=<your Gemini API key>
ROOTCAUSE_LLM_MODEL=gemini-3.5-flash-lite
ROOTCAUSE_LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/

# LLM-as-judge for Exp 2-4 (defaults to the agent model if unset)
ROOTCAUSE_JUDGE_MODEL=gemini-3.5-flash-lite

# Base SLM (defaults shown; Ollama must be running locally)
# ROOTCAUSE_SLM_MODEL=qwen2.5:7b-instruct-q4_K_M
# ROOTCAUSE_SLM_BASE_URL=http://localhost:11434/v1

# Fine-tuned SLM endpoint (llama-server or the Colab tunnel, see section 6)
# ROOTCAUSE_FINETUNED_SLM_MODEL=rootcause-qwen2.5-7b-ft
# ROOTCAUSE_FINETUNED_SLM_BASE_URL=http://127.0.0.1:8089/v1
```

| Variable | Used by | Default |
|---|---|---|
| `OPENAI_API_KEY` | commercial tier and judge | none (required for the commercial tier) |
| `ROOTCAUSE_LLM_MODEL`, `ROOTCAUSE_LLM_BASE_URL` | commercial tier | `gpt-4o-mini`, OpenAI |
| `ROOTCAUSE_JUDGE_MODEL`, `ROOTCAUSE_JUDGE_BASE_URL` | evaluation judge | the agent model and URL |
| `ROOTCAUSE_SLM_MODEL`, `ROOTCAUSE_SLM_BASE_URL`, `ROOTCAUSE_SLM_API_KEY` | base SLM | `qwen2.5:7b-instruct-q4_K_M`, `http://localhost:11434/v1`, `ollama` |
| `ROOTCAUSE_FINETUNED_SLM_MODEL`, `ROOTCAUSE_FINETUNED_SLM_BASE_URL` | fine-tuned SLM | `rootcause-qwen2.5-7b-ft`, none |
| `ROOTCAUSE_LLM_MAX_RETRIES` | commercial client retries on 429/5xx | `6` |

For the base SLM: `ollama pull qwen2.5:7b-instruct-q4_K_M`.

## 4. Usage: ingest and diagnose

### Ingest the runbooks

```bash
python -m src.ingest --dir data/runbooks --mode both
```

This builds both ChromaDB collections (`runbooks_header`, `runbooks_naive`) in `chroma_db/` and records file hashes in `ingestion_manifest.db`. Running it again only re-indexes new or changed files. A file that fails validation is logged as `INVALID: ... (not indexed)` and the command exits with code `1`. To add a runbook, copy [`data/runbooks/_TEMPLATE.md`](data/runbooks/_TEMPLATE.md).

### Diagnose an error

```bash
# from a log file (commercial tier by default)
python -m src.cli --log-file path/to/error.log

# from a one-line symptom, with the local base SLM
python -m src.cli --query "OrderService returns SQLSTATE 53300 at peak" --model base_slm

# from stdin, as JSON
python -m src.cli --json < error.log
```

| Option | Meaning |
|---|---|
| `--model {commercial,base_slm,finetuned_slm}` | LLM tier (default `commercial`) |
| `--prompt-strategy {zero_shot,few_shot_strict_json}` | default: `zero_shot` for `finetuned_slm`, otherwise `few_shot_strict_json` |
| `--max-iterations N` | model turns, the last one being the final answer (default `3`, as in the experiments) |
| `--base-url URL` | override the model endpoint |
| `--json` | machine-readable output |
| `--no-trace`, `--trace-dir DIR` | control the session trace (default: written under `results/traces/`) |

The report shows the status (`DIAGNOSED` or `INSUFFICIENT_EVIDENCE`), the cause, each claim with its citation, and the remediation steps. Commands that fail the allowlist are marked *do NOT run*.

Exit codes:
- `0`: success;
- `1`: the diagnosis failed;
- `2`: setup error, for example a missing index, an unreachable model server or a missing API key; the message says how to fix it;
- `130`: interrupted.

The agent has a lower-level entry point too: `python -m src.agent --help`. Among other options, it has `--disable-guardrails` and `--chunking` / `--mode` for the ablations. The MCP server can also run on its own over stdio: `python -m src.mcp_server`.

## 5. Reproducing the experiments

All experiments use the Golden Dataset in `data/golden_dataset.json`. Exp 2–4 store every raw agent run, so with `--from-runs` the metrics are recomputed **without calling the agent again**:
- **Exp 4** also stores the judge verdicts, so re-scoring needs no API key at all.
- **Exp 2 and 3** call the judge again, which needs the judge key. Add `--no-judge` to get the deterministic rubric metrics offline.

| Exp | Question | Re-score saved runs | Full re-run |
|---|---|---|---|
| 1 | Chunking × search mode | not needed (no LLM) | `python -m eval.eval_retrieval --ingest` |
| 2 | Guardrails on vs. off (commercial) | `python -m eval.grounding_eval --tier commercial_guardrails --guardrails --from-runs` (and `--tier commercial_no_guardrail`) | same, with `--rerun --rpm 12` |
| 3 | `zero_shot` vs. `few_shot_strict_json` (base SLM) | `python -m eval.eval_prompts --model base_slm --split all --from-runs --run-id 20261208T080000Z` | `python -m eval.eval_prompts --model base_slm --split all --rpm 8` |
| 4 | Commercial vs. base SLM vs. fine-tuned SLM (held-out) | `python -m eval.eval_models --from-runs --include-v1` | `python -m eval.eval_models --rerun --run-tiers commercial base_slm finetuned_slm --rpm 12` (the SLM endpoints must be running) |

Charts for all four experiments:

```bash
python -m eval.plot_results          # writes results/charts/*.png
```

Notes:
- Every script has `--help`. The judge is `gemini-3.5-flash-lite` in every experiment, so all tiers are graded by the same judge.
- Free API tiers are rate-limited. Use `--rpm` to throttle; transient 429/503 errors are retried automatically.
- `results/score_gate/` holds an Exp 1 ablation with `--lexical-gate score` (BM25 score floor only). There, the hybrid configurations return a runbook for **every** out-of-scope query (false-positive rate 1.0), which is why the default gate requires a shared error code.

## 6. Fine-tuned model

| | v1 | v2 |
|---|---|---|
| Base model | `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` | same |
| Data | 192 traces (160 train / 32 val), adaptation split only | same |
| QLoRA | r = 16, α = 32, all attention + MLP projections | same |
| Training | 3 epochs (60 steps), Colab T4 | 1.5 epochs (30 steps), best checkpoint by validation loss |
| Notebook | [`notebooks/finetune_unsloth.ipynb`](notebooks/finetune_unsloth.ipynb) | [`notebooks/finetune_v2_and_serve.ipynb`](notebooks/finetune_v2_and_serve.ipynb) |
| Served as | LoRA → GGUF on `llama-server` (local) | native bnb-4bit Transformers in Colab, OpenAI-compatible FastAPI server; Exp 4 evaluated it from the same Colab runtime |
| Training log | `results/finetune_training_log.json` | `results/finetune_v2_training_log.json` |

**Loading the exported LoRA adapter (v1).** The adapter is published as a GitHub release: [`v0.1-rc25-lora`](https://github.com/dianatimis24/LLMs-project/releases/tag/v0.1-rc25-lora). [`data/finetune/README.md`](data/finetune/README.md) gives the step-by-step options:
- **A.** Unsloth / PEFT in Colab;
- **B.** Ollama with a merged GGUF;
- **C.** `llama-server` with the base model plus the LoRA adapter (the setup used in Exp 4).

Once a server is up:

```bash
export ROOTCAUSE_FINETUNED_SLM_BASE_URL=http://127.0.0.1:8089/v1   # PowerShell: $env:ROOTCAUSE_FINETUNED_SLM_BASE_URL="..."
python -m src.cli --model finetuned_slm --query "OrderService returns SQLSTATE 53300 at peak"
```

The training traces can be regenerated with `python -m src.finetune.prepare_traces --help`.

## 7. Results summary

### Exp 1: Retrieval (32 in-scope queries)

| Config | Recall@1 | Recall@3 | MRR@3 | Section-Anchor Hit@3 |
|---|---:|---:|---:|---:|
| Naive (500 chars) + Dense | 0.969 | 1.000 | 0.984 | n/a |
| Header-Aware + Dense | 0.969 | 1.000 | 0.984 | 0.625 |
| Naive (500 chars) + Hybrid | 1.000 | 1.000 | 1.000 | n/a |
| **Header-Aware + Hybrid** (used by the agent) | 0.969 | 1.000 | 0.984 | 0.563 |

False-positive rate on out-of-scope queries is 0.000 for every configuration. Document-level retrieval is essentially saturated on this corpus. Header-aware chunks are kept because they return the symptom, cause and fix as separate, citable sections. → [`results/exp1_retrieval.md`](results/exp1_retrieval.md)

### Exp 2: Guardrails ablation (commercial LLM, held-out, n = 16)

| Metric | Guardrails off | Guardrails on |
|---|---:|---:|
| Claim Support Rate | 0.667 | **0.800** |
| Snippet Fidelity | 0.933 | **1.000** |
| Guardrail Catch Rate | 0.333 | **0.750** |
| False Abstention Rate (in-scope) | **0.250** | 0.667 |
| Cause Accuracy | **0.583** | 0.208 |

The guardrails trade recall for precision: fewer unsupported claims, but more abstentions. This run is from 26 Nov, on agent code from before the later protocol fixes. With the current code, the guardrailed commercial tier reaches 0.500 Cause Accuracy (Exp 4). → [`results/exp2_guardrails.md`](results/exp2_guardrails.md)

### Exp 3: Prompt strategy (base SLM, 38 shared cases)

| Metric | `zero_shot` | `few_shot_strict_json` |
|---|---:|---:|
| JSON Schema Validity (first attempt) | 0.737 | **0.895** |
| Tool-call precision / recall (micro) | 0.194 / 0.192 | **0.402 / 0.415** |
| False Abstention Rate (in-scope) | 1.000 | **0.871** |
| Cause Accuracy | 0.000 | **0.065** |

→ [`results/exp3_prompts.md`](results/exp3_prompts.md)

### Exp 4: Model tiers (held-out, n = 16, guardrails on, 3 iterations)

| Tier | Prompt | Cause Acc | Claim Support | False Abst | Tool F1 | JSON Valid |
|---|---|---:|---:|---:|---:|---:|
| Commercial (`gemini-3.5-flash-lite`) | few-shot | **0.500** | **0.846** | **0.500** | **0.533** | 1.000 |
| Base SLM (`qwen2.5:7b-instruct-q4_K_M`) | few-shot | 0.083 | 0.500 | 0.917 | 0.378 | 0.938 |
| Fine-tuned SLM v1 (3 ep, GGUF) | zero-shot | 0.125 | 0.000 | 0.583 | 0.312 | 0.938 |
| Fine-tuned SLM v2 (1.5 ep, bnb-4bit) | zero-shot | 0.083 | 0.667 | 0.667 | 0.373 | 0.929 |

Abstention accuracy on out-of-scope cases is 1.000 for every tier. Fine-tuning reduced over-abstention compared with the base SLM, and v2 cites its evidence better. Neither version improved cause accuracy, and the commercial tier still leads clearly. The analysis traces the gap mainly to imprecise tool arguments and quote-copying errors. Latency is not comparable across tiers (see the report).
→ [`results/exp4_models.md`](results/exp4_models.md) (generated metrics, per-subset breakdown) · [`results/exp4_analysis.md`](results/exp4_analysis.md) (discussion and case studies) · [`results/exp4_finetuned_v1_errors.md`](results/exp4_finetuned_v1_errors.md) (error log)

### Charts

| | |
|---|---|
| ![Exp 1](results/charts/exp1_retrieval.png) | ![Exp 2](results/charts/exp2_guardrails_ablation.png) |
| ![Exp 3](results/charts/exp3_prompt_gains.png) | ![Exp 4 loss](results/charts/exp4_finetune_loss.png) |

![Exp 4 model comparison](results/charts/exp4_model_comparison.png)

## 8. Tests

```bash
pytest -v
```

The suite (990 tests) covers ingestion and validation, retrieval, the MCP tools, the agent protocol, guardrails, prompts, LLM clients, the CLI, the Golden Dataset integrity and split rules, trace generation and all evaluation scripts. It runs offline: no API key, model server or GPU is needed.

## 9. Documentation and reports

| Document | Content |
|---|---|
| [`docs/RootCause_RFC.pdf`](docs/RootCause_RFC.pdf) | Original project proposal (RFC) |
| [`docs/Architecture_and_Plan.md`](docs/Architecture_and_Plan.md) | Architecture, ingestion, Golden Dataset, RAG, agent, MCP, guardrails, model choices |
| [`results/exp1_retrieval.md`](results/exp1_retrieval.md) | Exp 1: retrieval benchmark |
| [`results/exp2_guardrails.md`](results/exp2_guardrails.md) | Exp 2: guardrails ablation |
| [`results/exp3_prompts.md`](results/exp3_prompts.md) | Exp 3: prompt strategies |
| [`results/exp4_models.md`](results/exp4_models.md) | Exp 4: model tier metrics (generated by `eval/eval_models.py`) |
| [`results/exp4_analysis.md`](results/exp4_analysis.md) | Exp 4: analysis and case studies |
| [`results/exp4_finetuned_v1_errors.md`](results/exp4_finetuned_v1_errors.md) | Fine-tuned v1 error analysis |
| [`results/grounding_commercial_guardrails.md`](results/grounding_commercial_guardrails.md), [`results/grounding_commercial_no_guardrail.md`](results/grounding_commercial_no_guardrail.md) | Per-case evidence tables, commercial tier (with / without guardrails) |
| [`results/grounding_base_slm.md`](results/grounding_base_slm.md) | Per-case evidence tables, base SLM |
| [`results/grounding_finetuned.md`](results/grounding_finetuned.md) | Per-case evidence tables, fine-tuned SLM |
| [`data/finetune/README.md`](data/finetune/README.md) | Fine-tuning dataset, training configuration, adapter download and loading |