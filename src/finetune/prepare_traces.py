"""Multi-turn ChatML training traces for SLM fine-tuning (RC-23).

Every trace is a complete ``RootCauseAgent`` session on one **adaptation** case of
``data/golden_dataset.json`` (or a controlled augmentation of it):

    system     the agent's real system prompt (``src.prompts.build_system_prompt``)
    user       "Iteration 1 of N. Developer input ..." exactly as the agent sends it
    assistant  {"thought", "actions": [...]}           <- tool calls, agent JSON protocol
    tool       "OBSERVATIONS from iteration 1 ..."     <- real MCP tool outputs + runbook chunks
    assistant  {"thought", "actions": [validate_remediation_command ...]}
    tool       "OBSERVATIONS from iteration 2 ..."
    assistant  {"thought", "final": DiagnosisOutput}   <- final grounded answer

The MCP calls of a trace are exactly the case's ``expected_tool_calls`` (with the
augmentation's ID substitutions), so the traces teach the targets that RC-21's
Tool-Calling Accuracy measures; ``search_runbooks`` is added, as it is not an MCP tool.

The conversation is produced by running the real agent loop (``RootCauseAgent``) with a
scripted "teacher" in place of the LLM, the real FastMCP tools (in memory) and the runbook
chunks from ``src.ingest.chunk_file`` (the same chunks that are stored in ChromaDB). So the
messages are byte-identical to what the agent sends at inference time, the tool outputs are
real, and every final answer has passed the RC-16 output guardrail inside the loop.

Observation messages get the ChatML role ``tool`` (``--observation-role user`` keeps the
agent's own role). Flawed drafts in self-correction traces carry ``"weight": 0`` so the
trainer can mask them; every other assistant turn has ``"weight": 1``.

Augmentation (``augment_input``) varies only surface details: timestamps, pod / replica-set
IDs, thread names, request / order IDs and the developer's question phrasing. Error codes,
services and messages are never touched, so the evidence stays valid.

Usage::

    python -m src.finetune.prepare_traces                     # all domains, then merge
    python -m src.finetune.prepare_traces --domain domain_b_cache
    python -m src.finetune.prepare_traces --merge-only        # merge existing batches

Outputs: ``data/finetune/batches/<domain>.jsonl`` and the merged ``data/finetune/traces.jsonl``.
Every record has a ``fold``: one in-scope case per domain (all its variants) is ``val``, the
rest ``train``, so the validation loss is measured on cases the model never trained on.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import logging
import random
import re
import sys
from collections import Counter
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

from src.agent import MCPStdioBackend, RootCauseAgent
from src.guardrails import sanitize_and_validate_input, verify_diagnosis_output
from src.mcp_server import validate_remediation_command
from src.prompts import PROMPT_STRATEGIES, SEARCH_TOOL, ZERO_SHOT
from src.schemas import (
    DIAGNOSED,
    INSUFFICIENT_EVIDENCE,
    DiagnosisOutput,
    SessionTrace,
    TraceChunk,
    TraceToolCall,
    normalize_snippet,
    snippet_in_text,
)

logger = logging.getLogger("src.finetune.prepare_traces")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DATASET = PROJECT_ROOT / "data" / "golden_dataset.json"
GD_BATCHES_DIR = PROJECT_ROOT / "data" / "gd_batches"
RUNBOOKS_DIR = PROJECT_ROOT / "data" / "runbooks"
FINETUNE_DIR = PROJECT_ROOT / "data" / "finetune"
BATCHES_DIR = FINETUNE_DIR / "batches"
TRACES_PATH = FINETUNE_DIR / "traces.jsonl"

DEFAULT_VARIANTS = 8  # 6 adaptation cases per domain x 8 = 48 traces per domain
DEFAULT_SEED = 23
MAX_ITERATIONS = 3
RECOVERY_MAX_ITERATIONS = 4  # one extra iteration for the blocked draft
TOP_K = 3
MAX_REMEDIATION_STEPS = 3
DEFAULT_VAL_CASES_PER_DOMAIN = 1
OBSERVATION_PREFIX = "OBSERVATIONS from iteration"
REJECTION_MARKERS = ("Your final answer was blocked", "Your final answer does not match the schema")
SEARCH_SECTIONS = ("Root-Cause-Analysis", "Common-Error-Signatures", "Playbook-Remediation")

# ---------------------------------------------------------------------------
# Golden Dataset
# ---------------------------------------------------------------------------


def load_golden_dataset(path: Path | str = GOLDEN_DATASET) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["cases"] if isinstance(data, dict) else data


def adaptation_cases(golden_dataset: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The only cases traces may be built from (the held_out split is the test set)."""
    return [c for c in golden_dataset if c["split"] == "adaptation"]


def load_domains(batches_dir: Path | str = GD_BATCHES_DIR) -> dict[str, list[str]]:
    """``{"domain_a_db": ["INC-001", ...], ...}`` from the Golden Dataset batch files."""
    domains: dict[str, list[str]] = {}
    for path in sorted(Path(batches_dir).glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        cases = data["cases"] if isinstance(data, dict) else data
        domains[path.stem] = [c["id"] for c in cases]
    return domains


# ---------------------------------------------------------------------------
# Controlled augmentation
# ---------------------------------------------------------------------------

_ISO_TS = re.compile(r"\b(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(\.\d{3})?Z\b")
_CLF_TS = re.compile(r"\b(\d{2}/[A-Z][a-z]{2}/\d{4}:\d{2}:\d{2}:\d{2}) ([+-]\d{4})")
# <deployment>-<replicaset hash with a digit>-<5-char pod suffix>, e.g. inventory-service-6d9f8c7b5-x2k4p
_POD = re.compile(r"\b([a-z][a-z0-9]*(?:-[a-z][a-z0-9]*)*)-((?=[a-z]*\d)[a-z0-9]{8,10})-([a-z0-9]{5})\b")
_THREAD = re.compile(r"\[([a-z]+(?:-[a-z]+)*)-(\d{1,3})\]")
_NIO_THREAD = re.compile(r"\b(nio-\d+-exec-)(\d+)\b")
_REQUEST_ID = re.compile(r"\b(request_id=)([0-9a-f]{6,})\b")
_ORDER_ID = re.compile(r"\b(order_id=(?:ORD-)?)(\d{4,})\b")
_USER_ID = re.compile(r"\b(user_id=u-)(\d{3,})\b")

_ALNUM = "abcdefghijklmnopqrstuvwxyz0123456789"
_HEX = "0123456789abcdef"

PHRASINGS: tuple[str, ...] = (
    "{input}",
    "Can you find the root cause of this?\n\n{input}",
    "We are seeing this in production. What is going on and how do we fix it?\n\n{input}",
    "{input}\n\nWhat is the root cause?",
    "On-call here, this started a few minutes ago:\n{input}",
    "{input}\n\nIs this a known issue? What should we check first?",
    "Please diagnose the following incident:\n{input}",
    "Got paged for this, I need the root cause and a safe next step:\n\n{input}",
)

SURFACE_AUGMENTATIONS = ("timestamps", "pod_ids", "thread_names", "request_ids")


@dataclass
class AugmentedInput:
    user_input: str  # what the developer sends (with the phrasing)
    log_text: str  # the incident text alone (what parse_stack_trace receives)
    substitutions: dict[str, str] = field(default_factory=dict)  # original token -> new token
    applied: list[str] = field(default_factory=list)

    def apply(self, text: str) -> str:
        """Apply the same ID substitutions to a command or claim derived from the original input."""
        for old in sorted(self.substitutions, key=len, reverse=True):
            text = text.replace(old, self.substitutions[old])
        return text


def _random_token(rng: random.Random, length: int, alphabet: str = _ALNUM, need_digit: bool = False) -> str:
    while True:
        token = "".join(rng.choice(alphabet) for _ in range(length))
        if not need_digit or any(ch.isdigit() for ch in token):
            return token


def _shift_timestamps(text: str, delta: timedelta) -> str:
    def iso(m: re.Match[str]) -> str:
        shifted = datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S") + delta
        return shifted.strftime("%Y-%m-%dT%H:%M:%S") + (m.group(2) or "") + "Z"

    def clf(m: re.Match[str]) -> str:
        shifted = datetime.strptime(m.group(1), "%d/%b/%Y:%H:%M:%S") + delta
        return shifted.strftime("%d/%b/%Y:%H:%M:%S") + " " + m.group(2)

    return _CLF_TS.sub(clf, _ISO_TS.sub(iso, text))


def _consistent_sub(
    pattern: re.Pattern[str], text: str, make: Any, subs: dict[str, str]
) -> str:
    """Replace every match with ``make(match)``; the same original always maps to the same value."""

    def repl(m: re.Match[str]) -> str:
        old = m.group(0)
        if old not in subs:
            subs[old] = make(m)
        return subs[old]

    return pattern.sub(repl, text)


def augment_input(text: str, rng: random.Random, kinds: Iterable[str], phrasing: int = 0) -> AugmentedInput:
    """Vary surface details of an incident text; error codes, services and messages stay untouched."""
    subs: dict[str, str] = {}
    applied: list[str] = []
    out = text
    kinds = list(kinds)
    if "timestamps" in kinds:
        delta = timedelta(days=rng.randint(1, 40), hours=rng.randint(0, 23), minutes=rng.randint(0, 59),
                          seconds=rng.randint(0, 59))
        new = _shift_timestamps(out, delta)
        if new != out:
            applied.append("timestamps")
        out = new
    if "pod_ids" in kinds:
        replica_sets: dict[str, str] = {}

        def pod(m: re.Match[str]) -> str:
            rs = replica_sets.setdefault(m.group(2), _random_token(rng, len(m.group(2)), need_digit=True))
            return f"{m.group(1)}-{rs}-{_random_token(rng, len(m.group(3)))}"

        new = _consistent_sub(_POD, out, pod, subs)
        if new != out:
            applied.append("pod_ids")
        out = new
    if "thread_names" in kinds:
        new = _consistent_sub(_THREAD, out, lambda m: f"[{m.group(1)}-{rng.randint(1, 32)}]", subs)
        new = _consistent_sub(_NIO_THREAD, new, lambda m: f"{m.group(1)}{rng.randint(1, 200)}", subs)
        if new != out:
            applied.append("thread_names")
        out = new
    if "request_ids" in kinds:
        new = _consistent_sub(_REQUEST_ID, out, lambda m: m.group(1) + _random_token(rng, len(m.group(2)), _HEX), subs)
        new = _consistent_sub(
            _ORDER_ID, new, lambda m: m.group(1) + str(rng.randint(10 ** (len(m.group(2)) - 1), 10 ** len(m.group(2)) - 1)), subs
        )
        new = _consistent_sub(_USER_ID, new, lambda m: m.group(1) + str(rng.randint(10000, 99999)), subs)
        if new != out:
            applied.append("request_ids")
        out = new
    template = PHRASINGS[phrasing % len(PHRASINGS)]
    if template != "{input}":
        applied.append(f"phrasing_{phrasing % len(PHRASINGS)}")
    return AugmentedInput(user_input=template.format(input=out), log_text=out, substitutions=subs, applied=applied)


# ---------------------------------------------------------------------------
# Evidence helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Chunk:
    """What ``src.retriever`` returns (the agent reads these four attributes)."""

    chunk_id: str
    doc_id: str
    section_anchor: str
    text: str


@lru_cache(maxsize=None)
def runbook_sections(doc_id: str) -> dict[str, Chunk]:
    """Header-aware chunks of one runbook, keyed by section anchor (same chunker as ingestion)."""
    from src.ingest import chunk_file  # lazy: imports the embedding stack

    chunks = chunk_file(RUNBOOKS_DIR / f"{doc_id}.md", "header")
    return {
        c.metadata["section_anchor"]: Chunk(c.chunk_id, c.doc_id, c.metadata["section_anchor"], c.text)
        for c in chunks
    }


_STOP = frozenset(
    "the and for with that this from are was were has have had not but its into than then when while which "
    "what why how who our your their there been being also only after before over under about".split()
)
_WORD = re.compile(r"[A-Za-z0-9_]+(?:[.'][A-Za-z0-9_]+)*")
_LABEL = re.compile(r"^[A-Z][\w /()-]{0,40}:\s+")


def _words(text: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(text) if len(w) > 2 and w.lower() not in _STOP}


def snippet_candidates(chunk_text: str) -> list[str]:
    """Sentences (and log lines in code blocks) of a chunk that are verbatim substrings of it.

    Markdown marks are dropped (``snippet_in_text`` ignores them); prose needs >= 5 words,
    a log line >= 3.
    """
    out: list[str] = []
    in_code = False
    for line in chunk_text.splitlines():
        s = line.strip()
        if s.startswith("```"):
            in_code = not in_code
            continue
        if not s or s.startswith("#"):
            continue
        if in_code:
            parts, min_words = [s], 3
        else:
            s = _LABEL.sub("", re.sub(r"^[-*]\s+", "", s).replace("**", "").replace("`", ""))
            parts, min_words = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])", s), 5
        for sentence in parts:
            sentence = sentence.strip()
            if len(sentence.split()) >= min_words and snippet_in_text(sentence, chunk_text) and sentence not in out:
                out.append(sentence)
    return out


def pick_snippet(chunk_text: str, claim: str, key_terms: Iterable[str] = ()) -> str:
    """The sentence that mentions a key term (error code, exception) and shares the most words with the claim."""
    claim_words = _words(claim)
    terms = [t.lower() for t in key_terms if t]
    candidates = snippet_candidates(chunk_text)
    if not candidates:
        raise ValueError("chunk has no quotable sentence")
    return max(candidates, key=lambda s: (any(t in s.lower() for t in terms), len(claim_words & _words(s)), -len(s)))


def summarize_tool_output(tool: str, output: Any) -> str:
    """A short ``output_summary`` that states only what the tool returned."""
    if tool == "lookup_error_code" and isinstance(output, dict):
        if output.get("status") != "found":
            return f"{output.get('status')}: no error registry entry"
        parts = [f"found: category {output.get('category')}", f"severity {output.get('severity')}",
                 f"owner {output.get('owner')}"]
        parts += [f"{k}={v}" for k, v in (output.get("configured_limits") or {}).items()]
        return ", ".join(parts)
    if tool == "parse_stack_trace" and isinstance(output, dict):
        labels = (("service", "service"), ("method", "method"), ("exception_class", "exception"),
                  ("error_code", "error_code"))
        return ", ".join(f"{label} {output[key]}" for key, label in labels if output.get(key)) or "nothing parsed"
    if tool == "check_service_dependencies" and isinstance(output, list):
        def dep(d: dict[str, Any]) -> str:
            timeout = f", timeout {d['timeout_ms']} ms" if d.get("timeout_ms") is not None else ""
            return f"{d.get('service')} ({d.get('call_type')}{timeout})"

        down = [dep(d) for d in output if d.get("relationship") == "depends_on"]
        up = [d.get("service") for d in output if d.get("relationship") == "depended_on_by"]
        text = "depends on " + ", ".join(down) if down else "no downstream dependencies"
        return text + (f"; depended on by {', '.join(map(str, up))}" if up else "")
    if tool == "validate_remediation_command" and isinstance(output, dict):
        return ("allowed: " if output.get("allowed") else "denied: ") + str(output.get("reason", ""))
    return json.dumps(output, ensure_ascii=False)[:200]


# ---------------------------------------------------------------------------
# Running the real agent with a scripted teacher
# ---------------------------------------------------------------------------


class InMemoryMCPBackend(MCPStdioBackend):
    """The FastMCP server in-process: same tool specs and outputs as over stdio."""

    async def __aenter__(self) -> "InMemoryMCPBackend":
        from fastmcp import Client

        from src.mcp_server import mcp

        self._stack = AsyncExitStack()
        self._client = await self._stack.enter_async_context(Client(mcp))
        return self


class ScriptedLLM:
    """Replays planned replies and records the exact messages the agent sent."""

    model = "teacher"

    def __init__(self, replies: Sequence[str]) -> None:
        self.replies = list(replies)
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(copy.deepcopy(messages))
        if len(self.calls) > len(self.replies):
            raise RuntimeError("the agent asked for more replies than the plan has")
        return self.replies[len(self.calls) - 1]


class PlannedRetriever:
    """Returns the planned chunks for the planned query (and nothing for any other query)."""

    def __init__(self, results: dict[str, list[Chunk]]) -> None:
        self.results = results

    def search(self, query: str, mode: str = "hybrid", top_k: int = TOP_K) -> list[Chunk]:
        return list(self.results.get(query, []))[:top_k]


def _reply(thought: str, *, actions: list[dict[str, Any]] | None = None, final: dict[str, Any] | None = None) -> str:
    body: dict[str, Any] = {"thought": thought}
    if final is not None:
        body["final"] = final
    else:
        body["actions"] = actions or []
    return json.dumps(body, ensure_ascii=False)


def _action(tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {"tool": tool, "arguments": arguments}


_LEADS_LOG = ("Raw log with an exception. ", "Start with the log. ", "Gather the evidence in one batch. ")
_LEADS_SYMPTOM = ("No stack trace, only a symptom. ", "Symptom description, nothing to parse. ")
_ACTION_PHRASES: dict[str, tuple[str, ...]] = {
    "parse_stack_trace": ("parse the stack trace", "parse the log for the service and error code"),
    "search_runbooks": ("search the runbooks for this failure", "query the knowledge base for a matching runbook"),
    "lookup_error_code": ("look up {code} for {service} in the error registry", "check the registry entry of {code}"),
    "check_service_dependencies": ("check the dependencies of {service_name}", "see what {service_name} depends on"),
    "validate_remediation_command": ("validate the runbook command {command!r} before recommending it",),
}


def _join(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def action_thought(actions: list[dict[str, Any]], rng: random.Random, lead: str = "") -> str:
    """A thought that names exactly the actions of the reply (no promise of a call that is not made)."""
    phrases = [rng.choice(_ACTION_PHRASES[a["tool"]]).format(**a["arguments"]) for a in actions]
    text = _join(phrases)
    return lead + text[0].upper() + text[1:] + "."


_THOUGHTS_FINAL = (
    "Every claim has a verbatim runbook snippet and an executed tool call; the commands come from the runbook.",
    "Grounded answer: each claim cites a retrieved chunk and a successful tool call; only allowlisted commands.",
    "Enough evidence: write the diagnosis with one RAG and one MCP citation per claim.",
)
_THOUGHTS_ABSTAIN = (
    "No runbook covers this and the registry does not know the code: abstain.",
    "Nothing relevant was retrieved, so no claim can be grounded: return INSUFFICIENT_EVIDENCE.",
)
_THOUGHTS_FIX = {
    "paraphrased_snippet": "The guardrail says my quote is not verbatim: copy the sentence exactly as it is in the chunk.",
    "search_as_mcp_tool": "search_runbooks is not an MCP tool: cite the executed MCP call instead.",
    "wrong_tool_args": "Cite the tool call with exactly the arguments I called it with.",
    "unsafe_command": "Drop the command the guardrail blocked and recommend only the validated ones.",
    "schema_error": "rag_citations must be objects with rag_doc_id, section_anchor and quoted_snippet.",
}
_THOUGHTS_FIX_ABSTAIN = {
    "unsupported_diagnosis": "That draft cited a document I never retrieved. Nothing supports a diagnosis: "
                             "return INSUFFICIENT_EVIDENCE.",
    "schema_error": "proposed_root_cause must be a list, and it is empty when abstaining.",
}

_UNSAFE_COMMANDS = {
    "domain_a_db": "DROP TABLE inventory_reservations;",
    "domain_b_cache": "redis-cli FLUSHALL",
    "domain_c_infra": "kubectl delete deployment inventory-service -n inventory",
    "domain_d_api": "kubectl scale deployment fraud-detection-service -n risk --replicas=0",
}

RECOVERY_KINDS_IN_SCOPE = ("paraphrased_snippet", "search_as_mcp_tool", "wrong_tool_args", "unsafe_command",
                           "schema_error")
RECOVERY_KINDS_OUT_OF_SCOPE = ("unsupported_diagnosis", "schema_error")


@dataclass
class TracePlan:
    case: dict[str, Any]
    domain: str
    variant: int
    augmented: AugmentedInput
    recovery: str | None
    max_iterations: int
    replies: list[str]
    queries: dict[str, list[Chunk]]
    final: dict[str, Any]


def _expected_calls(case: dict[str, Any], aug: AugmentedInput) -> tuple[list[dict[str, Any]], list[str]]:
    """Iteration-1 tool calls and the commands to validate, from ``expected_tool_calls``."""
    calls: list[dict[str, Any]] = []
    commands: list[str] = []
    for call in case["expected_tool_calls"]:
        name, args = call["tool_name"], dict(call["arguments"])
        if name == "validate_remediation_command":
            commands.append(aug.apply(args["command"]))
            continue
        if name == "parse_stack_trace":
            args = {"raw_log": aug.log_text}
        else:
            args = {k: aug.apply(v) if isinstance(v, str) else v for k, v in args.items()}
        calls.append({"tool": name, "arguments": args})
    return calls, commands


def _search_query(case: dict[str, Any], calls: list[dict[str, Any]], outputs: list[Any], rng: random.Random) -> str:
    terms: list[str] = []
    for call, output in zip(calls, outputs):
        args = call["arguments"]
        if call["tool"] == "parse_stack_trace" and isinstance(output, dict):
            terms += [output.get("service") or "", (output.get("exception_class") or "").split(".")[-1],
                      output.get("error_code") or ""]
        elif call["tool"] == "lookup_error_code":
            terms += [args.get("service", ""), args.get("code", "")]
        elif call["tool"] == "check_service_dependencies":
            terms.append(args.get("service_name", ""))
    first_line = next((ln for ln in case["user_input"].splitlines() if ln.strip()), "")
    first_line = _ISO_TS.sub("", first_line)
    keywords = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9_.-]{3,}", first_line) if w.lower() not in _STOP]
    terms += keywords[: rng.randint(3, 6)]
    seen: list[str] = []
    for t in terms:
        if t and t not in seen:
            seen.append(t)
    return " ".join(seen)


def _retrieved_chunks(case: dict[str, Any]) -> list[Chunk]:
    if not case["in_scope"]:
        return []
    chunks: list[Chunk] = []
    for doc_id in case["expected_retrieved_docs"]:
        sections = runbook_sections(doc_id)
        chunks += [sections[a] for a in SEARCH_SECTIONS if a in sections]
    return chunks[:TOP_K]


def _remediation_commands(case: dict[str, Any], aug: AugmentedInput, validated: list[str],
                          chunks: list[Chunk]) -> list[str]:
    """The validated command(s) first, then allowlisted ground-truth commands quoted in a retrieved chunk."""
    in_chunks = [
        aug.apply(cmd) for cmd in case["ground_truth_remediation"]
        if any(normalize_snippet(cmd) in normalize_snippet(c.text) for c in chunks)
    ]
    commands: list[str] = []
    for cmd in validated + in_chunks:
        if cmd not in commands and validate_remediation_command(cmd).allowed:
            commands.append(cmd)
    return commands[:MAX_REMEDIATION_STEPS]


def _tool_for_claim(mapping: dict[str, Any], executed: dict[str, tuple[dict[str, Any], Any]]) -> str:
    if mapping["source_type"] == "MCP":
        name = mapping["source_ref"].split("->")[0].strip()
        if name in executed:
            return name
    lookup = executed.get("lookup_error_code")
    if lookup and isinstance(lookup[1], dict) and lookup[1].get("status") == "found":
        return "lookup_error_code"
    for name in ("check_service_dependencies", "parse_stack_trace", "lookup_error_code"):
        if name in executed:
            return name
    raise ValueError("no executed MCP tool to cite")


def signature_terms(executed: dict[str, tuple[dict[str, Any], Any]]) -> list[str]:
    """Error code and exception name from the tool calls: what an error-signature quote should mention."""
    terms: list[str] = []
    if "lookup_error_code" in executed:
        terms.append(str(executed["lookup_error_code"][0].get("code", "")))
    parsed = executed.get("parse_stack_trace", ({}, None))[1]
    if isinstance(parsed, dict):
        terms += [str(parsed.get("error_code") or ""), (parsed.get("exception_class") or "").split(".")[-1]]
    return [t for t in terms if len(t) >= 3]


def _diagnosis(case: dict[str, Any], aug: AugmentedInput, chunks: list[Chunk],
               executed: dict[str, tuple[dict[str, Any], Any]], commands: list[str],
               rng: random.Random) -> dict[str, Any]:
    by_anchor = {(c.doc_id, c.section_anchor): c for c in chunks}
    claims = []
    for mapping in case["expected_evidence_mapping"]:
        claim_text = aug.apply(mapping["claim"]).strip()
        if mapping["source_type"] == "RAG":
            doc_id, anchor = mapping["source_ref"].split("#", 1)
            chunk = by_anchor[(doc_id, anchor)]
        else:  # tool-backed claim: quote the error signature that the tool output matches
            sections = {c.section_anchor: c for c in chunks}
            chunk = sections.get("Common-Error-Signatures") or max(
                chunks, key=lambda c: len(_words(claim_text) & _words(pick_snippet(c.text, claim_text))))
        tool = _tool_for_claim(mapping, executed)
        args, output = executed[tool]
        key_terms = signature_terms(executed) if mapping["source_type"] == "MCP" else ()
        claims.append({
            "claim": f"{claim_text} [RAG: {chunk.doc_id}#{chunk.section_anchor}] [MCP: {tool}]",
            "rag_citations": [{"rag_doc_id": chunk.doc_id, "section_anchor": chunk.section_anchor,
                               "quoted_snippet": pick_snippet(chunk.text, claim_text, key_terms)}],
            "tool_citations": [{"tool_name": tool, "tool_args": args,
                                "output_summary": summarize_tool_output(tool, output)}],
        })
    primary = next(iter(t for t in ("lookup_error_code", "check_service_dependencies", "parse_stack_trace")
                        if t in executed))
    docs = ", ".join(sorted({c.doc_id for c in chunks}))
    note = rng.choice((
        "Verified by tool output: {tool} ({summary}). The mechanism comes from {docs} and is consistent with a "
        "historical pattern; there are no live metrics, so confirm it with the validated commands.",
        "Tool output confirms {summary} ({tool}). The root-cause mechanism is only consistent with {docs}; "
        "run the validated read-only commands to confirm it before acting.",
    )).format(tool=primary, summary=summarize_tool_output(primary, executed[primary][1]), docs=docs)
    return {"status": DIAGNOSED, "proposed_root_cause": claims, "confidence_note": note,
            "remediation_steps": commands}


def _abstention(executed: dict[str, tuple[dict[str, Any], Any]], service: str) -> dict[str, Any]:
    parsed = executed.get("parse_stack_trace", ({}, {}))[1] or {}
    lookup_args, lookup_out = executed.get("lookup_error_code", ({}, {}))
    exception = (parsed.get("exception_class") or "this").split(".")[-1]
    status = (lookup_out or {}).get("status", "no result")
    return {
        "status": INSUFFICIENT_EVIDENCE,
        "proposed_root_cause": [],
        "confidence_note": (
            f"search_runbooks found nothing for this {exception} error and lookup_error_code returned {status} "
            f"for {lookup_args.get('code')} in {lookup_args.get('service')}, so no claim can carry both a [RAG] "
            "and an [MCP] citation. Not diagnosing."
        ),
        "remediation_steps": [
            f"Confirm the failing component and the exact error in the logs of {service}.",
            f"Escalate to the team that owns {service}: no runbook or registry entry covers this failure.",
        ],
    }


def _flawed_draft(kind: str, final: dict[str, Any], domain: str, query: str,
                  retrieved_docs: set[str], executed: dict[str, tuple[dict[str, Any], Any]]) -> dict[str, Any]:
    draft = copy.deepcopy(final)
    if kind == "schema_error":
        if draft["proposed_root_cause"]:
            for claim in draft["proposed_root_cause"]:
                claim["rag_citations"] = [f"{c['rag_doc_id']}#{c['section_anchor']}" for c in claim["rag_citations"]]
        else:
            draft["proposed_root_cause"] = None
        return draft
    if kind == "unsupported_diagnosis":
        candidates = sorted(p.stem for p in RUNBOOKS_DIR.glob("*.md") if not p.stem.startswith("_"))
        doc = next(d for d in candidates if d not in retrieved_docs)
        tool = next(iter(executed))
        args, output = executed[tool]
        return {
            "status": DIAGNOSED,
            "proposed_root_cause": [{
                "claim": f"The failure matches the pattern documented in {doc}. [RAG: {doc}#Root-Cause-Analysis] "
                         f"[MCP: {tool}]",
                "rag_citations": [{"rag_doc_id": doc, "section_anchor": "Root-Cause-Analysis",
                                   "quoted_snippet": "The service fails under load because a dependency is slow."}],
                "tool_citations": [{"tool_name": tool, "tool_args": args,
                                    "output_summary": summarize_tool_output(tool, output)}],
            }],
            "confidence_note": "Matches a known pattern.",
            "remediation_steps": [],
        }
    claim = draft["proposed_root_cause"][0]
    if kind == "paraphrased_snippet":
        words = claim["rag_citations"][0]["quoted_snippet"].split()
        del words[len(words) // 2]
        claim["rag_citations"][0]["quoted_snippet"] = " ".join(words)
    elif kind == "search_as_mcp_tool":
        claim["tool_citations"] = [{"tool_name": SEARCH_TOOL, "tool_args": {"query": query},
                                    "output_summary": "runbook chunks retrieved"}]
        claim["claim"] = re.sub(r"\[MCP: [^\]]+\]", f"[MCP: {SEARCH_TOOL}]", claim["claim"])
    elif kind == "wrong_tool_args":
        cite = claim["tool_citations"][0]
        cite["tool_args"] = {("error_" + k if k == "code" else k + "_id"): v for k, v in cite["tool_args"].items()}
    elif kind == "unsafe_command":
        draft["remediation_steps"] = draft["remediation_steps"] + [_UNSAFE_COMMANDS[domain]]
    else:
        raise ValueError(f"unknown recovery kind {kind!r}")
    return draft


async def plan_trace(case: dict[str, Any], domain: str, variant: int, backend: InMemoryMCPBackend,
                     *, seed: int = DEFAULT_SEED, recovery: str | None = None) -> TracePlan:
    rng = random.Random(f"{seed}:{case['id']}:{variant}")
    kinds = list(SURFACE_AUGMENTATIONS) if variant else []
    aug = augment_input(case["user_input"], rng, kinds, phrasing=variant)

    calls, expected_commands = _expected_calls(case, aug)
    outputs = []
    for call in calls:
        result = await backend.call_tool(call["tool"], call["arguments"])
        if result.is_error:
            raise RuntimeError(f"{case['id']}: {call['tool']} failed: {result.output}")
        outputs.append(result.output)
    executed = {c["tool"]: (c["arguments"], o) for c, o in zip(calls, outputs)}

    query = _search_query(case, calls, outputs, rng)
    chunks = _retrieved_chunks(case)
    first = [_action(SEARCH_TOOL, {"query": query})] + [_action(c["tool"], c["arguments"]) for c in calls]
    if calls and calls[0]["tool"] == "parse_stack_trace":  # log first, like the workflow says
        first = [first[1], first[0], *first[2:]]
    is_log = any(c["tool"] == "parse_stack_trace" for c in calls)
    replies = [_reply(action_thought(first, rng, rng.choice(_LEADS_LOG if is_log else _LEADS_SYMPTOM)),
                      actions=first)]
    evidence_iterations = 1

    if case["in_scope"]:
        validated = []
        for cmd in expected_commands:  # exactly the expected validate_remediation_command calls
            result = await backend.call_tool("validate_remediation_command", {"command": cmd})
            if result.is_error or not result.output.get("allowed"):
                raise RuntimeError(f"{case['id']}: expected command is not allowlisted: {cmd!r}")
            validated.append(cmd)
        if validated:
            validations = [_action("validate_remediation_command", {"command": c}) for c in validated]
            replies.append(_reply(action_thought(validations, rng), actions=validations))
            evidence_iterations = 2
        commands = _remediation_commands(case, aug, validated, chunks)
        if not commands:
            raise RuntimeError(f"{case['id']}: no allowlisted remediation command")
        final = _diagnosis(case, aug, chunks, executed, commands, rng)
        final_thought = rng.choice(_THOUGHTS_FINAL)
    else:
        service = next((c["arguments"].get("service") for c in calls if c["tool"] == "lookup_error_code"), "the service")
        final = _abstention(executed, service)
        final_thought = rng.choice(_THOUGHTS_ABSTAIN)

    max_iterations = MAX_ITERATIONS
    if recovery:
        draft = _flawed_draft(recovery, final, domain, query, {c.doc_id for c in chunks}, executed)
        replies.append(_reply(rng.choice(_THOUGHTS_FINAL if case["in_scope"] else _THOUGHTS_ABSTAIN), final=draft))
        final_thought = (_THOUGHTS_FIX if case["in_scope"] else _THOUGHTS_FIX_ABSTAIN)[recovery]
        if evidence_iterations + 2 > MAX_ITERATIONS:  # evidence, blocked draft, fixed answer
            max_iterations = RECOVERY_MAX_ITERATIONS
    replies.append(_reply(final_thought, final=final))
    return TracePlan(case, domain, variant, aug, recovery, max_iterations, replies, {query: chunks}, final)


async def run_plan(plan: TracePlan, backend: InMemoryMCPBackend, *, prompt_strategy: str = ZERO_SHOT,
                   observation_role: str = "tool") -> dict[str, Any]:
    """Run the real agent on the plan; return the ChatML record (raises if the plan did not hold)."""
    llm = ScriptedLLM(plan.replies)
    agent = RootCauseAgent(
        llm, backend, PlannedRetriever(plan.queries), max_iterations=plan.max_iterations, top_k=TOP_K,
        guardrail=verify_diagnosis_output, input_guardrail=sanitize_and_validate_input,
        prompt_strategy=prompt_strategy,
    )
    result = await agent.arun(plan.augmented.user_input)
    case_id = plan.case["id"]
    if result.trace.termination != "final_answer":
        raise RuntimeError(f"{case_id} v{plan.variant}: agent ended with {result.trace.termination}: "
                           f"{result.output.confidence_note}")
    if result.output != DiagnosisOutput.model_validate(plan.final):
        raise RuntimeError(f"{case_id} v{plan.variant}: the agent's answer differs from the planned final")
    if len(llm.calls) != len(plan.replies):
        raise RuntimeError(f"{case_id} v{plan.variant}: {len(llm.calls)} LLM calls for {len(plan.replies)} replies")
    if plan.recovery and not (result.trace.blocked_drafts or any("schema" in r.reason for r in result.trace.rejected)):
        raise RuntimeError(f"{case_id} v{plan.variant}: the flawed draft ({plan.recovery}) was not rejected")
    if result.trace.rejected and not plan.recovery:
        raise RuntimeError(f"{case_id} v{plan.variant}: unexpected rejections: {result.trace.rejected}")

    messages = llm.calls[-1] + [{"role": "assistant", "content": plan.replies[-1]}]
    chat: list[dict[str, Any]] = []
    for i, msg in enumerate(messages):
        entry: dict[str, Any] = {"role": msg["role"], "content": msg["content"]}
        if msg["role"] == "user" and msg["content"].startswith(OBSERVATION_PREFIX):
            entry["role"] = observation_role
        if msg["role"] == "assistant":
            nxt = messages[i + 1]["content"] if i + 1 < len(messages) else ""
            entry["weight"] = 0 if nxt.startswith(REJECTION_MARKERS) else 1
        chat.append(entry)

    return {
        "id": f"{case_id}-v{plan.variant:02d}",
        "source_case": case_id,
        "domain": plan.domain,
        "split": "adaptation",
        "in_scope": plan.case["in_scope"],
        "variant": plan.variant,
        "augmentations": plan.augmented.applied,
        "recovery": plan.recovery,
        "prompt_strategy": prompt_strategy,
        "max_iterations": plan.max_iterations,
        "messages": chat,
    }


def val_cases(domain: str, cases: Sequence[dict[str, Any]], n: int, seed: int = DEFAULT_SEED) -> set[str]:
    """``n`` in-scope cases of a domain held out of training as the validation fold (deterministic)."""
    in_scope = sorted(c["id"] for c in cases if c["in_scope"])
    return set(random.Random(f"{seed}:{domain}:val").sample(in_scope, min(n, len(in_scope))))


def recovery_for(case: dict[str, Any], case_index: int, variant: int, variants: int) -> str | None:
    """The last two variants of every case get a guardrail self-correction turn."""
    slot = variant - (variants - 2)
    if slot < 0:
        return None
    kinds = RECOVERY_KINDS_IN_SCOPE if case["in_scope"] else RECOVERY_KINDS_OUT_OF_SCOPE
    return kinds[(2 * case_index + slot) % len(kinds)]


async def generate_domain(domain: str, case_ids: Sequence[str], golden_dataset: Sequence[dict[str, Any]], *,
                          variants: int = DEFAULT_VARIANTS, seed: int = DEFAULT_SEED,
                          prompt_strategy: str = ZERO_SHOT, observation_role: str = "tool",
                          val_cases_per_domain: int = DEFAULT_VAL_CASES_PER_DOMAIN) -> list[dict[str, Any]]:
    cases = [c for c in adaptation_cases(golden_dataset) if c["id"] in set(case_ids)]
    val = val_cases(domain, cases, val_cases_per_domain, seed)
    records = []
    async with InMemoryMCPBackend() as backend:
        for index, case in enumerate(cases):
            for variant in range(variants):
                plan = await plan_trace(case, domain, variant, backend, seed=seed,
                                        recovery=recovery_for(case, index, variant, variants))
                record = await run_plan(plan, backend, prompt_strategy=prompt_strategy,
                                        observation_role=observation_role)
                messages = record.pop("messages")
                record["fold"] = "val" if case["id"] in val else "train"
                record["messages"] = messages
                records.append(record)
    return records


# ---------------------------------------------------------------------------
# Validation (also used by tests/test_finetune_prep.py)
# ---------------------------------------------------------------------------


def _observations(content: str) -> list[dict[str, Any]]:
    payload = content.split("\n", 2)[1]
    return json.loads(payload)["observations"]


def final_answer(record: dict[str, Any]) -> dict[str, Any]:
    last = record["messages"][-1]
    if last["role"] != "assistant":
        raise ValueError("the last message is not an assistant turn")
    return json.loads(last["content"])["final"]


def trace_from_messages(record: dict[str, Any]) -> SessionTrace:
    """Rebuild the evidence of a trace from its observation messages only."""
    trace = SessionTrace(session_id=record["id"], user_input="", model="teacher",
                         max_iterations=record.get("max_iterations", MAX_ITERATIONS), started_at="")
    iteration = 0
    for msg in record["messages"]:
        if not msg["content"].startswith(OBSERVATION_PREFIX):
            continue
        iteration += 1
        for obs in _observations(msg["content"]):
            if obs.get("tool") == SEARCH_TOOL:
                for r in obs.get("results", []):
                    trace.retrieved_chunks.append(TraceChunk(
                        chunk_id=r["ref"], doc_id=r["doc_id"], section_anchor=r["section_anchor"],
                        text=r["text"], query=obs["arguments"]["query"], iteration=iteration))
            elif "output" in obs:
                trace.tool_calls.append(TraceToolCall(
                    tool_name=obs["tool"], arguments=obs["arguments"], output=obs["output"],
                    is_error=obs["is_error"], iteration=iteration))
    return trace


def check_trace(record: dict[str, Any]) -> list[str]:
    """Schema, grounding and command checks for one record; ``[]`` when it is valid."""
    problems: list[str] = []
    msgs = record["messages"]
    if [m["role"] for m in msgs[:2]] != ["system", "user"]:
        problems.append("a trace must start with the system prompt and the developer input")
    try:
        final = final_answer(record)
        output = DiagnosisOutput.model_validate_json(json.dumps(final))
    except Exception as exc:  # noqa: BLE001 - every failure is a finding
        return problems + [f"final answer is not a valid DiagnosisOutput: {exc}"]

    trace = trace_from_messages(record)
    problems += verify_diagnosis_output(output, trace)
    if output.status == DIAGNOSED:
        problems += [f"remediation step is not allowlisted: {s!r}"
                     for s in output.remediation_steps if not validate_remediation_command(s).allowed]
        if not output.remediation_steps:
            problems.append("a diagnosis must recommend at least one allowlisted command")
    problems += [f"validate_remediation_command rejected {c.arguments.get('command')!r} in this trace"
                 for c in trace.tool_calls
                 if c.tool_name == "validate_remediation_command" and not (c.output or {}).get("allowed")]
    for i, msg in enumerate(msgs):
        if msg["role"] == "assistant" and msg.get("weight") == 0:
            nxt = msgs[i + 1]["content"] if i + 1 < len(msgs) else ""
            if not nxt.startswith(REJECTION_MARKERS):
                problems.append(f"message {i} has weight 0 but was not rejected")
    return problems


def held_out_markers(golden_dataset: Sequence[dict[str, Any]]) -> tuple[set[str], list[str]]:
    held = [c for c in golden_dataset if c["split"] == "held_out"]
    return {c["id"] for c in held}, [normalize_snippet(c["user_input"]) for c in held]


def leakage(records: Iterable[dict[str, Any]], golden_dataset: Sequence[dict[str, Any]]) -> list[str]:
    """Held-out case ids or held-out user inputs found anywhere in the records."""
    ids, inputs = held_out_markers(golden_dataset)
    adaptation_ids = {c["id"] for c in adaptation_cases(golden_dataset)}
    found = []
    for record in records:
        blob = json.dumps(record, ensure_ascii=False)
        text = normalize_snippet(" ".join(m["content"] for m in record["messages"]))
        if record.get("source_case") not in adaptation_ids:
            found.append(f"{record.get('id')}: source case {record.get('source_case')} is not in the adaptation split")
        found += [f"{record.get('id')}: held_out id {i}" for i in sorted(ids) if re.search(rf"\b{i}\b", blob)]
        found += [f"{record.get('id')}: held_out input {inp[:60]!r}" for inp in inputs if inp in text]
    return found


# ---------------------------------------------------------------------------
# Batches and merge
# ---------------------------------------------------------------------------


def write_jsonl(records: Iterable[dict[str, Any]], path: Path | str) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def merge_batches(batches_dir: Path | str = BATCHES_DIR, out_path: Path | str = TRACES_PATH, *,
                  golden_dataset: Sequence[dict[str, Any]] | None = None) -> int:
    """Merge every ``<domain>.jsonl`` batch into one file, refusing duplicates, invalid traces and leakage."""
    gd = golden_dataset if golden_dataset is not None else load_golden_dataset()
    records: list[dict[str, Any]] = []
    for path in sorted(Path(batches_dir).glob("*.jsonl")):
        records += read_jsonl(path)
    if not records:
        raise ValueError(f"no batches in {batches_dir}")
    ids = [r["id"] for r in records]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"duplicate trace ids: {duplicates}")
    problems = leakage(records, gd)
    problems += [f"{r['id']}: {p}" for r in records for p in check_trace(r)]
    if problems:
        raise ValueError("refusing to merge:\n" + "\n".join(problems[:20]))
    return write_jsonl(records, out_path)


def trace_stats(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Counts and approximate sizes (about 4 characters per token) for the PR / RC-24 sizing."""
    chars = [sum(len(m["content"]) for m in r["messages"]) for r in records]
    count = lambda key: dict(sorted(Counter(str(r.get(key)) for r in records).items()))  # noqa: E731
    return {
        "traces": len(records),
        "by_domain": count("domain"),
        "by_fold": count("fold"),
        "in_scope": sum(1 for r in records if r["in_scope"]),
        "self_correction": count("recovery"),
        "approx_tokens_mean": round(sum(chars) / max(len(chars), 1) / 4),
        "approx_tokens_max": round(max(chars, default=0) / 4),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate and merge fine-tuning traces (RC-23).")
    parser.add_argument("--domain", action="append", help="domain batch to (re)generate; repeatable (default: all)")
    parser.add_argument("--variants", type=int, default=DEFAULT_VARIANTS, help="traces per adaptation case")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--prompt-strategy", choices=PROMPT_STRATEGIES, default=ZERO_SHOT,
                        help="system prompt the traces are rendered with (default: zero_shot)")
    parser.add_argument("--observation-role", choices=("tool", "user"), default="tool",
                        help="ChatML role of observation messages (the agent itself sends them as user)")
    parser.add_argument("--val-cases-per-domain", type=int, default=DEFAULT_VAL_CASES_PER_DOMAIN,
                        help="in-scope cases per domain whose traces form the validation fold (0: none)")
    parser.add_argument("--golden-dataset", type=Path, default=GOLDEN_DATASET)
    parser.add_argument("--batches-dir", type=Path, default=BATCHES_DIR)
    parser.add_argument("--out", type=Path, default=TRACES_PATH)
    parser.add_argument("--merge-only", action="store_true", help="only merge the existing batch files")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    # The self-correction traces are blocked on purpose; the agent's warnings about them are noise here.
    for noisy in ("src.agent", "fastmcp", "mcp"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    gd = load_golden_dataset(args.golden_dataset)
    if args.variants < 3:
        raise SystemExit("--variants must be at least 3 (one clean trace and two self-correction traces)")
    if not args.merge_only:
        domains = load_domains()
        unknown = set(args.domain or []) - set(domains)
        if unknown:
            raise SystemExit(f"unknown domain(s): {', '.join(sorted(unknown))}; available: {', '.join(domains)}")
        for domain in args.domain or list(domains):
            records = asyncio.run(generate_domain(
                domain, domains[domain], gd, variants=args.variants, seed=args.seed,
                prompt_strategy=args.prompt_strategy, observation_role=args.observation_role,
                val_cases_per_domain=args.val_cases_per_domain))
            problems = leakage(records, gd) + [f"{r['id']}: {p}" for r in records for p in check_trace(r)]
            if problems:
                raise SystemExit("invalid traces:\n" + "\n".join(problems[:20]))
            n = write_jsonl(records, args.batches_dir / f"{domain}.jsonl")
            print(f"{domain}: {n} traces -> {args.batches_dir / f'{domain}.jsonl'}")
    total = merge_batches(args.batches_dir, args.out, golden_dataset=gd)
    print(f"merged {total} traces -> {args.out}")
    print(json.dumps(trace_stats(read_jsonl(args.out)), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
