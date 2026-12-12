"""Unit tests for src/slm_client.py and base_slm integration in src/agent.py (RC-19)."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

from src.agent import OpenAIChatClient, RootCauseAgent, ToolResult, ToolSpec, build_arg_parser
from src.guardrails import verify_diagnosis_output
from src.slm_client import (
    DEFAULT_SLM_BASE_URL,
    DEFAULT_SLM_MODEL,
    SLMClient,
    build_llm_client,
    default_prompt_strategy,
    extract_react_json,
    format_openai_tools,
)


# ---------------------------------------------------------------------------
# Helpers / Fakes
# ---------------------------------------------------------------------------


def make_response(
    content: str | None = "",
    *,
    tool_calls: list[Any] | None = None,
    prompt_tokens: int = 120,
    completion_tokens: int = 45,
) -> Any:
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)


def make_native_tool_call(name: str, arguments: str | dict[str, Any]) -> Any:
    raw_args = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return SimpleNamespace(function=SimpleNamespace(name=name, arguments=raw_args))


class ScriptedOpenAIClient:
    """Records every chat.completions.create() call and replays responses or exceptions."""

    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        assert self.responses, "ScriptedOpenAIClient ran out of responses"
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


# ---------------------------------------------------------------------------
# Configuration & factory tests
# ---------------------------------------------------------------------------


def test_slm_client_defaults_to_local_ollama_qwen25_q4(monkeypatch):
    monkeypatch.delenv("ROOTCAUSE_SLM_MODEL", raising=False)
    monkeypatch.delenv("ROOTCAUSE_SLM_BASE_URL", raising=False)
    slm = SLMClient(client=ScriptedOpenAIClient([]), load_env=False)
    assert slm.model == DEFAULT_SLM_MODEL == "qwen2.5:7b-instruct-q4_K_M"
    assert slm.base_url == DEFAULT_SLM_BASE_URL == "http://localhost:11434/v1"


def test_slm_client_honors_colab_env_overrides(monkeypatch):
    monkeypatch.setenv("ROOTCAUSE_SLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
    monkeypatch.setenv("ROOTCAUSE_SLM_BASE_URL", "https://demo-colab.trycloudflare.com/v1")
    slm = SLMClient(client=ScriptedOpenAIClient([]), load_env=False)
    assert slm.model == "Qwen/Qwen2.5-7B-Instruct"
    assert slm.base_url == "https://demo-colab.trycloudflare.com/v1"


def test_slm_client_rejects_negative_retries():
    with pytest.raises(ValueError):
        SLMClient(client=ScriptedOpenAIClient([]), max_json_retries=-1, load_env=False)


def test_build_llm_client_switches_between_commercial_and_base_slm(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("ROOTCAUSE_LLM_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.delenv("ROOTCAUSE_SLM_MODEL", raising=False)
    monkeypatch.delenv("ROOTCAUSE_SLM_BASE_URL", raising=False)

    commercial = build_llm_client("commercial", load_env=False)
    assert isinstance(commercial, OpenAIChatClient)
    assert commercial.model == "gemini-3.5-flash-lite"

    base_slm = build_llm_client("base_slm", load_env=False)
    assert isinstance(base_slm, SLMClient)
    assert base_slm.model == DEFAULT_SLM_MODEL
    assert base_slm.base_url == DEFAULT_SLM_BASE_URL

    explicit = build_llm_client("gpt-4o-mini", load_env=False)
    assert isinstance(explicit, OpenAIChatClient)
    assert explicit.model == "gpt-4o-mini"


def test_agent_cli_accepts_base_slm_and_base_url():
    parser = build_arg_parser()
    args = parser.parse_args(
        ["--model", "base_slm", "--base-url", "http://localhost:11434/v1", "SQLSTATE 53300"]
    )
    assert args.model == "base_slm"
    assert args.base_url == "http://localhost:11434/v1"


# ---------------------------------------------------------------------------
# Tool formatting & extraction tests
# ---------------------------------------------------------------------------


def test_format_openai_tools_converts_tool_specs():
    specs = [
        ToolSpec(
            "lookup_error_code",
            "Look up error metadata.",
            {"properties": {"code": {"type": "string"}, "service": {"type": "string"}}, "required": ["code", "service"]},
        )
    ]
    formatted = format_openai_tools(specs)
    assert formatted == [
        {
            "type": "function",
            "function": {
                "name": "lookup_error_code",
                "description": "Look up error metadata.",
                "parameters": {
                    "type": "object",
                    "properties": {"code": {"type": "string"}, "service": {"type": "string"}},
                    "required": ["code", "service"],
                },
            },
        }
    ]


def test_extract_native_openai_tool_calls():
    tool_calls = [
        make_native_tool_call("parse_stack_trace", {"raw_log": "SQLSTATE 53300"}),
        make_native_tool_call("search_runbooks", {"query": "OrderService 53300"}),
    ]
    raw_json, mode = extract_react_json("Checking the log first.", tool_calls=tool_calls)
    assert mode == "native_tool_calls"
    parsed = json.loads(raw_json)
    assert parsed["thought"] == "Checking the log first."
    assert parsed["actions"] == [
        {"tool": "parse_stack_trace", "arguments": {"raw_log": "SQLSTATE 53300"}},
        {"tool": "search_runbooks", "arguments": {"query": "OrderService 53300"}},
    ]


def test_extract_qwen_xml_tool_calls():
    xml_reply = (
        "Let me search the runbooks and check the error code.\n"
        '<tool_call>\n{"name": "lookup_error_code", "arguments": {"code": "53300", "service": "OrderService"}}\n</tool_call>\n'
        '<tool_call>{"name": "search_runbooks", "arguments": {"query": "SQLSTATE 53300"}}</tool_call>'
    )
    raw_json, mode = extract_react_json(xml_reply)
    assert mode == "xml_tool_calls"
    parsed = json.loads(raw_json)
    assert "Let me search" in parsed["thought"]
    assert len(parsed["actions"]) == 2
    assert parsed["actions"][0]["tool"] == "lookup_error_code"


def test_extract_fallback_json_from_prose_braces_in_strings_and_trailing_comma():
    messy_reply = (
        "Sure! Here is the structured JSON response (ignoring {non-json} note):\n"
        "```json\n"
        '{\n'
        '  "thought": "Found {code: 53300} in log",\n'
        '  "actions": [{"tool": "lookup_error_code", "arguments": {"code": "53300", "service": "OrderService",},}],\n'
        "}\n"
        "```\n"
        "Let me know if you need more details."
    )
    raw_json, mode = extract_react_json(messy_reply)
    assert mode == "fallback_json"
    parsed = json.loads(raw_json)
    assert parsed["thought"] == "Found {code: 53300} in log"
    assert parsed["actions"][0]["arguments"] == {"code": "53300", "service": "OrderService"}


def test_extract_normalizes_bare_diagnosis_output_and_single_action():
    bare_final = json.dumps(
        {
            "status": "INSUFFICIENT_EVIDENCE",
            "proposed_root_cause": [],
            "confidence_note": "No matching runbook found.",
            "remediation_steps": ["Escalate to service owner."],
        }
    )
    raw_json, mode = extract_react_json(bare_final)
    assert mode == "direct_json"
    assert json.loads(raw_json)["final"]["status"] == "INSUFFICIENT_EVIDENCE"

    single_action = json.dumps({"tool": "search_runbooks", "arguments": {"query": "53300"}})
    raw_act, mode_act = extract_react_json(single_action)
    assert mode_act == "direct_json"
    assert json.loads(raw_act)["actions"] == [{"tool": "search_runbooks", "arguments": {"query": "53300"}}]


# ---------------------------------------------------------------------------
# Retry handling, endpoint fallback & telemetry tests
# ---------------------------------------------------------------------------


def test_malformed_json_triggers_retry_and_recovers(caplog):
    valid_reply = json.dumps({"thought": "recovered", "actions": [{"tool": "search_runbooks", "arguments": {"query": "53300"}}]})
    fake = ScriptedOpenAIClient(
        [
            make_response("Sorry, I think the database ran out of connections!", prompt_tokens=100, completion_tokens=20),
            make_response(valid_reply, prompt_tokens=150, completion_tokens=30),
        ]
    )
    slm = SLMClient(client=fake, max_json_retries=2, load_env=False)
    with caplog.at_level("INFO", logger="src.slm_client"):
        out = slm.complete([{"role": "user", "content": "diagnose"}])

    assert json.loads(out)["thought"] == "recovered"
    assert len(fake.calls) == 2
    assert "not valid JSON" in fake.calls[1]["messages"][-1]["content"]

    assert len(slm.metrics) == 1
    m = slm.metrics[0]
    assert m.json_parse_failures == 1
    assert m.retries_used == 1
    assert m.prompt_tokens == 250
    assert m.completion_tokens == 50
    assert m.total_tokens == 300
    assert m.extraction_mode == "direct_json"
    assert m.latency_ms >= 0.0
    assert "parse_failures=1" in caplog.text


def test_exhausted_json_retries_records_raw_unparsed():
    fake = ScriptedOpenAIClient(
        [
            make_response("not json 1", prompt_tokens=50, completion_tokens=10),
            make_response("still not json 2", prompt_tokens=60, completion_tokens=10),
        ]
    )
    slm = SLMClient(client=fake, max_json_retries=1, load_env=False)
    out = slm.complete([{"role": "user", "content": "diagnose"}])

    assert out == "still not json 2"
    summary = slm.summary()
    assert summary["steps"] == 1
    assert summary["total_json_parse_failures"] == 2
    assert summary["total_retries"] == 1
    assert summary["json_validity_rate"] == 0.0
    assert slm.metrics[0].extraction_mode == "raw_unparsed"


def test_falls_back_when_endpoint_rejects_response_format():
    valid = json.dumps({"thought": "ok", "actions": [{"tool": "search_runbooks", "arguments": {"query": "OOM"}}]})
    fake = ScriptedOpenAIClient(
        [
            RuntimeError("400 Bad Request: response_format is not supported"),
            make_response(valid),
        ]
    )
    slm = SLMClient(client=fake, json_mode=True, load_env=False)
    out = slm.complete([{"role": "user", "content": "OOM"}])

    assert json.loads(out)["thought"] == "ok"
    assert "response_format" in fake.calls[0]
    assert "response_format" not in fake.calls[1]


def test_telemetry_summary_and_reset():
    valid = json.dumps({"thought": "ok", "actions": [{"tool": "search_runbooks", "arguments": {"query": "q"}}]})
    fake = ScriptedOpenAIClient(
        [
            make_response(valid, prompt_tokens=200, completion_tokens=50),
            make_response(valid, prompt_tokens=300, completion_tokens=70),
        ]
    )
    slm = SLMClient(client=fake, load_env=False)
    slm.complete([{"role": "user", "content": "1"}])
    slm.complete([{"role": "user", "content": "2"}])

    summary = slm.summary()
    assert summary["steps"] == 2
    assert summary["total_prompt_tokens"] == 500
    assert summary["total_completion_tokens"] == 120
    assert summary["total_tokens"] == 620
    assert summary["json_validity_rate"] == 1.0
    assert len(summary["step_metrics"]) == 2

    slm.reset_metrics()
    assert slm.summary()["steps"] == 0


# ---------------------------------------------------------------------------
# End-to-end integration with RootCauseAgent + Guardrails
# ---------------------------------------------------------------------------


@dataclass
class _FakeChunk:
    chunk_id: str
    doc_id: str
    section_anchor: str
    text: str


class _FakeBackend:
    async def list_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec("lookup_error_code", "Lookup error code.", {"properties": {"code": {"type": "string"}, "service": {"type": "string"}}, "required": ["code", "service"]}),
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        return ToolResult(
            output={
                "status": "found",
                "category": "Database Capacity",
                "severity": "SEV-2",
                "owner": "Checkout-DB-Team",
                "configured_limits": {"max_connections_limit": 100},
            }
        )


class _FakeRetriever:
    def search(self, query: str, mode: str = "hybrid", top_k: int = 3) -> list[_FakeChunk]:
        return [
            _FakeChunk(
                "RUNBOOK-PG-01::header::Root-Cause-Analysis::2",
                "RUNBOOK-PG-01",
                "Root-Cause-Analysis",
                "When an order job raises an exception, the async worker exits without closing the session.",
            )
        ]


def test_slm_client_end_to_end_with_react_agent_and_guardrail():
    step1 = make_response(
        "Let me gather RAG and registry evidence.",
        tool_calls=[
            make_native_tool_call("search_runbooks", {"query": "OrderService SQLSTATE 53300"}),
            make_native_tool_call("lookup_error_code", {"code": "53300", "service": "OrderService"}),
        ],
        prompt_tokens=400,
        completion_tokens=60,
    )
    step2_prose_wrapped = make_response(
        "Here is the grounded diagnosis:\n```json\n"
        + json.dumps(
            {
                "thought": "Evidence verified.",
                "final": {
                    "status": "DIAGNOSED",
                    "proposed_root_cause": [
                        {
                            "claim": "OrderService exhausted its 100-connection limit due to unclosed worker sessions.",
                            "rag_citations": [
                                {
                                    "rag_doc_id": "RUNBOOK-PG-01",
                                    "section_anchor": "Root-Cause-Analysis",
                                    "quoted_snippet": "the async worker exits without closing the session",
                                }
                            ],
                            "tool_citations": [
                                {
                                    "tool_name": "lookup_error_code",
                                    "tool_args": {"code": "53300", "service": "OrderService"},
                                    "output_summary": "SEV-2 Database Capacity, max_connections_limit=100",
                                }
                            ],
                        }
                    ],
                    "confidence_note": "Limit verified via lookup_error_code; leak matches RUNBOOK-PG-01.",
                    "remediation_steps": ["kubectl rollout restart deployment/order-worker -n checkout"],
                },
            }
        )
        + "\n```",
        prompt_tokens=650,
        completion_tokens=180,
    )

    slm = SLMClient(client=ScriptedOpenAIClient([step1, step2_prose_wrapped]), load_env=False)
    agent = RootCauseAgent(slm, _FakeBackend(), _FakeRetriever(), guardrail=verify_diagnosis_output)
    result = asyncio.run(agent.arun("OrderService failed with SQLSTATE 53300"))

    assert result.output.status == "DIAGNOSED"
    assert result.trace.termination == "final_answer"
    assert result.trace.blocked_drafts == []
    assert slm.summary()["steps"] == 2
    assert slm.summary()["total_tokens"] == 1290
    assert [m.extraction_mode for m in slm.metrics] == ["native_tool_calls", "fallback_json"]


def test_finetuned_slm_defaults_to_the_prompt_it_was_trained_on():
    assert default_prompt_strategy("finetuned_slm") == "zero_shot"
    for model in (None, "commercial", "base_slm"):
        assert default_prompt_strategy(model) == "few_shot_strict_json"
    assert build_arg_parser().parse_args(["--model", "finetuned_slm", "x"]).prompt_strategy is None
