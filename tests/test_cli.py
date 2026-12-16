"""Integration tests for the user-facing CLI (``python -m src.cli``).

The LLM and the retriever are scripted; the guardrails are real. Most tests also fake the MCP
backend; one starts the real MCP server over stdio. Nothing needs a network, an API key, an
embedding model or ChromaDB.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest

import src.agent
import src.retriever
import src.slm_client
from src import cli
from src.agent import ToolResult, ToolSpec
from src.schemas import INSUFFICIENT_EVIDENCE, DiagnosisOutput

SNIPPET = "FATAL: remaining connection slots are reserved for non-replication superuser connections"
LOG = "2026-11-12T14:22:01Z ERROR [OrderService] SQLSTATE 53300: too many connections"
LOOKUP_ARGS = {"code": "53300", "service": "OrderService"}
COMMAND = "kubectl rollout restart deployment/order-worker -n checkout"

ACTIONS = {
    "thought": "look up the code and the runbook",
    "actions": [
        {"tool": "search_runbooks", "arguments": {"query": "OrderService 53300"}},
        {"tool": "lookup_error_code", "arguments": LOOKUP_ARGS},
    ],
}
DIAGNOSIS = {
    "status": "DIAGNOSED",
    "proposed_root_cause": [
        {
            "claim": "OrdersDB ran out of connection slots. [RAG: RUNBOOK-PG-01#Common-Error-Signatures] "
            "[MCP: lookup_error_code]",
            "rag_citations": [
                {
                    "rag_doc_id": "RUNBOOK-PG-01",
                    "section_anchor": "Common-Error-Signatures",
                    "quoted_snippet": SNIPPET,
                }
            ],
            "tool_citations": [
                {"tool_name": "lookup_error_code", "tool_args": LOOKUP_ARGS, "output_summary": "capacity error"}
            ],
        }
    ],
    "confidence_note": "Signature and registry agree.",
    "remediation_steps": [COMMAND],
}


def reply(final: dict[str, Any]) -> dict[str, Any]:
    return {"thought": "done", "final": final}


class ScriptedLLM:
    model = "scripted-model"

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.system_prompts: list[str] = []

    def complete(self, messages: list[dict[str, str]]) -> str:
        self.system_prompts.append(messages[0]["content"])
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return json.dumps(item)


class FakeRetriever:
    def __init__(self, count: int = 1) -> None:
        self.collection = SimpleNamespace(count=lambda: count)

    def search(self, query: str, mode: str = "hybrid", top_k: int = 3) -> list[Any]:
        return [
            SimpleNamespace(
                chunk_id="c1",
                doc_id="RUNBOOK-PG-01",
                section_anchor="Common-Error-Signatures",
                text=f"## Common Error Signatures\n{SNIPPET}\n",
            )
        ]


class FakeBackend:
    async def __aenter__(self) -> "FakeBackend":
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        return None

    async def list_tools(self) -> list[ToolSpec]:
        return [ToolSpec("lookup_error_code", "look up a code", {"type": "object", "properties": {}})]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        return ToolResult(output={"status": "found", "category": "Database Capacity"})


@pytest.fixture
def pipeline(monkeypatch):
    """Install a scripted LLM, retriever and MCP backend. Returns a function that sets them up."""

    def install(*replies: Any, count: int = 1, fake_backend: bool = True) -> ScriptedLLM:
        llm = ScriptedLLM(*replies)
        monkeypatch.setattr(src.slm_client, "build_llm_client", lambda model, **kwargs: llm)
        monkeypatch.setattr(src.retriever, "get_retriever", lambda *args, **kwargs: FakeRetriever(count))
        if fake_backend:
            monkeypatch.setattr(src.agent, "MCPStdioBackend", FakeBackend)
        return llm

    return install


def run(*argv: str) -> int:
    return cli.main([*argv, "--no-trace"])


# -- arguments and input ----------------------------------------------------------------------------------


def test_argument_defaults_and_choices():
    args = cli.build_arg_parser().parse_args(["--query", "x"])
    assert (args.model, args.prompt_strategy, args.json, args.log_file) == ("commercial", None, False, None)
    for tier in cli.MODEL_TIERS:
        assert cli.build_arg_parser().parse_args(["--model", tier]).model == tier


@pytest.mark.parametrize(
    "argv",
    [["--model", "gpt-9"], ["--prompt-strategy", "cot"], ["--query", "x", "--log-file", "y.log"]],
)
def test_invalid_arguments_exit_with_usage_error(argv):
    with pytest.raises(SystemExit) as info:
        cli.build_arg_parser().parse_args(argv)
    assert info.value.code == 2


@pytest.mark.parametrize("source", ["query", "log_file", "stdin"])
def test_input_reaches_the_agent_from_every_source(pipeline, monkeypatch, tmp_path, capsys, source):
    pipeline(ACTIONS, reply(DIAGNOSIS))
    seen = []
    real = cli.diagnose

    async def spy(user_input, **kwargs):
        seen.append(user_input)
        return await real(user_input, **kwargs)

    monkeypatch.setattr(cli, "diagnose", spy)
    if source == "query":
        argv = ["--query", LOG]
    elif source == "log_file":
        path = tmp_path / "error.log"
        path.write_text(LOG, encoding="utf-8")
        argv = ["--log-file", str(path)]
    else:
        monkeypatch.setattr(sys, "stdin", io.StringIO(LOG))
        argv = []
    assert run(*argv) == 0
    assert seen == [LOG]


def test_missing_log_file_and_empty_input_fail_cleanly(pipeline, tmp_path, capsys):
    pipeline()
    assert run("--log-file", str(tmp_path / "nope.log")) == 2
    assert "cannot read" in capsys.readouterr().err
    assert run("--query", "   ") == 2
    assert "input is empty" in capsys.readouterr().err


@pytest.mark.parametrize("model, expects_zero_shot", [("finetuned_slm", True), ("base_slm", False)])
def test_prompt_strategy_follows_the_model(pipeline, capsys, model, expects_zero_shot):
    llm = pipeline(ACTIONS, reply(DIAGNOSIS))
    assert run("--query", LOG, "--model", model) == 0
    strategy = "zero_shot" if expects_zero_shot else "few_shot_strict_json"
    assert f"scripted-model ({strategy})" in capsys.readouterr().out
    assert ("# Citation rules" in llm.system_prompts[0]) is not expects_zero_shot


@pytest.mark.parametrize("flags, expected", [([], 3), (["--max-iterations", "4"], 4)])
def test_max_iterations_reaches_the_agent(pipeline, capsys, flags, expected):
    llm = pipeline(ACTIONS, reply(DIAGNOSIS))
    assert run("--query", LOG, *flags) == 0
    assert f"at most {expected} iterations" in llm.system_prompts[0]


@pytest.mark.parametrize("value", ["0", "-1", "two"])
def test_max_iterations_must_be_a_positive_integer(value, capsys):
    with pytest.raises(SystemExit) as info:
        cli.build_arg_parser().parse_args(["--max-iterations", value])
    assert info.value.code == 2
    assert "at least 1" in capsys.readouterr().err


# -- output -----------------------------------------------------------------------------------------------


def test_json_output_is_the_diagnosis_and_nothing_else(pipeline, capsys):
    pipeline(ACTIONS, reply(DIAGNOSIS))
    assert run("--query", LOG, "--json") == 0
    captured = capsys.readouterr()
    output = DiagnosisOutput.model_validate_json(captured.out)
    assert output.status == "DIAGNOSED" and output.remediation_steps == [COMMAND]
    assert captured.err == ""


def test_report_shows_status_citations_confidence_and_commands(pipeline, capsys):
    pipeline(ACTIONS, reply(DIAGNOSIS))
    assert run("--query", LOG) == 0
    out = capsys.readouterr().out
    assert "Status: DIAGNOSED" in out
    assert "1. OrdersDB ran out of connection slots." in out
    assert "[RAG] RUNBOOK-PG-01#Common-Error-Signatures" in out
    assert '[MCP] lookup_error_code(code="53300", service="OrderService")' in out
    assert "Signature and registry agree." in out
    assert f"  $ {COMMAND}" in out
    assert "[RAG: " not in out  # inline tags are replaced by the structured citations


def test_report_shows_insufficient_evidence(pipeline, capsys):
    abstention = {
        "status": INSUFFICIENT_EVIDENCE,
        "proposed_root_cause": [],
        "confidence_note": "Nothing covers this error.",
        "remediation_steps": ["Check the service's own logs."],
    }
    pipeline(reply(abstention))
    assert run("--query", "RabbitMQ 406 PRECONDITION_FAILED in BillingService") == 0
    out = capsys.readouterr().out
    assert f"Status: {INSUFFICIENT_EVIDENCE}" in out
    assert "No root cause is claimed" in out
    assert "Suggested manual checks" in out and "- Check the service's own logs." in out
    assert "Root cause\n" not in out and "  $ " not in out


def test_ungrounded_diagnosis_is_blocked_and_shown_as_abstention(pipeline, capsys):
    invented = json.loads(json.dumps(DIAGNOSIS))
    invented["proposed_root_cause"][0]["rag_citations"][0]["quoted_snippet"] = "a sentence nobody wrote"
    pipeline(ACTIONS, reply(invented), reply(invented))
    assert run("--query", LOG) == 0
    out = capsys.readouterr().out
    assert f"Status: {INSUFFICIENT_EVIDENCE}" in out and "OrdersDB ran out" not in out


def test_rendering_never_shows_a_rejected_command_as_safe_or_passes_escapes_through():
    data = json.loads(json.dumps(DIAGNOSIS))
    data["remediation_steps"] = [COMMAND, "kubectl delete namespace checkout", "Ask the \x1b[31mDB team."]
    out = cli.render_report(DiagnosisOutput.model_validate(data), model="m", strategy="zero_shot")
    assert f"  $ {COMMAND}" in out
    assert "do NOT run\n  x kubectl delete namespace checkout" in out
    assert "$ kubectl delete" not in out
    assert "\x1b" not in out


# -- setup errors -----------------------------------------------------------------------------------------


def test_knowledge_base_not_ingested(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "PROJECT_ROOT", tmp_path)  # no chroma_db there
    monkeypatch.setattr(src.retriever, "_retrievers", {})
    assert run("--query", LOG) == 2
    err = capsys.readouterr().err
    assert "knowledge base is not ready" in err and err.count(cli.INGEST_COMMAND) == 1
    assert not (tmp_path / "chroma_db").exists()


def test_empty_knowledge_base(pipeline, capsys):
    pipeline(count=0)
    assert run("--query", LOG) == 2
    assert "knowledge base is empty" in capsys.readouterr().err


def test_missing_api_key(monkeypatch, capsys):
    monkeypatch.setattr(src.retriever, "get_retriever", lambda *a, **k: FakeRetriever())
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    for name in ("OPENAI_API_KEY", "ROOTCAUSE_LLM_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    assert run("--query", LOG) == 2
    err = capsys.readouterr().err
    assert "OPENAI_API_KEY is not set" in err and "--model base_slm" in err


_REQUEST = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")


def _status_error(kind: type[openai.APIStatusError], status: int) -> openai.APIStatusError:
    return kind("boom", response=httpx.Response(status, request=_REQUEST), body=None)


@pytest.mark.parametrize(
    "error, model, expected",
    [
        (openai.APIConnectionError(request=_REQUEST), "base_slm", "ollama serve"),
        (openai.APIConnectionError(request=_REQUEST), "finetuned_slm", "data/finetune/README.md"),
        (openai.APITimeoutError(request=_REQUEST), "base_slm", "did not answer in time"),
        (_status_error(openai.NotFoundError, 404), "base_slm", "ollama pull scripted-model"),
        (_status_error(openai.AuthenticationError, 401), "commercial", "API key was rejected"),
        (_status_error(openai.RateLimitError, 429), "commercial", "rate limit"),
        (_status_error(openai.BadRequestError, 400), "commercial", "returned an error"),
    ],
)
def test_model_server_failures_are_explained(pipeline, capsys, error, model, expected):
    pipeline(error)
    assert run("--query", LOG, "--model", model) == 1
    captured = capsys.readouterr()
    assert expected in captured.err and "Traceback" not in captured.err
    assert captured.out == ""


def test_unexpected_errors_print_one_line(pipeline, capsys):
    pipeline(ValueError("kaput"))
    assert run("--query", LOG) == 1
    assert "error: ValueError: kaput" in capsys.readouterr().err


# -- end to end -------------------------------------------------------------------------------------------


def test_full_pipeline_with_the_real_mcp_server(pipeline, capfd, tmp_path):  # capfd: the server needs a real stderr
    pipeline(ACTIONS, reply(DIAGNOSIS), fake_backend=False)
    assert cli.main(["--query", LOG, "--json", "--trace-dir", str(tmp_path)]) == 0
    assert json.loads(capfd.readouterr().out)["status"] == "DIAGNOSED"
    (trace_file,) = tmp_path.glob("*.json")
    trace = json.loads(trace_file.read_text(encoding="utf-8"))
    assert [c["tool_name"] for c in trace["tool_calls"]] == ["lookup_error_code"]
    assert trace["tool_calls"][0]["output"]["status"] == "found"


def test_module_is_invokable():
    done = subprocess.run(
        [sys.executable, "-m", "src.cli", "--help"], capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0 and "--log-file" in done.stdout
