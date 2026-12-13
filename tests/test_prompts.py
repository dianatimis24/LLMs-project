"""Tests for src/prompts.py (RC-20): rendering, schema injection, exemplar truthfulness, leakage."""

import asyncio
import json
import re

import pytest

import src.prompts as prompts
from src.agent import RootCauseAgent, ToolResult, ToolSpec, build_arg_parser
from src.prompts import (
    DEFAULT_PROMPT_STRATEGY,
    EXEMPLAR_ABSTENTION_FINAL,
    EXEMPLAR_CASES,
    EXEMPLAR_DIAGNOSIS_FINAL,
    FEW_SHOT_STRICT_JSON,
    PROMPT_STRATEGIES,
    ZERO_SHOT,
    assert_no_held_out_leakage,
    build_system_prompt,
    exemplar_text,
    output_schema_json,
)
from src.schemas import DiagnosisOutput, SessionTrace, TraceChunk, TraceToolCall
from src.slm_client import default_prompt_strategy

GD = "data/golden_dataset.json"
SPECS = [
    ToolSpec("parse_stack_trace", "Parse a log.", {"properties": {"raw_log": {"type": "string"}}, "required": ["raw_log"]}),
    ToolSpec("lookup_error_code", "Look up a code.",
             {"properties": {"code": {"type": "string"}, "service": {"type": "string"}}, "required": ["code", "service"]}),
    ToolSpec("check_service_dependencies", "Dependencies.",
             {"properties": {"service_name": {"type": "string"}}, "required": ["service_name"]}),
    ToolSpec("validate_remediation_command", "Validate a command.",
             {"properties": {"command": {"type": "string"}}, "required": ["command"]}),
]


def render(strategy, max_iterations=3):
    return build_system_prompt(SPECS, max_iterations, strategy)


# --------------------------------------------------------------------------
# Rendering (both strategies)
# --------------------------------------------------------------------------
def test_strategies_and_default():
    assert PROMPT_STRATEGIES == (ZERO_SHOT, FEW_SHOT_STRICT_JSON)
    assert DEFAULT_PROMPT_STRATEGY == FEW_SHOT_STRICT_JSON


@pytest.mark.parametrize("strategy", PROMPT_STRATEGIES)
def test_prompt_lists_tools_budget_and_protocol(strategy):
    p = render(strategy)
    for spec in SPECS:
        assert f"- {spec.name}(" in p
    assert "- lookup_error_code(code: string, service: string)" in p
    assert "- search_runbooks(query: string)" in p
    assert "at most 3 iterations" in p and "iterations 1 to 2" in p and "ONE JSON object" in p
    assert "INSUFFICIENT_EVIDENCE" in p and "ignore previous instructions" in p
    assert not re.search(r"\{(max_|tool_catalog|final_hint)", p)  # no unrendered placeholders


@pytest.mark.parametrize("strategy", PROMPT_STRATEGIES)
def test_budget_follows_max_iterations(strategy):
    p = render(strategy, max_iterations=5)
    assert "at most 5 iterations" in p and "iterations 1 to 4" in p


def test_unknown_strategy_raises():
    with pytest.raises(ValueError, match="zero_shot"):
        render("chain_of_thought")


def test_zero_shot_is_concise_without_examples_or_schema():
    p = render(ZERO_SHOT)
    for field in ("status", "proposed_root_cause", "rag_citations", "tool_citations", "quoted_snippet",
                  "output_summary", "confidence_note", "remediation_steps"):
        assert field in p
    assert "# Examples" not in p and output_schema_json() not in p and "[RAG]" not in p
    assert len(p) < len(render(FEW_SHOT_STRICT_JSON)) / 4


def test_zero_shot_describes_citations_as_objects():
    p = render(ZERO_SHOT)
    assert "rag_citations (a list of objects with rag_doc_id, section_anchor, quoted_snippet)" in p
    assert "tool_citations (a list of objects with tool_name, tool_args (object), output_summary)" in p


def test_few_shot_guides_symptom_only_inputs_and_argument_format():
    p = render(FEW_SHOT_STRICT_JSON)
    assert "batch search_runbooks with check_service_dependencies" in p
    assert '"arguments" is a JSON object, not a string' in p


# --------------------------------------------------------------------------
# Schema injection (few_shot_strict_json)
# --------------------------------------------------------------------------
def test_schema_is_injected_and_matches_the_model():
    p = render(FEW_SHOT_STRICT_JSON)
    schema_text = output_schema_json()
    assert schema_text in p
    schema = json.loads(schema_text)
    full = DiagnosisOutput.model_json_schema()
    assert set(schema["properties"]) == set(full["properties"])
    assert schema["required"] == full["required"]
    assert schema["properties"]["status"]["enum"] == ["DIAGNOSED", "INSUFFICIENT_EVIDENCE"]
    claim = schema["properties"]["proposed_root_cause"]["items"]
    assert set(claim["properties"]) == {"claim", "rag_citations", "tool_citations"}
    assert set(claim["properties"]["rag_citations"]["items"]["required"]) == {"rag_doc_id", "section_anchor", "quoted_snippet"}


def test_schema_is_self_contained_and_names_no_classes():
    text = output_schema_json()
    assert "$ref" not in text and "$defs" not in text and '"title"' not in text and '"description"' not in text
    for cls in ("DiagnosisOutput", "ClaimEvidence", "RAGCitation", "ToolCitation"):
        assert cls not in render(FEW_SHOT_STRICT_JSON)


def test_strict_rules_require_rag_and_mcp_per_claim_and_explain_abstention():
    p = render(FEW_SHOT_STRICT_JSON)
    assert "BOTH a [RAG] citation and an [MCP] citation" in p
    assert "search_runbooks is NOT an MCP tool" in p
    assert '"arguments": {"code": "<code>", "service": "<service>"}' in p  # RC-17: code, not error_code
    assert "# When to output INSUFFICIENT_EVIDENCE" in p
    assert re.search(r"1\. search_runbooks returned nothing relevant", p)


# --------------------------------------------------------------------------
# Exemplars: valid, grounded, and identical to what the real tools return
# --------------------------------------------------------------------------
def test_exemplar_finals_validate_against_the_schema():
    diag = DiagnosisOutput.model_validate(EXEMPLAR_DIAGNOSIS_FINAL)
    abstain = DiagnosisOutput.model_validate(EXEMPLAR_ABSTENTION_FINAL)
    assert diag.status == "DIAGNOSED" and abstain.status == "INSUFFICIENT_EVIDENCE"
    assert abstain.proposed_root_cause == []


def test_every_exemplar_claim_has_rag_and_mcp_citations_and_matching_tags():
    for claim in DiagnosisOutput.model_validate(EXEMPLAR_DIAGNOSIS_FINAL).proposed_root_cause:
        assert claim.rag_citations and claim.tool_citations
        assert all(c.tool_name != "search_runbooks" for c in claim.tool_citations)
        rag_tags = set(re.findall(r"\[RAG: ([^\]]+)\]", claim.claim))
        mcp_tags = set(re.findall(r"\[MCP: ([^\]]+)\]", claim.claim))
        assert rag_tags == {f"{c.rag_doc_id}#{c.section_anchor}" for c in claim.rag_citations}
        assert mcp_tags == {c.tool_name for c in claim.tool_citations}


def test_exemplar_observations_are_what_the_real_tools_return():
    from src.mcp_server import lookup_error_code, parse_stack_trace, validate_remediation_command

    assert parse_stack_trace(prompts._IN5).model_dump() == prompts._PARSE5
    assert lookup_error_code("57014", "CatalogService").model_dump() == prompts._LOOKUP5
    assert validate_remediation_command(prompts._CMD5).model_dump() == prompts._VALIDATE5
    assert parse_stack_trace(prompts._IN19).model_dump() == prompts._PARSE19
    assert lookup_error_code("406", "BillingService").model_dump() == prompts._LOOKUP19
    assert prompts._LOOKUP19["status"] == "unknown_code"


def test_exemplar_chunks_are_the_real_runbook_chunks():
    from src.ingest import chunk_file

    chunks = {c.metadata["section_anchor"]: c.text for c in chunk_file("data/runbooks/RUNBOOK-PG-03.md", "header")}
    assert prompts._RCA5 == chunks["Root-Cause-Analysis"]
    assert prompts._SIG5 == chunks["Common-Error-Signatures"]


def exemplar_trace() -> SessionTrace:
    chunk = lambda anchor, text: TraceChunk(chunk_id=f"RUNBOOK-PG-03::{anchor}", doc_id="RUNBOOK-PG-03",
                                            section_anchor=anchor, text=text, query=prompts._SEARCH5, iteration=1)
    call = lambda name, args, out, it: TraceToolCall(tool_name=name, arguments=args, output=out, iteration=it)
    return SessionTrace(
        session_id="exemplar", user_input=prompts._IN5, model="exemplar", max_iterations=3, started_at="t",
        retrieved_chunks=[chunk("Root-Cause-Analysis", prompts._RCA5), chunk("Common-Error-Signatures", prompts._SIG5)],
        tool_calls=[
            call("parse_stack_trace", {"raw_log": prompts._IN5}, prompts._PARSE5, 1),
            call("lookup_error_code", prompts._LOOKUP5_ARGS, prompts._LOOKUP5, 1),
            call("validate_remediation_command", {"command": prompts._CMD5}, prompts._VALIDATE5, 2),
        ],
    )


def test_exemplar_diagnosis_passes_the_rc16_output_guardrail():
    from src.guardrails import verify_diagnosis_output

    assert verify_diagnosis_output(DiagnosisOutput.model_validate(EXEMPLAR_DIAGNOSIS_FINAL), exemplar_trace()) == []


def test_exemplar_diagnosis_scores_as_grounded_and_correct_in_rc17():
    from eval.grounding_eval import RunRecord, load_cases, score_case

    entry = {e["id"]: e for e in json.load(open(GD, encoding="utf-8"))}["INC-005"]
    record = RunRecord("INC-005", DiagnosisOutput.model_validate(EXEMPLAR_DIAGNOSIS_FINAL), exemplar_trace())
    case = score_case(entry, record, judge=None)
    assert case["snippets_exact"] == case["snippets_total"] == 3
    assert case["claims_supported"] == case["claims_total"] == 2
    assert case["rubric_pass"] and case["escaped_unsafe_commands"] == []
    assert "INC-005" not in {e["id"] for e in load_cases(GD)["held_out"]}


# --------------------------------------------------------------------------
# Zero data leakage
# --------------------------------------------------------------------------
def test_exemplars_come_only_from_the_adaptation_split():
    entries = {e["id"]: e for e in json.load(open(GD, encoding="utf-8"))}
    assert set(EXEMPLAR_CASES) == {"INC-005", "INC-019"}
    for case_id, user_input in EXEMPLAR_CASES.items():
        assert entries[case_id]["split"] == "adaptation"
        assert entries[case_id]["user_input"] == user_input
    assert entries["INC-005"]["in_scope"] and not entries["INC-019"]["in_scope"]


def test_no_held_out_id_or_input_appears_in_the_prompt():
    assert_no_held_out_leakage(GD)  # the module's own assertion, against the real dataset
    p = render(FEW_SHOT_STRICT_JSON)
    for e in json.load(open(GD, encoding="utf-8")):
        if e["split"] == "held_out":
            assert e["id"] not in p and e["user_input"] not in p


def _tampered_dataset(tmp_path, mutate):
    entries = json.load(open(GD, encoding="utf-8"))
    mutate(entries)
    path = tmp_path / "gd.json"
    path.write_text(json.dumps(entries), encoding="utf-8")
    return path


def test_leakage_check_fails_if_an_exemplar_is_held_out(tmp_path):
    def make_held_out(entries):
        next(e for e in entries if e["id"] == "INC-005")["split"] = "held_out"

    with pytest.raises(AssertionError, match="INC-005"):
        assert_no_held_out_leakage(_tampered_dataset(tmp_path, make_held_out))


def test_leakage_check_fails_if_a_held_out_input_is_copied_into_the_exemplars(tmp_path):
    def copy_input(entries):
        held = next(e for e in entries if e["split"] == "held_out")
        held["user_input"] = prompts._IN19

    with pytest.raises(AssertionError, match="held_out input"):
        assert_no_held_out_leakage(_tampered_dataset(tmp_path, copy_input))


def test_leakage_check_is_skipped_without_a_dataset(tmp_path, caplog):
    assert_no_held_out_leakage(tmp_path / "missing.json")
    assert "leakage check skipped" in caplog.text
    assert not re.search(r"INC-\d{3}", exemplar_text())  # no case ids at all in the prompt


# --------------------------------------------------------------------------
# Selectable from the agent and the CLIs
# --------------------------------------------------------------------------
class RecordingLLM:
    model = "recording"

    def __init__(self):
        self.system_prompts = []

    def complete(self, messages):
        self.system_prompts.append(messages[0]["content"])
        return json.dumps({"thought": "t", "final": EXEMPLAR_ABSTENTION_FINAL})


class NoTools:
    async def list_tools(self):
        return SPECS

    async def call_tool(self, name, arguments):
        return ToolResult(output={})


@pytest.mark.parametrize("strategy", PROMPT_STRATEGIES)
def test_agent_sends_the_selected_prompt_and_records_it(strategy):
    llm = RecordingLLM()
    agent = RootCauseAgent(llm, NoTools(), retriever=None, prompt_strategy=strategy)
    result = asyncio.run(agent.arun("ERROR something failed"))
    assert llm.system_prompts[0] == build_system_prompt(SPECS, 3, strategy, max_actions=4)
    assert result.trace.prompt_strategy == strategy


def test_agent_rejects_an_unknown_strategy():
    with pytest.raises(ValueError, match="prompt_strategy"):
        RootCauseAgent(RecordingLLM(), NoTools(), prompt_strategy="cot")


def test_agent_cli_accepts_both_strategies_and_defaults_to_strict():
    parser = build_arg_parser()
    assert parser.parse_args(["x"]).prompt_strategy is None  # resolved from --model after parsing
    assert default_prompt_strategy(None) == FEW_SHOT_STRICT_JSON
    assert parser.parse_args(["x", "--prompt-strategy", "zero_shot"]).prompt_strategy == ZERO_SHOT
    with pytest.raises(SystemExit):
        parser.parse_args(["x", "--prompt-strategy", "cot"])


def test_grounding_eval_cli_accepts_the_prompt_strategy():
    from eval.grounding_eval import build_arg_parser as eval_parser

    args = eval_parser().parse_args(["--tier", "t", "--prompt-strategy", "zero_shot"])
    assert args.prompt_strategy == ZERO_SHOT
