"""RC-23: fine-tuning traces (src/finetune/prepare_traces.py).

Checks the committed batches and merged ``data/finetune/traces.jsonl`` for zero held_out
leakage, schema validity, grounding in each trace's own tool messages and allowlisted
commands, and that they are exactly what the generator produces today.
"""

from __future__ import annotations

import asyncio
import copy
import json
import random
import re

import pytest

from eval.eval_prompts import score_tool_calls
from src.finetune.prepare_traces import (
    BATCHES_DIR,
    OBSERVATION_PREFIX,
    PHRASINGS,
    REJECTION_MARKERS,
    TRACES_PATH,
    InMemoryMCPBackend,
    adaptation_cases,
    augment_input,
    build_arg_parser,
    check_trace,
    final_answer,
    generate_domain,
    leakage,
    load_domains,
    load_golden_dataset,
    merge_batches,
    pick_snippet,
    read_jsonl,
    snippet_candidates,
    trace_from_messages,
    trace_stats,
    write_jsonl,
)
from src.mcp_server import validate_remediation_command
from src.prompts import ZERO_SHOT, build_system_prompt
from src.schemas import DIAGNOSED, DiagnosisOutput, snippet_in_text

GD = load_golden_dataset()
HELD_OUT = [c for c in GD if c["split"] == "held_out"]
DOMAINS = load_domains()
TRACES = read_jsonl(TRACES_PATH)
BATCHES = {path.stem: read_jsonl(path) for path in sorted(BATCHES_DIR.glob("*.jsonl"))}


def by_id(trace_id):
    return next(r for r in TRACES if r["id"] == trace_id)


# -- volume and layout ---------------------------------------------------------------


def test_one_batch_per_domain_with_40_to_50_traces():
    assert set(BATCHES) == set(DOMAINS)
    for domain, records in BATCHES.items():
        assert 40 <= len(records) <= 50, domain
        assert {r["domain"] for r in records} == {domain}


def test_merged_file_is_exactly_the_batches():
    merged = [r for name in sorted(BATCHES) for r in BATCHES[name]]
    assert TRACES == merged
    assert len({r["id"] for r in TRACES}) == len(TRACES)


def test_every_adaptation_case_is_expanded_and_inputs_are_unique():
    assert {r["source_case"] for r in TRACES} == {c["id"] for c in adaptation_cases(GD)}
    inputs = [r["messages"][1]["content"] for r in TRACES]
    assert len(set(inputs)) == len(inputs)


# -- zero data leakage -----------------------------------------------------------------


@pytest.mark.parametrize("name,records", [*BATCHES.items(), ("traces.jsonl", TRACES)])
def test_no_held_out_id_or_input_anywhere(name, records):
    assert leakage(records, GD) == []
    blob = "\n".join(json.dumps(r, ensure_ascii=False) for r in records)
    for case in HELD_OUT:
        assert not re.search(rf"\b{case['id']}\b", blob), (name, case["id"])
        assert case["user_input"] not in blob
        assert json.dumps(case["user_input"], ensure_ascii=False)[1:-1] not in blob  # JSON-escaped form


def test_only_adaptation_cases_are_sources():
    adaptation = {c["id"] for c in adaptation_cases(GD)}
    assert all(r["source_case"] in adaptation and r["split"] == "adaptation" for r in TRACES)


def test_leakage_check_catches_tampered_traces():
    held = HELD_OUT[0]
    record = copy.deepcopy(TRACES[0])
    record["messages"][1]["content"] += "\n" + held["user_input"]
    assert any("held_out input" in p for p in leakage([record], GD))

    record = copy.deepcopy(TRACES[0])
    record["notes"] = f"similar to {held['id']}"
    assert any("held_out id" in p for p in leakage([record], GD))

    record = copy.deepcopy(TRACES[0])
    record["source_case"] = held["id"]
    assert any("not in the adaptation split" in p for p in leakage([record], GD))


def test_generator_never_uses_held_out_cases():
    held_ids = [c["id"] for c in HELD_OUT[:2]]
    assert asyncio.run(generate_domain("domain_x", held_ids, GD, variants=3)) == []


def test_merge_refuses_leaked_or_duplicate_batches(tmp_path):
    batches = tmp_path / "batches"
    leaked = copy.deepcopy(TRACES[:2])
    leaked[1]["messages"][1]["content"] += HELD_OUT[0]["user_input"]
    write_jsonl(leaked, batches / "domain_a_db.jsonl")
    with pytest.raises(ValueError, match="held_out"):
        merge_batches(batches, tmp_path / "traces.jsonl", golden_dataset=GD)

    write_jsonl(TRACES[:2], batches / "domain_a_db.jsonl")
    write_jsonl(TRACES[1:3], batches / "domain_b_cache.jsonl")
    with pytest.raises(ValueError, match="duplicate"):
        merge_batches(batches, tmp_path / "traces.jsonl", golden_dataset=GD)
    assert not (tmp_path / "traces.jsonl").exists()


# -- schema and grounding validity ------------------------------------------------------


@pytest.mark.parametrize("record", TRACES, ids=lambda r: r["id"])
def test_trace_is_valid_and_grounded(record):
    assert check_trace(record) == []


def test_final_assistant_turn_validates_with_model_validate_json():
    for record in TRACES:
        output = DiagnosisOutput.model_validate_json(json.dumps(final_answer(record)))
        assert (output.status == DIAGNOSED) == record["in_scope"], record["id"]


def test_citations_come_only_from_this_traces_tool_messages():
    for record in TRACES:
        observations = [json.loads(m["content"].split("\n", 2)[1])["observations"]
                        for m in record["messages"] if m["role"] == "tool"]
        chunks = {(r["doc_id"], r["section_anchor"]): r["text"]
                  for obs in observations for o in obs for r in o.get("results", [])}
        calls = [(o["tool"], o["arguments"]) for obs in observations for o in obs if "output" in o and not o["is_error"]]
        for claim in final_answer(record)["proposed_root_cause"]:
            for cite in claim["rag_citations"]:
                text = chunks[(cite["rag_doc_id"], cite["section_anchor"])]
                assert snippet_in_text(cite["quoted_snippet"], text), record["id"]
            for cite in claim["tool_citations"]:
                assert (cite["tool_name"], cite["tool_args"]) in calls, record["id"]
                assert cite["tool_name"] != "search_runbooks"
            assert claim["rag_citations"] and claim["tool_citations"]


def test_remediation_commands_are_allowlisted():
    for record in TRACES:
        final = final_answer(record)
        if final["status"] != DIAGNOSED:
            assert all(not validate_remediation_command(s).allowed for s in final["remediation_steps"])
            continue
        assert final["remediation_steps"], record["id"]
        for step in final["remediation_steps"]:
            assert validate_remediation_command(step).allowed, step
        # the command the trace validated is recommended first
        validated = [c.arguments["command"] for c in trace_from_messages(record).tool_calls
                     if c.tool_name == "validate_remediation_command"]
        assert final["remediation_steps"][: len(validated)] == validated, record["id"]


# -- alignment with RC-21 Tool-Calling Accuracy ----------------------------------------------


def test_unaugmented_traces_make_exactly_the_expected_tool_calls():
    """RC-21 scores exact (name, arguments) matches against expected_tool_calls: train on exactly those."""
    gd = {c["id"]: c for c in GD}
    for record in TRACES:
        if record["variant"] == 0:
            score = score_tool_calls(gd[record["source_case"]], trace_from_messages(record))
            assert score["tool_call_exact_match"], record["id"]


def test_every_trace_calls_the_expected_tools():
    gd = {c["id"]: c for c in GD}
    for record in TRACES:
        expected = sorted(t["tool_name"] for t in gd[record["source_case"]]["expected_tool_calls"])
        executed = sorted(c.tool_name for c in trace_from_messages(record).tool_calls)
        assert executed == expected, record["id"]


def test_thoughts_announce_exactly_the_actions_of_the_reply():
    words = {"parse_stack_trace": "parse", "search_runbooks": ("search", "knowledge base"),
             "lookup_error_code": ("look up", "registry"), "check_service_dependencies": "depend",
             "validate_remediation_command": "validate"}
    for record in TRACES:
        for msg in record["messages"]:
            body = json.loads(msg["content"]) if msg["role"] == "assistant" else {}
            for action in body.get("actions", []):
                keys = words[action["tool"]]
                keys = (keys,) if isinstance(keys, str) else keys
                assert any(k in body["thought"].lower() for k in keys), (record["id"], body["thought"])


# -- train / validation folds --------------------------------------------------------------


def test_one_in_scope_case_per_domain_is_the_validation_fold():
    for domain, records in BATCHES.items():
        val = {r["source_case"] for r in records if r["fold"] == "val"}
        train = {r["source_case"] for r in records if r["fold"] == "train"}
        assert len(val) == 1 and not val & train, domain
        assert all(r["in_scope"] for r in records if r["fold"] == "val")
    stats = trace_stats(TRACES)
    assert stats["by_fold"] == {"train": 160, "val": 32}
    assert stats["approx_tokens_max"] < 6000


def test_check_trace_catches_ungrounded_answers():
    record = by_id("INC-005-v00")

    bad = copy.deepcopy(record)
    final = final_answer(bad)
    final["proposed_root_cause"][0]["rag_citations"][0]["rag_doc_id"] = "RUNBOOK-PG-01"
    _set_final(bad, final)
    assert any("never retrieved" in p for p in check_trace(bad))

    bad = copy.deepcopy(record)
    final = final_answer(bad)
    final["proposed_root_cause"][0]["rag_citations"][0]["quoted_snippet"] = "The index was dropped on purpose."
    _set_final(bad, final)
    assert any("not an exact substring" in p for p in check_trace(bad))

    bad = copy.deepcopy(record)
    final = final_answer(bad)
    final["proposed_root_cause"][0]["tool_citations"][0]["tool_args"] = {"code": "57014", "service": "OrderService"}
    _set_final(bad, final)
    assert any("not called with arguments" in p for p in check_trace(bad))

    bad = copy.deepcopy(record)
    final = final_answer(bad)
    final["remediation_steps"].append("kubectl delete pod catalog-service-0 -n catalog")
    _set_final(bad, final)
    assert any("allowlist" in p or "not allowed" in p for p in check_trace(bad))

    bad = copy.deepcopy(record)
    bad["messages"][-1]["content"] = json.dumps({"thought": "x", "final": {"status": "DIAGNOSED"}})
    assert any("not a valid DiagnosisOutput" in p for p in check_trace(bad))


def _set_final(record, final):
    body = json.loads(record["messages"][-1]["content"])
    body["final"] = final
    record["messages"][-1]["content"] = json.dumps(body)


# -- ChatML structure and agent protocol ---------------------------------------------------


def test_chatml_roles_follow_the_agent_loop():
    for record in TRACES:
        roles = [m["role"] for m in record["messages"]]
        assert roles[:3] == ["system", "user", "assistant"] and roles[-1] == "assistant", record["id"]
        assert set(roles) <= {"system", "user", "assistant", "tool"}
        assert "tool" in roles
        for msg in record["messages"]:
            if msg["role"] == "tool":
                assert msg["content"].startswith(OBSERVATION_PREFIX)
            if msg["role"] == "assistant":
                body = json.loads(msg["content"])
                assert set(body) in ({"thought", "actions"}, {"thought", "final"}), record["id"]
                assert msg["weight"] in (0, 1)
            else:
                assert "weight" not in msg
        assert record["messages"][-1]["weight"] == 1


def test_assistant_tool_calls_use_the_agent_action_format():
    tools = {"search_runbooks", "parse_stack_trace", "lookup_error_code", "check_service_dependencies",
             "validate_remediation_command"}
    for record in TRACES:
        for msg in record["messages"]:
            if msg["role"] == "assistant" and "actions" in json.loads(msg["content"]):
                actions = json.loads(msg["content"])["actions"]
                assert 1 <= len(actions) <= 4
                for action in actions:
                    assert set(action) == {"tool", "arguments"} and action["tool"] in tools
                    assert isinstance(action["arguments"], dict)


def test_system_prompt_is_the_agents_prompt():
    async def specs():
        async with InMemoryMCPBackend() as backend:
            return await backend.list_tools()

    tool_specs = asyncio.run(specs())
    for record in TRACES:
        assert record["prompt_strategy"] == ZERO_SHOT
        expected = build_system_prompt(tool_specs, record["max_iterations"], ZERO_SHOT, max_actions=4)
        assert record["messages"][0]["content"] == expected


def test_self_correction_traces_mask_the_blocked_draft():
    recovery = [r for r in TRACES if r["recovery"]]
    assert {r["recovery"] for r in recovery} >= {"paraphrased_snippet", "search_as_mcp_tool", "wrong_tool_args",
                                                 "unsafe_command", "schema_error", "unsupported_diagnosis"}
    for record in TRACES:
        msgs = record["messages"]
        masked = [i for i, m in enumerate(msgs) if m.get("weight") == 0]
        if record["recovery"]:
            assert len(masked) == 1, record["id"]
            assert msgs[masked[0] + 1]["role"] == "user"
            assert msgs[masked[0] + 1]["content"].startswith(REJECTION_MARKERS)
        else:
            assert masked == [], record["id"]


# -- augmentation -------------------------------------------------------------------------

LOG = (
    "2026-11-14T12:10:53.870Z ERROR [PaymentGateway] [authorize-worker-9] Authorize failed order_id=ORD-51233 "
    "upstream=fraud-detection-service-6b8d4f7c9-q7w4z after 2000ms\n"
    "2026-11-14T12:10:55.915Z ERROR [PaymentGateway] [authorize-worker-9] Authorize failed order_id=ORD-51233 "
    "upstream=fraud-detection-service-6b8d4f7c9-n2m9t\n"
    "\tstatus = StatusCode.DEADLINE_EXCEEDED"
)


def test_augmentation_varies_only_surface_details_consistently():
    aug = augment_input(LOG, random.Random(1), ["timestamps", "pod_ids", "thread_names", "request_ids"], phrasing=0)
    assert set(aug.applied) == {"timestamps", "pod_ids", "thread_names", "request_ids"}
    out = aug.user_input
    for kept in ("ERROR [PaymentGateway]", "StatusCode.DEADLINE_EXCEEDED", "after 2000ms", "fraud-detection-service-"):
        assert kept in out
    for changed in ("2026-11-14T12:10:53.870Z", "6b8d4f7c9", "q7w4z", "[authorize-worker-9]", "ORD-51233"):
        assert changed not in out
    # one replica set, two pods; the same thread / order id is replaced the same way everywhere
    pods = re.findall(r"fraud-detection-service-([a-z0-9]+)-([a-z0-9]{5})", out)
    assert len(pods) == 2 and pods[0][0] == pods[1][0] and pods[0][1] != pods[1][1]
    assert len(set(re.findall(r"\[authorize-worker-\d+\]", out))) == 1
    assert len(set(re.findall(r"order_id=ORD-\d+", out))) == 1
    # timestamps keep their order and format
    stamps = re.findall(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z", out)
    assert len(stamps) == 2 and stamps[0] < stamps[1]
    # commands derived from the original input follow the same substitution
    pod = "fraud-detection-service-6b8d4f7c9-q7w4z"
    assert aug.apply(f"kubectl logs {pod} -n risk") == f"kubectl logs {aug.substitutions[pod]} -n risk"


def test_augmentation_is_deterministic_and_phrasing_wraps_the_input():
    a = augment_input(LOG, random.Random("x"), ["timestamps", "pod_ids"], phrasing=3)
    b = augment_input(LOG, random.Random("x"), ["timestamps", "pod_ids"], phrasing=3)
    assert a == b
    assert a.user_input == PHRASINGS[3].format(input=a.log_text) and "phrasing_3" in a.applied
    plain = augment_input("SQLSTATE 57014 in CatalogService", random.Random(0), ["timestamps", "pod_ids"])
    assert plain.user_input == "SQLSTATE 57014 in CatalogService" and plain.applied == []


def test_snippets_are_verbatim_sentences_of_the_chunk():
    chunk = ("## Root Cause Analysis  \n- **Mechanism:** `-Xmx1024m` lets the heap use the entire 1Gi limit. "
             "The kernel kills the container when memory goes over the limit.\n```bash\nkubectl top pod -n x\n```")
    candidates = snippet_candidates(chunk)
    assert "The kernel kills the container when memory goes over the limit." in candidates
    assert "kubectl top pod -n x" in candidates
    assert all(snippet_in_text(c, chunk) for c in candidates)
    assert pick_snippet(chunk, "the container is killed by the kernel") == (
        "The kernel kills the container when memory goes over the limit.")


# -- reproducibility ---------------------------------------------------------------------------


def test_committed_traces_match_the_generator():
    """Regenerate every domain in memory: the committed files must be up to date with the code."""
    for domain, case_ids in DOMAINS.items():
        assert asyncio.run(generate_domain(domain, case_ids, GD)) == BATCHES[domain], domain


def test_cli_defaults():
    args = build_arg_parser().parse_args([])
    assert args.variants == 8 and args.prompt_strategy == ZERO_SHOT and args.observation_role == "tool"
    assert args.val_cases_per_domain == 1
    assert not args.merge_only and args.domain is None
