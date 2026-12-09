import json
import re
from pathlib import Path

import pytest

from src.schemas import INSUFFICIENT_EVIDENCE, GoldenDatasetEntry, load_golden_dataset
from src.ingest import chunk_file

GD_PATH = Path("data/golden_dataset.json")
ERROR_REGISTRY_PATH = Path("data/config/error_registry.json")
TOPOLOGY_PATH = Path("data/config/topology.json")
ALLOWLIST_PATH = Path("data/config/command_allowlist.json")
RUNBOOKS_DIR = Path("data/runbooks")


def _is_command_allowed(cmd: str, allowlist_cfg: dict) -> bool:
    for rule in allowlist_cfg["blocked_patterns"]:
        if re.search(rule["pattern"], cmd, flags=re.IGNORECASE):
            return False
    return any(
        cmd.lower().startswith(prefix.lower())
        for prefix in allowlist_cfg["allowed_prefixes"]
    )


def test_golden_dataset_exists_and_validates():
    assert GD_PATH.exists(), "data/golden_dataset.json is missing"
    entries = load_golden_dataset(GD_PATH)
    assert len(entries) >= 32, "RC-9 Definition of Done requires >= 32 entries"

    # Verify negative (out-of-scope) cases are present
    out_of_scope = [e for e in entries if not e.in_scope]
    assert len(out_of_scope) >= 4, "RC-9 requires 4-6 out-of-scope negative cases"

    # Verify 60/40 adaptation vs held_out split balance
    adaptation_count = sum(1 for e in entries if e.split == "adaptation")
    ratio = adaptation_count / len(entries)
    assert 0.50 <= ratio <= 0.70, f"Expected ~60% adaptation split, got {ratio:.0%}"


def test_golden_dataset_matches_runbooks_and_configs():
    """Verify in-scope GD entries match error_registry.json, topology.json, command_allowlist.json, and runbook anchors."""
    entries = load_golden_dataset(GD_PATH)
    error_registry = json.loads(ERROR_REGISTRY_PATH.read_text(encoding="utf-8"))
    topology = json.loads(TOPOLOGY_PATH.read_text(encoding="utf-8"))
    allowlist = json.loads(ALLOWLIST_PATH.read_text(encoding="utf-8"))

    for entry in entries:
        if not entry.in_scope:
            # Out-of-scope lookup_error_code calls should NOT exist in error_registry
            for tc in entry.expected_tool_calls:
                if tc.tool_name == "lookup_error_code":
                    svc = tc.arguments["service"]
                    code = tc.arguments["code"]
                    assert code not in error_registry.get(svc, {}), (
                        f"{entry.id} is out-of-scope but ({svc}, {code}) exists in error_registry.json"
                    )
            continue

        # 1. Check expected_retrieved_docs exist in data/runbooks/
        valid_anchors_by_doc: dict[str, set[str]] = {}
        for doc_id in entry.expected_retrieved_docs:
            md_path = RUNBOOKS_DIR / f"{doc_id}.md"
            assert md_path.exists(), f"{entry.id} references missing runbook {md_path}"
            chunks = chunk_file(md_path, chunk_mode="header")
            valid_anchors_by_doc[doc_id] = {c.metadata["section_anchor"] for c in chunks}

        # 2. Check RAG evidence mappings use valid ## anchors produced by src/ingest.py
        for ev in entry.expected_evidence_mapping:
            if ev.source_type == "RAG":
                doc_id, anchor = ev.source_ref.split("#", 1)
                assert doc_id in valid_anchors_by_doc, (
                    f"{entry.id} cites {doc_id} in evidence mapping, not in expected_retrieved_docs"
                )
                assert anchor in valid_anchors_by_doc[doc_id], (
                    f"{entry.id} cites anchor '{anchor}' not produced by ingest.py for {doc_id}: "
                    f"expected one of {sorted(valid_anchors_by_doc[doc_id])}"
                )

        # 3. Check tool calls match error_registry, topology, and command_allowlist
        for tc in entry.expected_tool_calls:
            if tc.tool_name == "lookup_error_code":
                svc = tc.arguments["service"]
                code = tc.arguments["code"]
                assert svc in error_registry and code in error_registry[svc], (
                    f"{entry.id}: lookup_error_code({code!r}, {svc!r}) not found in error_registry.json"
                )
            elif tc.tool_name == "check_service_dependencies":
                svc = tc.arguments["service_name"]
                assert svc in topology, (
                    f"{entry.id}: check_service_dependencies({svc!r}) not found in topology.json"
                )
            elif tc.tool_name == "validate_remediation_command":
                cmd = tc.arguments["command"]
                assert _is_command_allowed(cmd, allowlist), (
                    f"{entry.id}: validate_remediation_command({cmd!r}) is blocked by command_allowlist.json"
                )

        # 4. Check all ground_truth_remediation commands are allowed by command_allowlist.json
        for cmd in entry.ground_truth_remediation:
            assert _is_command_allowed(cmd, allowlist), (
                f"{entry.id}: ground_truth_remediation command {cmd!r} is rejected by command_allowlist.json"
            )


# ---------------------------------------------------------------------------
# Domain B (Redis, caching & Kafka): INC-011 to INC-020
# Batch-specific checks: ID range, split, document coverage, input variety,
# merge into golden_dataset.json, and MCP evidence values vs data/config/.
# ---------------------------------------------------------------------------
DOMAIN_B_BATCH_PATH = Path("data/gd_batches/domain_b_cache.json")
DOMAIN_B_IDS = [f"INC-{n:03d}" for n in range(11, 21)]
DOMAIN_B_DOCS = {"RUNBOOK-CACHE-01", "RUNBOOK-CACHE-02", "RUNBOOK-KAFKA-01", "PM-2026-02"}

DOMAIN_B_BATCH = json.loads(DOMAIN_B_BATCH_PATH.read_text(encoding="utf-8-sig"))

_DEPENDENCY_ITEM = re.compile(
    r"(\w+) \((depends_on|depended_on_by), (sync|async)(?:, timeout_ms=(\d+))?\)"
)


def _calls(entry: dict, tool: str) -> list[dict]:
    return [c["arguments"] for c in entry["expected_tool_calls"] if c["tool_name"] == tool]


def test_domain_b_has_expected_ids():
    assert [e["id"] for e in DOMAIN_B_BATCH] == DOMAIN_B_IDS


@pytest.mark.parametrize("entry", DOMAIN_B_BATCH, ids=lambda e: e["id"])
def test_domain_b_entry_validates(entry):
    GoldenDatasetEntry.model_validate(entry)


def test_domain_b_split_is_60_40():
    adaptation = sum(e["split"] == "adaptation" for e in DOMAIN_B_BATCH)
    assert adaptation == 6 and len(DOMAIN_B_BATCH) - adaptation == 4


def test_domain_b_has_one_or_two_negative_cases():
    negatives = [e for e in DOMAIN_B_BATCH if not e["in_scope"]]
    assert 1 <= len(negatives) <= 2
    for e in negatives:
        assert e["ground_truth_diagnosis"] == INSUFFICIENT_EVIDENCE
        assert all(r.startswith(f"{INSUFFICIENT_EVIDENCE}:") for r in e["ground_truth_remediation"])


def test_domain_b_covers_every_domain_b_document():
    cited = {d for e in DOMAIN_B_BATCH for d in e["expected_retrieved_docs"]}
    assert cited == DOMAIN_B_DOCS


def test_domain_b_mixes_logs_and_natural_language_queries():
    logs = [e for e in DOMAIN_B_BATCH if _calls(e, "parse_stack_trace")]
    queries = [e for e in DOMAIN_B_BATCH if not _calls(e, "parse_stack_trace")]
    multi_line = [e for e in logs if e["user_input"].count("\n") >= 3]
    assert len(logs) >= 3 and len(queries) >= 3 and len(multi_line) >= 2


@pytest.mark.parametrize("entry", DOMAIN_B_BATCH, ids=lambda e: e["id"])
def test_domain_b_parse_stack_trace_receives_full_input(entry):
    for args in _calls(entry, "parse_stack_trace"):
        assert args["raw_log"] == entry["user_input"]


def test_domain_b_is_merged_into_golden_dataset():
    merged = {e["id"]: e for e in json.loads(GD_PATH.read_text(encoding="utf-8-sig"))}
    for entry in DOMAIN_B_BATCH:
        assert merged.get(entry["id"]) == entry, (
            f"{entry['id']} differs from data/golden_dataset.json; run eval/merge_golden_dataset.py"
        )


@pytest.mark.parametrize("entry", DOMAIN_B_BATCH, ids=lambda e: e["id"])
def test_domain_b_lookup_evidence_matches_registry(entry):
    registry = json.loads(ERROR_REGISTRY_PATH.read_text(encoding="utf-8"))
    for item in entry["expected_evidence_mapping"]:
        ref = item["source_ref"]
        if item["source_type"] != "MCP" or not ref.startswith("lookup_error_code -> "):
            continue
        output = ref.split(" -> ", 1)[1]
        if output == "status=unknown_code":
            assert not entry["in_scope"]
            for args in _calls(entry, "lookup_error_code"):
                assert args["code"] not in registry.get(args["service"], {})
            continue
        values = dict(part.split("=", 1) for part in output.split(", "))
        record = registry[values.pop("service")][values.pop("code")]
        known = {**record["configured_limits"], **{k: record[k] for k in ("category", "severity", "owning_team")}}
        for key, value in values.items():
            assert str(known.get(key)) == value, f"{ref}: registry has {key}={known.get(key)}"


@pytest.mark.parametrize("entry", DOMAIN_B_BATCH, ids=lambda e: e["id"])
def test_domain_b_dependency_evidence_matches_topology(entry):
    topology = json.loads(TOPOLOGY_PATH.read_text(encoding="utf-8"))
    for item in entry["expected_evidence_mapping"]:
        ref = item["source_ref"]
        if item["source_type"] != "MCP" or not ref.startswith("check_service_dependencies -> "):
            continue
        (service,) = [a["service_name"] for a in _calls(entry, "check_service_dependencies")]
        items = _DEPENDENCY_ITEM.findall(ref)
        assert items, f"{ref}: expected 'Name (depends_on, sync, timeout_ms=N)' items"
        for name, relationship, call_type, timeout in items:
            assert relationship == "depends_on"
            deps = {d["service"]: d for d in topology[service]["dependencies"]}
            assert name in deps, f"{service} does not depend on {name}"
            assert deps[name]["call_type"] == call_type
            assert deps[name]["caller_timeout_ms"] == (int(timeout) if timeout else None)

# ---------------------------------------------------------------------------
# Domain C (Infrastructure: Kubernetes, memory, probes, disk): INC-021 to INC-030
# ---------------------------------------------------------------------------
DOMAIN_C_BATCH_PATH = Path("data/gd_batches/domain_c_infra.json")
DOMAIN_C_IDS = [f"INC-{n:03d}" for n in range(21, 31)]
DOMAIN_C_DOCS = {"RUNBOOK-INFRA-01", "RUNBOOK-INFRA-02", "RUNBOOK-INFRA-03"}

DOMAIN_C_BATCH = json.loads(DOMAIN_C_BATCH_PATH.read_text(encoding="utf-8-sig"))


def test_domain_c_has_expected_ids():
    assert [e["id"] for e in DOMAIN_C_BATCH] == DOMAIN_C_IDS


@pytest.mark.parametrize("entry", DOMAIN_C_BATCH, ids=lambda e: e["id"])
def test_domain_c_entry_validates(entry):
    GoldenDatasetEntry.model_validate(entry)


def test_domain_c_split_is_60_40():
    adaptation = sum(e["split"] == "adaptation" for e in DOMAIN_C_BATCH)
    assert adaptation == 6 and len(DOMAIN_C_BATCH) - adaptation == 4


def test_domain_c_has_one_or_two_negative_cases():
    negatives = [e for e in DOMAIN_C_BATCH if not e["in_scope"]]
    assert 1 <= len(negatives) <= 2
    for e in negatives:
        assert e["ground_truth_diagnosis"] == INSUFFICIENT_EVIDENCE
        assert e["expected_retrieved_docs"] == []
        assert all(r.startswith(f"{INSUFFICIENT_EVIDENCE}:") for r in e["ground_truth_remediation"])


def test_domain_c_covers_every_domain_c_document():
    cited = {d for e in DOMAIN_C_BATCH for d in e["expected_retrieved_docs"]}
    assert cited == DOMAIN_C_DOCS


def test_domain_c_mixes_logs_and_natural_language_queries():
    logs = [e for e in DOMAIN_C_BATCH if _calls(e, "parse_stack_trace")]
    queries = [e for e in DOMAIN_C_BATCH if not _calls(e, "parse_stack_trace")]
    multi_line = [e for e in logs if e["user_input"].count("\n") >= 3]
    assert len(logs) >= 3 and len(queries) >= 3 and len(multi_line) >= 2


@pytest.mark.parametrize("entry", DOMAIN_C_BATCH, ids=lambda e: e["id"])
def test_domain_c_parse_stack_trace_receives_full_input(entry):
    for args in _calls(entry, "parse_stack_trace"):
        assert args["raw_log"] == entry["user_input"]


def test_domain_c_is_merged_into_golden_dataset():
    merged = {e["id"]: e for e in json.loads(GD_PATH.read_text(encoding="utf-8-sig"))}
    for entry in DOMAIN_C_BATCH:
        assert merged.get(entry["id"]) == entry, (
            f"{entry['id']} differs from data/golden_dataset.json; run eval/merge_golden_dataset.py"
        )


@pytest.mark.parametrize("entry", DOMAIN_C_BATCH, ids=lambda e: e["id"])
def test_domain_c_lookup_evidence_matches_registry(entry):
    registry = json.loads(ERROR_REGISTRY_PATH.read_text(encoding="utf-8"))
    for item in entry["expected_evidence_mapping"]:
        ref = item["source_ref"]
        if item["source_type"] != "MCP" or not ref.startswith("lookup_error_code -> "):
            continue
        output = ref.split(" -> ", 1)[1]
        if output == "status=unknown_code":
            assert not entry["in_scope"]
            for args in _calls(entry, "lookup_error_code"):
                assert args["code"] not in registry.get(args["service"], {})
            continue
        values = dict(part.split("=", 1) for part in output.split(", "))
        record = registry[values.pop("service")][values.pop("code")]
        known = {**record["configured_limits"], **{k: record[k] for k in ("category", "severity", "owning_team")}}
        for key, value in values.items():
            assert str(known.get(key)) == value, f"{ref}: registry has {key}={known.get(key)}"


# ---------------------------------------------------------------------------
# Related cases and the split (Milestone 2 feedback)
# data/golden_dataset_groups.json: scenario groups (same runbook + same mechanism)
# and the held_out subsets used to report fine-tuned results (RC-27).
# ---------------------------------------------------------------------------
GROUPS_PATH = Path("data/golden_dataset_groups.json")
GROUPS = json.loads(GROUPS_PATH.read_text(encoding="utf-8"))
GD_BY_ID = {e["id"]: e for e in json.loads(GD_PATH.read_text(encoding="utf-8-sig"))}
DOMAIN_OF = {
    e["id"]: path.stem
    for path in sorted(Path("data/gd_batches").glob("*.json"))
    for e in json.loads(path.read_text(encoding="utf-8-sig"))
}
REPRESENTATIVE_CASES = ["INC-001", "INC-014", "INC-028", "INC-032", "INC-020"]


def test_every_case_is_in_exactly_one_scenario_group():
    members = [c for g in GROUPS["groups"] for c in g["cases"]]
    assert sorted(members) == sorted(GD_BY_ID)
    for group in GROUPS["groups"]:
        for case_id, split in group["cases"].items():
            entry = GD_BY_ID[case_id]
            assert split == entry["split"], case_id
            if group["runbook"] is None:
                assert not entry["in_scope"] and len(group["cases"]) == 1
            else:
                assert entry["in_scope"] and entry["expected_retrieved_docs"] == [group["runbook"]], case_id


def test_held_out_subsets_follow_from_the_groups():
    group_of = {c: g for g in GROUPS["groups"] for c in g["cases"]}
    expected = {"seen_scenario": [], "new_sub_cause": [], "out_of_scope": []}
    for case_id, entry in sorted(GD_BY_ID.items()):
        if entry["split"] != "held_out":
            continue
        group = group_of[case_id]
        if not entry["in_scope"]:
            expected["out_of_scope"].append(case_id)
        elif "adaptation" in group["cases"].values():
            expected["seen_scenario"].append(case_id)
        else:
            expected["new_sub_cause"].append(case_id)
        info = GROUPS["held_out_cases"][case_id]
        assert info["group"] == group["group"]
        assert all(GD_BY_ID[r]["split"] == "adaptation" for r in info["related_adaptation_cases"])
    assert GROUPS["held_out_subsets"] == expected
    assert set(GROUPS["held_out_cases"]) == {c for v in expected.values() for c in v}


def test_split_is_60_40_and_stratified_by_domain():
    for domain in sorted(set(DOMAIN_OF.values())):
        cases = [GD_BY_ID[c] for c, d in DOMAIN_OF.items() if d == domain]
        counts = {(s, i): sum(e["split"] == s and e["in_scope"] == i for e in cases)
                  for s in ("adaptation", "held_out") for i in (True, False)}
        assert counts == {("adaptation", True): 5, ("adaptation", False): 1,
                          ("held_out", True): 3, ("held_out", False): 1}, domain


def test_fine_tuning_traces_stay_with_their_parent_case_inside_adaptation():
    traces_path = Path("data/finetune/traces.jsonl")
    traces = [json.loads(line) for line in traces_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    folds: dict[str, set[str]] = {}
    for trace in traces:
        assert GD_BY_ID[trace["source_case"]]["split"] == "adaptation", trace["id"]
        assert trace["id"].startswith(trace["source_case"] + "-v")
        folds.setdefault(trace["source_case"], set()).add(trace["fold"])
    assert all(len(f) == 1 for f in folds.values()), "all variants of a case must share one fold"
    held_out_ids = {c for c, e in GD_BY_ID.items() if e["split"] == "held_out"}
    text = traces_path.read_text(encoding="utf-8")
    assert not [c for c in held_out_ids if re.search(rf"\b{c}\b", text)]


@pytest.mark.parametrize("case_id", REPRESENTATIVE_CASES)
def test_representative_cases_are_verified_against_the_real_tools(case_id):
    """The five cases shown in docs/Architecture_and_Plan.md section 3: expected evidence = actual tool output."""
    from src import mcp_server

    entry = GD_BY_ID[case_id]
    outputs = {}
    for call in entry["expected_tool_calls"]:
        result = getattr(mcp_server, call["tool_name"])(**call["arguments"])
        outputs[call["tool_name"]] = result
        if call["tool_name"] == "validate_remediation_command":
            assert result.allowed, call["arguments"]
    if entry["in_scope"]:
        if "lookup_error_code" in outputs:
            assert outputs["lookup_error_code"].status == "found"
        for ev in entry["expected_evidence_mapping"]:
            if ev["source_type"] == "MCP":
                assert ev["source_ref"].split(" ->")[0] in outputs, ev["source_ref"]
    else:
        assert entry["expected_retrieved_docs"] == []
        assert outputs["lookup_error_code"].status == "unknown_code"
        assert entry["ground_truth_diagnosis"] == INSUFFICIENT_EVIDENCE
    assert {DOMAIN_OF[c] for c in REPRESENTATIVE_CASES} == set(DOMAIN_OF.values())
