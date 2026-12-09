import logging
from pathlib import Path
import numpy as np
import pytest

from src.ingest import (
    IngestionManifest,
    chunk_file,
    chunk_markdown_header_aware,
    chunk_markdown_naive,
    compute_sha256,
    normalize_section_anchor,
    scan_and_chunk_incremental,
    embed_texts,
    build_arg_parser, 
    run_cli, 
    IngestResult
)

import src.ingest as ingest_module

SAMPLE_RUNBOOK = """# RUNBOOK-PG-01: PostgreSQL Connection Pool Exhaustion

## Service Overview
OrderService uses an async SQLAlchemy pool capped at 100 connections.

## Common Error Signatures
FATAL: remaining connection slots are reserved for non-replication superuser connections (SQLSTATE 53300)

## Connection Leak in Order Worker
Unclosed async database sessions accumulate during traffic spikes when workers time out.

## Playbook Remediation
Run `SELECT * FROM pg_stat_activity;` and restart stuck worker pods.
"""


def test_normalize_section_anchor():
    assert normalize_section_anchor("Connection Leak in Order Worker") == "Connection-Leak-in-Order-Worker"
    assert normalize_section_anchor("  Playbook Remediation! ") == "Playbook-Remediation"
    assert normalize_section_anchor("") == "Overview"


def test_header_aware_chunking_metadata():
    chunks = chunk_markdown_header_aware(SAMPLE_RUNBOOK, doc_id="RUNBOOK-PG-01")
    assert len(chunks) >= 4

    anchors = [c.metadata["section_anchor"] for c in chunks]
    assert "Service-Overview" in anchors
    assert "Common-Error-Signatures" in anchors
    assert "Connection-Leak-in-Order-Worker" in anchors
    assert "Playbook-Remediation" in anchors

    for chunk in chunks:
        assert chunk.doc_id == "RUNBOOK-PG-01"
        assert chunk.metadata["doc_id"] == "RUNBOOK-PG-01"
        assert chunk.metadata["chunk_mode"] == "header"
        assert "section_anchor" in chunk.metadata


def test_header_aware_fallback_on_long_section():
    long_section_text = "# RUNBOOK-LONG\n\n## Symptoms\n" + ("Stack trace line with error details. " * 250)
    chunks = chunk_markdown_header_aware(
        long_section_text,
        doc_id="RUNBOOK-LONG",
        chunk_size_tokens=100,
        chunk_overlap_tokens=20,
    )
    assert len(chunks) > 1
    assert all(c.metadata["section_anchor"] == "Symptoms" for c in chunks)
    assert all(c.metadata["doc_id"] == "RUNBOOK-LONG" for c in chunks)


def test_naive_baseline_chunking():
    long_text = "A" * 1200
    chunks = chunk_markdown_naive(
        long_text,
        doc_id="RUNBOOK-NAIVE-01",
        chunk_size_chars=500,
        chunk_overlap_chars=50,
    )
    assert len(chunks) == 3
    for chunk in chunks:
        assert len(chunk.text) <= 500
        assert chunk.metadata["doc_id"] == "RUNBOOK-NAIVE-01"
        assert chunk.metadata["chunk_mode"] == "naive"


def test_sqlite_manifest_incremental_change_detection(tmp_path: Path):
    runbooks_dir = tmp_path / "runbooks"
    runbooks_dir.mkdir()
    db_path = tmp_path / "ingestion_manifest.db"

    rb1 = runbooks_dir / "RUNBOOK-PG-01.md"
    rb2 = runbooks_dir / "RUNBOOK-CACHE-01.md"
    template = runbooks_dir / "_TEMPLATE.md"

    rb1.write_text(SAMPLE_RUNBOOK, encoding="utf-8")
    rb2.write_text("# Cache Runbook\n## Symptoms\nRedis OOM", encoding="utf-8")
    template.write_text("# Template Ignored", encoding="utf-8")

    # 1. First run: both runbooks should be detected & processed, _TEMPLATE.md ignored
    first_run = scan_and_chunk_incremental(
        runbooks_dir=runbooks_dir,
        manifest_db_path=db_path,
        chunk_mode="header",
    )
    assert set(first_run.keys()) == {"RUNBOOK-PG-01", "RUNBOOK-CACHE-01"}

    # 2. Second run with no file changes: 0 files should be re-ingested
    second_run = scan_and_chunk_incremental(
        runbooks_dir=runbooks_dir,
        manifest_db_path=db_path,
        chunk_mode="header",
    )
    assert second_run == {}

    # 3. Modify only RUNBOOK-PG-01.md: only that file should be re-ingested
    rb1.write_text(SAMPLE_RUNBOOK + "\nAdditional note on connection limits.", encoding="utf-8")
    third_run = scan_and_chunk_incremental(
        runbooks_dir=runbooks_dir,
        manifest_db_path=db_path,
        chunk_mode="header",
    )
    assert set(third_run.keys()) == {"RUNBOOK-PG-01"}


def test_invalid_chunk_mode_raises(tmp_path: Path):
    sample_file = tmp_path / "RUNBOOK-TEST.md"
    sample_file.write_text(SAMPLE_RUNBOOK, encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported chunk_mode"):
        chunk_file(sample_file, chunk_mode="invalid")  # type: ignore[arg-type]

class FakeEmbedder:
    """Deterministic fake standing in for SentenceTransformer -- avoids
    downloading the real BGE model in these unit tests."""

    def __init__(self):
        self.encode_calls: list[list[str]] = []

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        self.encode_calls.append(list(texts))
        return np.array([[float(len(t) % 7), 0.0, 1.0] for t in texts])


@pytest.fixture(autouse=True)
def _reset_embedder_cache(monkeypatch):
    """Ensure no test leaks a cached _embedder into another test, and that
    nothing here can accidentally trigger a real model download."""
    monkeypatch.setattr(ingest_module, "_embedder", None, raising=False)
    yield
    monkeypatch.setattr(ingest_module, "_embedder", None, raising=False)


@pytest.fixture
def fake_embedder(monkeypatch) -> FakeEmbedder:
    fake = FakeEmbedder()
    monkeypatch.setattr(ingest_module, "get_embedder", lambda: fake)
    return fake


def test_embed_texts_empty_list_returns_empty(fake_embedder):
    assert embed_texts([]) == []
    assert fake_embedder.encode_calls == []


def test_embed_texts_calls_embedder_and_returns_vectors(fake_embedder):
    vectors = embed_texts(["hello world", "second chunk"])
    assert len(vectors) == 2
    assert fake_embedder.encode_calls == [["hello world", "second chunk"]]


def test_embed_texts_preserves_input_order(fake_embedder):
    texts = ["a", "bb", "ccc"]
    embed_texts(texts)
    assert fake_embedder.encode_calls[0] == texts


def test_build_arg_parser_requires_dir_and_mode():
    parser = build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])  # missing --dir and --mode


def test_build_arg_parser_rejects_invalid_mode():
    parser = build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--dir", "data/runbooks", "--mode", "invalid"])


def test_build_arg_parser_accepts_valid_args():
    parser = build_arg_parser()
    args = parser.parse_args(["--dir", "data/runbooks", "--mode", "both"])
    assert args.dir == "data/runbooks"
    assert args.mode == "both"
    assert args.manifest_db == "ingestion_manifest.db"
    assert args.chroma_dir == ingest_module.CHROMA_PERSIST_DIR


def test_run_cli_maps_mode_to_chunk_modes_and_logs_summary(monkeypatch, caplog):
    captured_kwargs = {}

    def fake_ingest(**kwargs):
        captured_kwargs.update(kwargs)
        return [
            IngestResult(doc_id="RUNBOOK-A", status="new", chunk_counts={"header": 3, "naive": 5}),
            IngestResult(doc_id="RUNBOOK-B", status="updated", chunk_counts={"header": 2, "naive": 4}),
            IngestResult(doc_id="RUNBOOK-C", status="skipped"),
        ]

    monkeypatch.setattr(ingest_module, "ingest_runbooks_to_chroma", fake_ingest)

    with caplog.at_level(logging.INFO, logger="src.ingest"):
        exit_code = run_cli(["--dir", "data/runbooks", "--mode", "both"])

    assert exit_code == 0
    assert captured_kwargs["modes"] == ("header", "naive")
    assert captured_kwargs["runbooks_dir"] == "data/runbooks"

    log_text = caplog.text
    assert "NEW:     RUNBOOK-A" in log_text
    assert "UPDATED: RUNBOOK-B" in log_text
    assert "SKIPPED: RUNBOOK-C" in log_text
    assert "new=1 updated=1 skipped=1 total_chunks_indexed=14" in log_text


def test_run_cli_single_mode_maps_correctly(monkeypatch):
    captured_kwargs = {}

    def fake_ingest(**kwargs):
        captured_kwargs.update(kwargs)
        return []

    monkeypatch.setattr(ingest_module, "ingest_runbooks_to_chroma", fake_ingest)
    run_cli(["--dir", "data/runbooks", "--mode", "naive"])

    assert captured_kwargs["modes"] == ("naive",)

# ---------------------------------------------------------------------------
# Front matter and HTML comments are not indexed
# ---------------------------------------------------------------------------
from src.ingest import strip_non_content  # noqa: E402

RUNBOOK_WITH_METADATA = """---
doc_id: RUNBOOK-PG-01
services: [OrderService]
error_codes: ["53300"]
---

<!-- template instructions for authors -->

# PostgreSQL Connection Pool Exhaustion

## Service Overview

OrderService writes to OrdersDB.

## Root Cause Analysis

Leaked connections.<!-- inline note -->
"""


def test_strip_non_content_removes_front_matter_and_comments():
    cleaned = strip_non_content(RUNBOOK_WITH_METADATA)
    assert cleaned.startswith("# PostgreSQL Connection Pool Exhaustion")
    assert "doc_id" not in cleaned and "<!--" not in cleaned
    assert "Leaked connections." in cleaned


def test_strip_non_content_keeps_documents_without_front_matter():
    text = "# Title\n\n## Section\n\n---\n\nA horizontal rule is content.\n"
    assert strip_non_content(text) == text


def test_chunk_file_does_not_index_front_matter(tmp_path: Path):
    path = tmp_path / "RUNBOOK-PG-01.md"
    path.write_text(RUNBOOK_WITH_METADATA, encoding="utf-8")
    for mode in ("header", "naive"):
        chunks = chunk_file(path, chunk_mode=mode)
        assert chunks
        assert all("doc_id:" not in c.text and "<!--" not in c.text for c in chunks)
    anchors = {c.metadata["section_anchor"] for c in chunk_file(path, chunk_mode="header")}
    assert "Overview" not in anchors
    assert {"Service-Overview", "Root-Cause-Analysis"} <= anchors


def test_real_runbooks_have_no_front_matter_chunk():
    for path in Path("data/runbooks").glob("*.md"):
        if path.name.startswith("_"):
            continue
        anchors = {c.metadata["section_anchor"] for c in chunk_file(path, chunk_mode="header")}
        assert "Overview" not in anchors, path.name


# ---------------------------------------------------------------------------
# Validation before indexing (Milestone 2 feedback: "how new or updated data is validated")
# ---------------------------------------------------------------------------
from src.ingest import REQUIRED_SECTIONS, ingest_runbooks_to_chroma, validate_runbook  # noqa: E402

VALID_RUNBOOK = """---
doc_id: RUNBOOK-TEST-01
doc_type: runbook
---

# Test Failure

## Service Overview
TestService writes to TestDB.

## Common Error Signatures
ERROR TestService: boom (TEST_42)

## Root Cause Analysis
The pool is too small.

## Playbook Remediation
Run `kubectl get pods -n test`.
"""


def _write(tmp_path: Path, name: str, text: str | bytes) -> Path:
    path = tmp_path / name
    path.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    return path


def test_valid_runbook_has_no_problems(tmp_path: Path):
    assert validate_runbook(_write(tmp_path, "RUNBOOK-TEST-01.md", VALID_RUNBOOK)) == []


def test_every_committed_runbook_is_valid():
    for path in sorted(Path("data/runbooks").glob("*.md")):
        if not path.name.startswith("_"):
            assert validate_runbook(path) == [], path.name


def test_validation_rejects_non_utf8(tmp_path: Path):
    path = _write(tmp_path, "RUNBOOK-TEST-01.md", VALID_RUNBOOK.encode("utf-8") + "café".encode("latin-1"))
    [problem] = validate_runbook(path)
    assert "not UTF-8" in problem


def test_validation_rejects_missing_or_mismatched_front_matter(tmp_path: Path):
    no_front_matter = VALID_RUNBOOK.split("---\n", 2)[2]
    assert any("front matter" in p for p in validate_runbook(_write(tmp_path, "RUNBOOK-TEST-01.md", no_front_matter)))
    renamed = _write(tmp_path, "RUNBOOK-TEST-02.md", VALID_RUNBOOK)
    assert any("does not match the file name" in p for p in validate_runbook(renamed))


@pytest.mark.parametrize("section", REQUIRED_SECTIONS)
def test_validation_rejects_a_missing_required_section(tmp_path: Path, section: str):
    text = VALID_RUNBOOK.replace(f"## {section}", f"### {section}")
    problems = validate_runbook(_write(tmp_path, "RUNBOOK-TEST-01.md", text))
    assert problems == [f"missing required section(s): ## {section}"]


def test_validation_rejects_an_empty_document(tmp_path: Path):
    text = "---\ndoc_id: RUNBOOK-TEST-01\n---\n<!-- only a comment -->\n"
    problems = validate_runbook(_write(tmp_path, "RUNBOOK-TEST-01.md", text))
    assert any("no content" in p for p in problems)


@pytest.fixture
def chroma_tmp(tmp_path: Path, monkeypatch, fake_embedder):
    monkeypatch.setattr(ingest_module, "_chroma_client", None, raising=False)
    yield tmp_path
    monkeypatch.setattr(ingest_module, "_chroma_client", None, raising=False)


def _ingest(root: Path):
    return ingest_runbooks_to_chroma(runbooks_dir=root / "runbooks", manifest_db_path=root / "manifest.db",
                                     chroma_persist_dir=root / "chroma", modes=("header",))


def test_invalid_document_is_not_indexed_and_is_retried_once_fixed(chroma_tmp: Path):
    runbooks = chroma_tmp / "runbooks"
    runbooks.mkdir()
    path = _write(runbooks, "RUNBOOK-TEST-01.md", VALID_RUNBOOK)
    [first] = _ingest(chroma_tmp)
    assert first.status == "new" and first.chunk_counts["header"] > 0
    collection = ingest_module.get_collection("header", client=ingest_module.get_chroma_client(chroma_tmp / "chroma"))
    indexed = collection.count()

    # an update that breaks the template: reported, not indexed, old chunks stay searchable
    _write(runbooks, "RUNBOOK-TEST-01.md", VALID_RUNBOOK.replace("## Root Cause Analysis", "## Notes"))
    [broken] = _ingest(chroma_tmp)
    assert broken.status == "invalid" and broken.chunk_counts == {}
    assert "## Root Cause Analysis" in broken.problems[0]
    assert collection.count() == indexed
    assert IngestionManifest(chroma_tmp / "manifest.db").get_stored_hash("RUNBOOK-TEST-01") != compute_sha256(path)

    # the manifest was not updated, so the fixed file is picked up again
    _write(runbooks, "RUNBOOK-TEST-01.md", VALID_RUNBOOK + "\nMore detail.\n")
    [fixed] = _ingest(chroma_tmp)
    assert fixed.status == "updated"
    [again] = _ingest(chroma_tmp)
    assert again.status == "skipped"


def test_run_cli_reports_invalid_documents_and_fails(monkeypatch, caplog):
    def fake_ingest(**kwargs):
        return [IngestResult(doc_id="RUNBOOK-A", status="new", chunk_counts={"header": 3}),
                IngestResult(doc_id="RUNBOOK-B", status="invalid", problems=["missing required section(s): ## Root Cause Analysis"])]

    monkeypatch.setattr(ingest_module, "ingest_runbooks_to_chroma", fake_ingest)
    with caplog.at_level(logging.INFO, logger="src.ingest"):
        exit_code = run_cli(["--dir", "data/runbooks", "--mode", "header"])
    assert exit_code == 1
    assert "INVALID: RUNBOOK-B (not indexed): missing required section(s): ## Root Cause Analysis" in caplog.text
    assert "invalid=1" in caplog.text
