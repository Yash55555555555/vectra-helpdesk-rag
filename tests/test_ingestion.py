from datetime import date
from pathlib import Path

import httpx2
import openai
import pytest
from sqlalchemy import func, select

from app.core.policy import exclusion_reason
from app.db.models import ChunkRecord, DocumentRecord, IngestionRun
from app.ingestion.chunker import chunk_document, count_tokens
from app.ingestion.parser import DocumentParseError, parse_blocks, parse_markdown, parse_markdown_file
from app.ingestion.pipeline import ingest_directory
from tests.conftest import CountingEmbeddings

TODAY = date(2026, 12, 8)
CURRENT_DOCS = {"KB-001", "KB-003", "KB-004", "KB-005", "KB-006", "KB-007", "KB-008"}


def _doc(body: str, **meta: str) -> str:
    fields = {"doc_id": "KB-900", "title": "Test article", "status": "current", "effective_date": "2025-01-01"}
    fields.update(meta)
    header = "\n".join(f"{key}: {value}" for key, value in fields.items())
    return f"---\n{header}\n---\n{body}"


# ---------------------------------------------------------------- parser


def test_all_nine_articles_parse_with_metadata(kb_dir: Path) -> None:
    docs = {doc.doc_id: doc for doc in map(parse_markdown_file, sorted(kb_dir.glob("*.md")))}
    assert set(docs) == CURRENT_DOCS | {"KB-002", "KB-099"}
    assert docs["KB-002"].status == "deprecated"
    assert docs["KB-002"].superseded_by == "KB-007"
    assert docs["KB-007"].supersedes == "KB-002"
    assert docs["KB-099"].status == "unverified"
    assert docs["KB-007"].effective_date == date(2026, 4, 1)
    assert docs["KB-001"].owner == "Identity & Access"
    # Complete original frontmatter is preserved, with dates JSON-safe.
    assert docs["KB-007"].frontmatter == {
        "doc_id": "KB-007",
        "title": "Connecting to VPN with ZenTunnel",
        "status": "current",
        "effective_date": "2026-04-01",
        "supersedes": "KB-002",
        "owner": "Network Ops",
    }
    assert not any(doc.body.startswith("---") for doc in docs.values())


def test_windows_line_endings_do_not_change_the_hash() -> None:
    text = _doc("# Title\n\nBody line.\n")
    unix = parse_markdown(text, "a.md")
    windows = parse_markdown(text.replace("\n", "\r\n"), "a.md")
    assert unix.content_hash == windows.content_hash


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("# No frontmatter", "missing YAML frontmatter"),
        ("---\ntitle: x\nstatus: current\n---\nbody", "missing 'doc_id'"),
        ("---\ndoc_id: ABC\ntitle: x\nstatus: current\n---\nbody", "does not match"),
        ("---\ndoc_id: KB-1: :\n---\nbody", "invalid YAML"),
        (_doc(""), "body is empty"),
        (_doc("text", effective_date="soon"), "invalid effective_date"),
    ],
)
def test_invalid_documents_are_rejected(raw: str, message: str) -> None:
    with pytest.raises(DocumentParseError, match=message):
        parse_markdown(raw, "bad.md")


def test_yaml_frontmatter_cannot_construct_python_objects() -> None:
    with pytest.raises(DocumentParseError):
        parse_markdown("---\ndoc_id: !!python/object/apply:os.system ['echo hi']\n---\nbody", "evil.md")


def test_tables_are_parsed_as_single_blocks() -> None:
    blocks = parse_blocks("Intro text\n\n| A | B |\n| --- | --- |\n| 1 | 2 |\n| 3 | 4 |\nAfter table")
    assert [block.kind for block in blocks] == ["text", "table", "text"]
    assert blocks[1].text.count("\n") == 3


def test_code_fences_hide_headings_and_tables() -> None:
    blocks = parse_blocks("```\n# not a heading\n| not | table |\n```\n## Real heading")
    assert [block.kind for block in blocks] == ["code", "heading"]


# ---------------------------------------------------------------- policy


def test_only_current_documents_are_eligible(kb_dir: Path) -> None:
    reasons = {
        doc.doc_id: exclusion_reason(doc, TODAY)
        for doc in map(parse_markdown_file, sorted(kb_dir.glob("*.md")))
    }
    eligible = {doc_id for doc_id, reason in reasons.items() if reason is None}
    assert eligible == CURRENT_DOCS
    assert reasons["KB-002"] == "deprecated; superseded by KB-007"
    assert "unverified" in reasons["KB-099"]


@pytest.mark.parametrize(
    ("meta", "expected"),
    [
        ({"status": "draft"}, "status 'draft' is not approved"),
        ({"superseded_by": "KB-901"}, "superseded by KB-901"),
        ({"effective_date": "2027-01-01"}, "not yet effective"),
    ],
)
def test_suspicious_current_documents_are_excluded(meta: dict[str, str], expected: str) -> None:
    doc = parse_markdown(_doc("Body", **meta), "x.md")
    reason = exclusion_reason(doc, TODAY)
    assert reason is not None and expected in reason


# ---------------------------------------------------------------- chunker


def test_every_current_article_is_one_chunk_at_default_size(kb_dir: Path) -> None:
    for path in sorted(kb_dir.glob("*.md")):
        doc = parse_markdown_file(path)
        chunks = chunk_document(doc, max_tokens=400)
        assert len(chunks) == 1
        assert chunks[0].chunk_id == f"{doc.doc_id}#000"
        assert chunks[0].content == doc.body.strip()


def test_kb003_table_stays_with_p1_phone_rule(kb_dir: Path) -> None:
    doc = parse_markdown_file(kb_dir / "KB-003_priority_sla.md")
    [chunk] = chunk_document(doc, max_tokens=400)
    assert "| P1 |" in chunk.content and "ext. 4357" in chunk.content


def test_section_chunking_follows_headings_and_keeps_tables_whole(kb_dir: Path) -> None:
    doc = parse_markdown_file(kb_dir / "KB-007_vpn_zentunnel.md")
    chunks = chunk_document(doc, max_tokens=400, force_sections=True)
    sections = [chunk.section for chunk in chunks]
    assert sections == [
        "Connecting to VPN with ZenTunnel",
        "Connecting to VPN with ZenTunnel > Install",
        "Connecting to VPN with ZenTunnel > Common errors",
    ]
    errors = chunks[2].content
    assert errors.startswith("Connecting to VPN with ZenTunnel > Common errors")
    assert "| Error | Meaning | Fix |" in errors and "ZT-401" in errors and "Split tunnel" in errors
    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2]


def test_oversized_table_is_split_by_rows_with_header_repeated() -> None:
    rows = "\n".join(f"| ERR-{i:03d} | {'meaning ' * 8}| {'fix step ' * 8}|" for i in range(40))
    body = f"# Errors\n\n## Error table\n\n| Code | Meaning | Fix |\n| --- | --- | --- |\n{rows}"
    doc = parse_markdown(_doc(body), "big.md")
    chunks = chunk_document(doc, max_tokens=300)
    assert len(chunks) > 1
    seen_rows = []
    for chunk in chunks:
        assert "| Code | Meaning | Fix |\n| --- | --- | --- |" in chunk.content
        assert chunk.token_count <= 300
        seen_rows += [line for line in chunk.content.split("\n") if line.startswith("| ERR-")]
    assert len(seen_rows) == 40 == len(set(seen_rows))  # every row exactly once


def test_heading_is_never_left_alone_in_a_chunk() -> None:
    big_table = "| A | B |\n| --- | --- |\n" + "\n".join(f"| {i} | {'x ' * 30}|" for i in range(12))
    body = f"# T\n\nIntro paragraph.\n\n## Lookup\n\n{big_table}"
    doc = parse_markdown(_doc(body, title="T"), "t.md")
    for chunk in chunk_document(doc, max_tokens=200):
        lines = [line for line in chunk.content.split("\n")[1:] if line.strip()]
        assert not all(line.startswith("#") for line in lines)


def test_chunking_is_deterministic(kb_dir: Path) -> None:
    doc = parse_markdown_file(kb_dir / "KB-001_password_reset.md")
    assert chunk_document(doc, 120, force_sections=True) == chunk_document(doc, 120, force_sections=True)


def test_count_tokens() -> None:
    assert count_tokens("hello world") == 2


# ---------------------------------------------------------------- pipeline (database)


@pytest.mark.integration
def test_ingestion_indexes_only_current_documents(session_factory, kb_dir, fake_embeddings) -> None:
    report = ingest_directory(
        session_factory, kb_dir, fake_embeddings, embedding_model="fake", max_tokens=400, today=TODAY
    )
    assert report.succeeded
    assert set(report.indexed_new) == CURRENT_DOCS
    assert {item["doc_id"]: item["reason"] for item in report.excluded} == {
        "KB-002": "deprecated; superseded by KB-007",
        "KB-099": "unverified user-contributed content; not an authoritative source",
    }
    with session_factory() as session:
        documents = {d.doc_id: d for d in session.scalars(select(DocumentRecord))}
        chunk_doc_ids = set(session.scalars(select(ChunkRecord.doc_id)))
        run = session.scalars(select(IngestionRun)).one()
    # Metadata of excluded documents is kept; their content is not indexed.
    assert set(documents) == CURRENT_DOCS | {"KB-002", "KB-099"}
    assert documents["KB-002"].is_indexed is False
    assert documents["KB-002"].superseded_by == "KB-007"
    assert chunk_doc_ids == CURRENT_DOCS
    assert run.status == "succeeded" and run.report["excluded"] == report.excluded


@pytest.mark.integration
def test_reingestion_is_idempotent_and_makes_no_embedding_calls(session_factory, kb_dir, fake_embeddings) -> None:
    ingest_directory(session_factory, kb_dir, fake_embeddings, embedding_model="fake", max_tokens=400, today=TODAY)
    calls_after_first_run = fake_embeddings.document_calls
    report = ingest_directory(
        session_factory, kb_dir, fake_embeddings, embedding_model="fake", max_tokens=400, today=TODAY
    )
    assert fake_embeddings.document_calls == calls_after_first_run
    assert set(report.unchanged) == CURRENT_DOCS
    assert report.indexed_new == report.indexed_updated == []
    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(ChunkRecord)) == len(CURRENT_DOCS)


@pytest.mark.integration
def test_changed_document_is_reindexed(session_factory, kb_copy, fake_embeddings) -> None:
    ingest_directory(session_factory, kb_copy, fake_embeddings, embedding_model="fake", max_tokens=400, today=TODAY)
    path = kb_copy / "KB-001_password_reset.md"
    path.write_text(path.read_text(encoding="utf-8").replace("30 minutes", "45 minutes"), encoding="utf-8")

    report = ingest_directory(
        session_factory, kb_copy, fake_embeddings, embedding_model="fake", max_tokens=400, today=TODAY
    )
    assert report.indexed_updated == ["KB-001"]
    assert len(report.unchanged) == len(CURRENT_DOCS) - 1
    with session_factory() as session:
        contents = session.scalars(select(ChunkRecord.content).where(ChunkRecord.doc_id == "KB-001")).all()
    assert len(contents) == 1 and "45 minutes" in contents[0]


@pytest.mark.integration
def test_changing_embedding_model_reembeds_everything(session_factory, kb_dir, fake_embeddings) -> None:
    ingest_directory(session_factory, kb_dir, fake_embeddings, embedding_model="fake-a", max_tokens=400, today=TODAY)
    report = ingest_directory(
        session_factory, kb_dir, fake_embeddings, embedding_model="fake-b", max_tokens=400, today=TODAY
    )
    assert set(report.indexed_updated) == CURRENT_DOCS


@pytest.mark.integration
def test_deprecating_a_document_removes_its_chunks(session_factory, kb_copy, fake_embeddings) -> None:
    ingest_directory(session_factory, kb_copy, fake_embeddings, embedding_model="fake", max_tokens=400, today=TODAY)
    path = kb_copy / "KB-004_email_mobile.md"
    path.write_text(path.read_text(encoding="utf-8").replace("status: current", "status: deprecated"), encoding="utf-8")

    report = ingest_directory(
        session_factory, kb_copy, fake_embeddings, embedding_model="fake", max_tokens=400, today=TODAY
    )
    assert {"doc_id": "KB-004", "status": "deprecated", "reason": "deprecated"} in report.excluded
    with session_factory() as session:
        assert not session.scalars(select(ChunkRecord).where(ChunkRecord.doc_id == "KB-004")).all()


@pytest.mark.integration
def test_deleted_file_is_deindexed_but_metadata_kept(session_factory, kb_copy, fake_embeddings) -> None:
    ingest_directory(session_factory, kb_copy, fake_embeddings, embedding_model="fake", max_tokens=400, today=TODAY)
    (kb_copy / "KB-008_software_requests.md").unlink()

    report = ingest_directory(
        session_factory, kb_copy, fake_embeddings, embedding_model="fake", max_tokens=400, today=TODAY
    )
    assert report.removed == ["KB-008"]
    with session_factory() as session:
        record = session.scalars(select(DocumentRecord).where(DocumentRecord.doc_id == "KB-008")).one()
        assert record.is_indexed is False and record.exclusion_reason == "source file no longer present"
        assert not session.scalars(select(ChunkRecord).where(ChunkRecord.doc_id == "KB-008")).all()


@pytest.mark.integration
def test_broken_file_keeps_last_good_version_and_reports_error(session_factory, kb_copy, fake_embeddings) -> None:
    ingest_directory(session_factory, kb_copy, fake_embeddings, embedding_model="fake", max_tokens=400, today=TODAY)
    (kb_copy / "KB-006_security_incidents.md").write_text("no frontmatter any more", encoding="utf-8")

    report = ingest_directory(
        session_factory, kb_copy, fake_embeddings, embedding_model="fake", max_tokens=400, today=TODAY
    )
    assert not report.succeeded and report.removed == []
    assert "KB-006_security_incidents.md" in report.errors[0]["source"]
    with session_factory() as session:
        assert session.scalars(select(ChunkRecord).where(ChunkRecord.doc_id == "KB-006")).all()


@pytest.mark.integration
def test_full_text_column_is_generated(session_factory, kb_dir, fake_embeddings) -> None:
    ingest_directory(session_factory, kb_dir, fake_embeddings, embedding_model="fake", max_tokens=400, today=TODAY)
    with session_factory() as session:
        hits = session.scalars(
            select(ChunkRecord.doc_id).where(
                ChunkRecord.search_tsv.op("@@")(func.plainto_tsquery("english", "dispatch"))
            )
        ).all()
    assert set(hits) == {"KB-003", "KB-005"}


class _RejectingEmbeddings(CountingEmbeddings):
    """Behaves like OpenAI with an invalid API key."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls += 1
        request = httpx2.Request("POST", "https://api.openai.com/v1/embeddings")
        raise openai.AuthenticationError(
            "Incorrect API key provided", response=httpx2.Response(401, request=request), body=None
        )


class _FlakyEmbeddings(CountingEmbeddings):
    """Fails once with a non-fatal error (e.g. a timeout after retries), then works."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.document_calls == 0:
            self.document_calls += 1
            raise TimeoutError("simulated timeout")
        return super().embed_documents(texts)


@pytest.mark.integration
def test_invalid_api_key_aborts_the_run_after_one_call(session_factory, kb_dir) -> None:
    embeddings = _RejectingEmbeddings()
    report = ingest_directory(session_factory, kb_dir, embeddings, embedding_model="fake", max_tokens=400, today=TODAY)
    assert embeddings.document_calls == 1  # one batched call, no retry per document
    assert report.aborted == "AuthenticationError: check OpenAI configuration"
    assert len(report.errors) == len(CURRENT_DOCS)
    assert {error["error"] for error in report.errors} == {"AuthenticationError"}
    with session_factory() as session:
        assert session.scalars(select(IngestionRun.status)).one() == "aborted"
        assert not session.scalars(select(ChunkRecord)).all()


@pytest.mark.integration
def test_failed_embedding_batch_writes_nothing_and_next_run_repairs_it(session_factory, kb_dir) -> None:
    embeddings = _FlakyEmbeddings()
    first = ingest_directory(session_factory, kb_dir, embeddings, embedding_model="fake", max_tokens=400, today=TODAY)
    assert first.aborted is None  # a timeout is not fatal: the run completes with errors
    assert len(first.errors) == len(CURRENT_DOCS) and not first.indexed_new
    assert {item["doc_id"] for item in first.excluded} == {"KB-002", "KB-099"}  # still recorded

    second = ingest_directory(session_factory, kb_dir, embeddings, embedding_model="fake", max_tokens=400, today=TODAY)
    assert second.succeeded and set(second.indexed_new) == CURRENT_DOCS
    assert second.embedding_requests == 1


@pytest.mark.integration
def test_database_rejects_vectors_of_the_wrong_size(session_factory, kb_dir) -> None:
    """Guards against EMBEDDING_DIMENSIONS not matching the model's real output."""

    class WrongSizeEmbeddings(CountingEmbeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[0.1] * 8 for _ in texts]

    report = ingest_directory(session_factory, kb_dir, WrongSizeEmbeddings(), embedding_model="fake", max_tokens=400, today=TODAY)
    assert len(report.errors) == len(CURRENT_DOCS) and not report.indexed_new
    with session_factory() as session:
        assert not session.scalars(select(ChunkRecord)).all()
