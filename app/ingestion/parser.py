"""Parse knowledge-base Markdown files: YAML frontmatter + a list of Markdown blocks.

A *block* is the smallest unit the chunker may move around without breaking meaning:
a heading, a paragraph/list, a whole table, or a whole fenced code block.
"""

import hashlib
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml

_FRONTMATTER = re.compile(r"\A---[ \t]*\n(.*?)\n---[ \t]*(?:\n|\Z)", re.DOTALL)
_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_DOC_ID = re.compile(r"^KB-\d{3}$")


class DocumentParseError(ValueError):
    """The file is not a valid knowledge-base article."""


BlockKind = Literal["heading", "text", "table", "code"]


@dataclass(frozen=True)
class Block:
    kind: BlockKind
    text: str
    heading_level: int = 0  # 1-6 for headings, 0 otherwise
    heading_text: str = ""


@dataclass(frozen=True)
class ParsedDocument:
    doc_id: str
    title: str
    status: str
    effective_date: date | None
    owner: str | None
    supersedes: str | None
    superseded_by: str | None
    frontmatter: dict[str, Any]  # complete original metadata, JSON-serialisable
    body: str  # Markdown without the frontmatter
    source_path: str
    content_hash: str  # SHA-256 of the whole normalised file (metadata + body)
    blocks: list[Block] = field(repr=False)


def parse_markdown_file(path: Path) -> ParsedDocument:
    return parse_markdown(path.read_text(encoding="utf-8"), source_path=path.as_posix())


def parse_markdown(raw_text: str, source_path: str) -> ParsedDocument:
    # Normalise line endings so a Windows checkout does not look like a content change.
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    match = _FRONTMATTER.match(text)
    if not match:
        raise DocumentParseError(f"{source_path}: missing YAML frontmatter")
    try:
        # safe_load: frontmatter is untrusted input, never construct arbitrary objects.
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError as exc:
        raise DocumentParseError(f"{source_path}: invalid YAML frontmatter") from exc
    if not isinstance(meta, dict):
        raise DocumentParseError(f"{source_path}: frontmatter must be a mapping")

    for required in ("doc_id", "title", "status"):
        if not meta.get(required):
            raise DocumentParseError(f"{source_path}: frontmatter is missing '{required}'")
    doc_id = str(meta["doc_id"]).strip()
    if not _DOC_ID.match(doc_id):
        raise DocumentParseError(f"{source_path}: doc_id '{doc_id}' does not match KB-###")

    body = text[match.end():].strip("\n")
    if not body.strip():
        raise DocumentParseError(f"{source_path}: article body is empty")

    return ParsedDocument(
        doc_id=doc_id,
        title=str(meta["title"]).strip(),
        status=str(meta["status"]).strip().lower(),
        effective_date=_parse_date(meta.get("effective_date"), source_path),
        owner=_optional_str(meta.get("owner")),
        supersedes=_optional_str(meta.get("supersedes")),
        superseded_by=_optional_str(meta.get("superseded_by")),
        frontmatter=_json_safe(meta),
        body=body,
        source_path=source_path,
        content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        blocks=parse_blocks(body),
    )


def parse_blocks(body: str) -> list[Block]:
    """Split Markdown into headings, text, tables and fenced code blocks."""
    blocks: list[Block] = []
    lines = body.split("\n")
    buffer: list[str] = []
    buffer_kind: BlockKind | None = None

    def flush() -> None:
        nonlocal buffer, buffer_kind
        if buffer_kind and any(line.strip() for line in buffer):
            blocks.append(Block(kind=buffer_kind, text="\n".join(buffer).strip("\n")))
        buffer, buffer_kind = [], None

    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if stripped.startswith("```") or stripped.startswith("~~~"):
            flush()
            fence = stripped[:3]
            code = [line]
            index += 1
            while index < len(lines):
                code.append(lines[index])
                if lines[index].strip().startswith(fence):
                    break
                index += 1
            blocks.append(Block(kind="code", text="\n".join(code)))
        elif heading := _HEADING.match(line):
            flush()
            blocks.append(
                Block(
                    kind="heading",
                    text=line.strip(),
                    heading_level=len(heading.group(1)),
                    heading_text=heading.group(2).strip(),
                )
            )
        elif stripped.startswith("|"):
            if buffer_kind != "table":
                flush()
                buffer_kind = "table"
            buffer.append(line)
        elif not stripped:
            flush()
        else:
            if buffer_kind != "text":
                flush()
                buffer_kind = "text"
            buffer.append(line)
        index += 1
    flush()
    return blocks


def _parse_date(value: Any, source_path: str) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, date):  # YAML already parses ISO dates
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError as exc:
        raise DocumentParseError(f"{source_path}: invalid effective_date '{value}'") from exc


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _json_safe(value: Any) -> Any:
    """Make YAML values storable as JSON (dates become ISO strings)."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, date):
        return value.isoformat()
    return value
