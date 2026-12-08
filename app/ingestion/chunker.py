"""Heading-aware, table-preserving chunking.

Strategy:
1. If the whole article fits within `max_tokens`, it becomes ONE chunk. Short articles
   keep all their context (e.g. KB-003's table plus the P1 phone rule written after it).
2. Otherwise the article is split into sections at headings. Blocks within a section are
   packed greedily up to `max_tokens`. A block (paragraph, table, code) is never split
   unless it alone exceeds the limit.
3. A table that alone exceeds the limit is split by rows, and every piece repeats the
   header row and separator so no row is separated from its column names.
4. Section chunks start with a context line "Title > Section" so each chunk still says
   which article and section it came from when read (or embedded) on its own.
"""

import hashlib
from dataclasses import dataclass
from functools import lru_cache

import tiktoken

from app.ingestion.parser import Block, ParsedDocument

# Bump when the chunking logic changes, so ingestion re-indexes every document.
CHUNKER_VERSION = "1"


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    chunk_index: int
    section: str
    content: str
    token_count: int
    content_hash: str


@lru_cache(maxsize=1)
def _encoding() -> tiktoken.Encoding:
    # cl100k_base is the tokenizer used by OpenAI's text-embedding-3 models.
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_encoding().encode(text))


def chunk_document(
    doc: ParsedDocument, max_tokens: int, force_sections: bool = False
) -> list[Chunk]:
    """Split a parsed document into chunks. `force_sections` disables the whole-article rule
    (used to compare chunking strategies during evaluation)."""
    if not force_sections and count_tokens(doc.body) <= max_tokens:
        return [_make_chunk(doc, 0, doc.title, doc.body)]

    pieces: list[tuple[str, str]] = []  # (section, content)
    for section, blocks in _sections(doc):
        header = f"{section}\n\n"
        budget = max_tokens - count_tokens(header)
        for body in _pack_blocks(blocks, budget):
            pieces.append((section, header + body))
    return [_make_chunk(doc, index, section, text) for index, (section, text) in enumerate(pieces)]


def _sections(doc: ParsedDocument) -> list[tuple[str, list[Block]]]:
    """Group blocks under their heading path, e.g. 'Title > Common errors'."""
    sections: list[tuple[str, list[Block]]] = []
    path: list[tuple[int, str]] = []  # (heading level, heading text)
    current: list[Block] = []

    def section_name() -> str:
        names = [text for _, text in path if text != doc.title]
        return " > ".join([doc.title, *names])

    def close_section() -> None:
        # A section that is only its heading carries no information on its own.
        if any(block.kind != "heading" for block in current):
            sections.append((section_name(), list(current)))

    for block in doc.blocks:
        if block.kind == "heading":
            close_section()
            current = []
            path = [(level, text) for level, text in path if level < block.heading_level]
            path.append((block.heading_level, block.heading_text))
            if block.heading_level > 1:  # the H1 title is already in the context line
                current.append(block)
        else:
            current.append(block)
    close_section()
    return sections


def _pack_blocks(blocks: list[Block], budget: int) -> list[str]:
    """Greedily combine whole blocks into texts of at most `budget` tokens.

    A heading always stays with the block that follows it (never a heading-only chunk),
    so a chunk may exceed the budget by the length of one heading line.
    """
    texts: list[str] = []
    current: list[str] = []
    current_has_content = False

    for block in blocks:
        for part in _split_oversized(block, budget):
            too_big = count_tokens("\n\n".join([*current, part])) > budget
            if current_has_content and too_big:
                texts.append("\n\n".join(current))
                current, current_has_content = [], False
            current.append(part)
            current_has_content = current_has_content or block.kind != "heading"
    if current:
        texts.append("\n\n".join(current))
    return texts


def _split_oversized(block: Block, budget: int) -> list[str]:
    if count_tokens(block.text) <= budget:
        return [block.text]
    if block.kind == "table":
        return _split_table(block.text, budget)
    return _split_lines(block.text, budget)


def _split_table(table: str, budget: int) -> list[str]:
    """Split a table by rows, repeating the header row + separator in every piece."""
    lines = table.split("\n")
    header, rows = lines[:2], lines[2:]
    pieces: list[str] = []
    current: list[str] = []
    for row in rows:
        candidate = "\n".join([*header, *current, row])
        if current and count_tokens(candidate) > budget:
            pieces.append("\n".join([*header, *current]))
            current = [row]
        else:
            current.append(row)
    if current:
        pieces.append("\n".join([*header, *current]))
    return pieces


def _split_lines(text: str, budget: int) -> list[str]:
    """Fallback for an oversized paragraph/list/code block: split on line boundaries,
    and hard-split by tokens only if a single line exceeds the budget."""
    pieces: list[str] = []
    current: list[str] = []
    for line in text.split("\n"):
        if count_tokens(line) > budget:
            if current:
                pieces.append("\n".join(current))
                current = []
            tokens = _encoding().encode(line)
            pieces.extend(
                _encoding().decode(tokens[start : start + budget])
                for start in range(0, len(tokens), budget)
            )
            continue
        if current and count_tokens("\n".join([*current, line])) > budget:
            pieces.append("\n".join(current))
            current = []
        current.append(line)
    if current:
        pieces.append("\n".join(current))
    return pieces


def _make_chunk(doc: ParsedDocument, index: int, section: str, content: str) -> Chunk:
    content = content.strip()
    return Chunk(
        chunk_id=f"{doc.doc_id}#{index:03d}",
        doc_id=doc.doc_id,
        chunk_index=index,
        section=section,
        content=content,
        token_count=count_tokens(content),
        content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
    )
