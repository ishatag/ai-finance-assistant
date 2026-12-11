"""Step 2 of RAG: cut each article into small passages ("chunks").

Why chunk? (1) Embedding a whole article blurs its meaning into one point; a small passage has a
sharper meaning, so search finds the exact paragraph. (2) The LLM prompt has limited room, and we
only want to send the relevant passages.

This is a small, heading-aware chunker so you can see how chunking works. LangChain's
RecursiveCharacterTextSplitter (used in your Week 8 project) does the same job.

Rules:
  1. Split at Markdown headings first (a chunk never mixes two sections).
  2. Inside a section, pack whole paragraphs until the size limit.
  3. A paragraph too long for one chunk is split by sentences.
  4. Neighbouring chunks overlap a little so an idea cut at a boundary is not lost.
  5. A "Sources and further reading" section is not indexed (see SKIPPED_HEADINGS).
  6. Every chunk starts with "Title > Section" so it still makes sense on its own.
"""

import re
from dataclasses import dataclass

from src.rag.documents import Article

_HEADING = re.compile(r"^#{1,4}\s+(.+?)\s*$")

# Link lists carry no teaching content, but they mention topic words, so they would match searches
# and crowd out real passages. The links still reach users through each hit's source_url metadata.
SKIPPED_HEADINGS = {"sources and further reading"}
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # "<article_id>#<n>", unique and stable
    text: str
    metadata: dict  # only str/int values (what vector databases accept)


def split_sections(body: str) -> list[tuple[str | None, str]]:
    """Return [(heading or None, section_text), ...] in reading order."""
    sections: list[tuple[str | None, list[str]]] = [(None, [])]
    for line in body.split("\n"):
        heading = _HEADING.match(line)
        if heading:
            sections.append((heading.group(1), []))
        else:
            sections[-1][1].append(line)
    return [(h, "\n".join(lines).strip()) for h, lines in sections if "\n".join(lines).strip()]


def _hard_split(text: str, limit: int) -> list[str]:
    """Last resort for a single 'sentence' longer than the limit: cut at spaces."""
    pieces, current = [], ""
    for word in text.split(" "):
        if current and len(current) + 1 + len(word) > limit:
            pieces.append(current)
            current = word
        else:
            current = f"{current} {word}" if current else word
        while len(current) > limit:  # one giant word (e.g. a long URL)
            pieces.append(current[:limit])
            current = current[limit:]
    if current:
        pieces.append(current)
    return pieces


def _split_long_paragraph(paragraph: str, limit: int) -> list[str]:
    pieces, current = [], ""
    for sentence in _SENTENCE_END.split(paragraph):
        for part in ([sentence] if len(sentence) <= limit else _hard_split(sentence, limit)):
            if current and len(current) + 1 + len(part) > limit:
                pieces.append(current)
                current = part
            else:
                current = f"{current} {part}" if current else part
    if current:
        pieces.append(current)
    return pieces


def _tail(text: str, overlap: int) -> str:
    """The last ~`overlap` characters of text, starting at a word boundary."""
    if overlap <= 0 or len(text) <= overlap:
        return "" if overlap <= 0 else text
    tail = text[-overlap:]
    space = tail.find(" ")
    return tail[space + 1:] if space != -1 else tail


def pack_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Pack paragraphs into pieces of at most `chunk_size` characters."""
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        units.extend([paragraph] if len(paragraph) <= chunk_size else _split_long_paragraph(paragraph, chunk_size))

    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}" if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        chunks.append(current)
        tail = _tail(current, overlap)
        current = f"{tail}\n\n{unit}" if tail and len(tail) + 2 + len(unit) <= chunk_size else unit
    if current:
        chunks.append(current)
    return chunks


def chunk_article(article: Article, chunk_size: int = 800, overlap: int = 100) -> list[Chunk]:
    if overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[Chunk] = []
    for heading, section_text in split_sections(article.body):
        if heading and heading.strip().lower() in SKIPPED_HEADINGS:
            continue
        label = f"{article.title} > {heading}" if heading else article.title
        for piece in pack_text(section_text, chunk_size, overlap):
            index = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{article.article_id}#{index}",
                    text=f"{label}\n\n{piece}",
                    metadata={
                        "article_id": article.article_id,
                        "title": article.title,
                        "category": article.category,
                        "source_name": article.source_name,
                        "source_url": article.source_url,
                        "chunk_index": index,
                    },
                )
            )
    return chunks
