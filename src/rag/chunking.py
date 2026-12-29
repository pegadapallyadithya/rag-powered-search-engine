"""STEP 2 - Text Preprocessing and Intelligent Chunking.

Input : PageText list from Step 1 (document name, page number, raw text).
Output: Chunk list ready for Step 3 embeddings. Every chunk keeps its
        document name, page number and a unique deterministic chunk ID.

What this step does, in order:
1. clean_text()  - remove PDF extraction noise (extra spaces, blank lines,
                   control characters, broken hyphenation) WITHOUT removing
                   meaningful words, numbers or punctuation.
2. Split cleaned page text into meaningful chunks. LangChain's
   RecursiveCharacterTextSplitter tries paragraph -> line -> sentence ->
   word boundaries first, so chunks break at natural places, not mid-word.
3. Drop empty chunks and exact duplicates (same document + page + text),
   e.g. repeated headers/footers extracted on one page.
4. Attach metadata to every chunk so answers can cite the exact page.

Chunk size / overlap are configurable (Settings / .env / UI sliders).
Default 900 / 150 characters: ~one paragraph of context per chunk, with
150 characters repeated into the next chunk so an idea split across a
boundary is still searchable from both sides. The old 200/50 was too
small - answers lost their surrounding context.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass

from .document_loader import PageText

DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 150

# Control characters except tab/newline; zero-width and BOM characters.
_UNWANTED = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200d\ufeff]")
# Word broken across lines by PDF hyphenation: "docu-\nment" -> "document".
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")


def clean_text(text: str) -> str:
    """Clean extracted PDF text, preserving meaningful content.

    - Unicode-normalise (NFKC) so ligatures/odd spaces become normal text.
    - Remove control / zero-width characters (extraction junk).
    - Join words hyphen-split across lines.
    - Collapse runs of spaces/tabs to one space; trim each line.
    - Collapse 3+ blank lines to one paragraph break (\n\n kept, because
      the splitter uses paragraph breaks as its first boundary).
    Words, numbers, punctuation and paragraph structure are kept.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = _UNWANTED.sub("", text)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


@dataclass(frozen=True)
class Chunk:
    """One chunk, ready for embedding in Step 3."""

    chunk_id: str    # unique + deterministic: re-processing replaces, not duplicates
    text: str        # cleaned chunk text
    source: str      # PDF filename, e.g. "company_policy_2.pdf"
    page: int        # 1-based page number this chunk came from
    chunk_index: int  # position of this chunk inside its page

    @property
    def char_count(self) -> int:
        return len(self.text)

    def metadata(self) -> dict:
        """Metadata stored beside the embedding in ChromaDB (Step 4)."""
        return {"source": self.source, "page": self.page,
                "chunk_index": self.chunk_index}

    def to_dict(self) -> dict:
        return {"chunk_id": self.chunk_id, "document": self.source,
                "page": self.page, "chunk_index": self.chunk_index,
                "text": self.text}


def _split(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split at natural boundaries (paragraph, line, sentence, word).

    Uses LangChain when installed; the fallback keeps tests/demo runnable
    without heavy dependencies and still respects size + overlap.
    """
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        return [c.strip() for c in splitter.split_text(text) if c.strip()]
    except ImportError:
        step = max(1, chunk_size - chunk_overlap)
        pieces = []
        for start in range(0, len(text), step):
            piece = text[start:start + chunk_size].strip()
            if piece:
                pieces.append(piece)
            if start + chunk_size >= len(text):
                break
        return pieces


def chunk_pages(
    pages: list[PageText],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """Step 1 pages -> cleaned, de-duplicated, metadata-rich chunks.

    Pages are chunked one at a time (never merged across pages), so every
    chunk's page reference stays exact for citations.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

    chunks: list[Chunk] = []
    seen: set[tuple[str, int, str]] = set()  # (source, page, text hash)
    for page in pages:
        cleaned = clean_text(page.text)
        if not cleaned:
            continue  # empty page -> no chunks, never an empty chunk
        index = 0
        for piece in _split(cleaned, chunk_size, chunk_overlap):
            piece = piece.strip()
            if not piece:
                continue
            key = (page.source, page.page,
                   hashlib.sha1(piece.encode("utf-8")).hexdigest())
            if key in seen:
                continue  # exact duplicate on same page (repeated header etc.)
            seen.add(key)
            # Deterministic ID from identity + content: same input -> same ID,
            # so re-processing a file replaces its chunks in ChromaDB.
            digest = hashlib.sha1(
                f"{page.source}|{page.page}|{index}|{piece}".encode("utf-8")
            ).hexdigest()[:16]
            chunks.append(Chunk(
                chunk_id=f"{page.source}-p{page.page}-{index}-{digest}",
                text=piece,
                source=page.source,
                page=page.page,
                chunk_index=index,
            ))
            index += 1
    return chunks
