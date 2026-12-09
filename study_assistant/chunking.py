"""Split pages into overlapping chunks small enough to embed whole.

Why chunks at all: the embedding model reads at most 256 tokens and silently
drops the rest, and one vector for a whole page would blur several topics
into one point. Small chunks give each topic its own vector.

Why overlap: a sentence cut in half at a chunk border would be findable from
neither half. Repeating the last ~35 tokens at the start of the next chunk
means every sentence appears whole in at least one chunk.
"""

from __future__ import annotations

import re

from study_assistant.config import get_settings
from study_assistant.schemas import Chunk, Page

# Same approximation as llm.estimate_tokens: about 4 characters per token for
# English. The embedding model counts WordPiece tokens, which is why the
# default chunk size (220) sits below its 256 limit: room for the difference.
CHARS_PER_TOKEN = 4

# A "word" plus the whitespace after it, so joining words back together keeps
# the original line and paragraph breaks.
_WORD = re.compile(r"\S+\s*")


def chunk_pages(
    pages: list[Page],
    *,
    size_tokens: int | None = None,
    overlap_tokens: int | None = None,
) -> list[Chunk]:
    """Chunk every page separately, numbering chunks across the whole document.

    A chunk never spans two pages, so every chunk has exactly one page number
    to cite.
    """
    settings = get_settings()
    size_tokens = size_tokens if size_tokens is not None else settings.chunk_size_tokens
    overlap_tokens = overlap_tokens if overlap_tokens is not None else settings.chunk_overlap_tokens

    chunks: list[Chunk] = []
    for page in pages:
        for text in split_text(
            page.text,
            size_chars=size_tokens * CHARS_PER_TOKEN,
            overlap_chars=overlap_tokens * CHARS_PER_TOKEN,
        ):
            chunks.append(
                Chunk(
                    doc_id=page.doc_id,
                    source=page.source,
                    page=page.page,
                    start_time=page.start_time,
                    chunk_index=len(chunks),
                    text=text,
                )
            )
    return chunks


def split_text(text: str, *, size_chars: int, overlap_chars: int) -> list[str]:
    """Sliding window over words: at most size_chars each, overlapping by ~overlap_chars.

    Cuts only between words. A sentence-aware splitter would produce tidier
    chunks; this simple version is the baseline to measure that idea against.
    """
    if overlap_chars >= size_chars:
        raise ValueError("overlap must be smaller than the chunk size")
    words = _words(text, size_chars)
    chunks: list[str] = []
    start = 0
    while start < len(words):
        # Grow the window until the next word would not fit.
        end, length = start, 0
        while end < len(words) and (end == start or length + len(words[end]) <= size_chars):
            length += len(words[end])
            end += 1
        chunks.append("".join(words[start:end]).strip())
        if end == len(words):
            break
        # Step back from the end by up to overlap_chars for the next start,
        # but always move forward by at least one word so the loop ends.
        back, overlap = end, 0
        while back - 1 > start and overlap + len(words[back - 1]) <= overlap_chars:
            back -= 1
            overlap += len(words[back])
        start = back
    return [chunk for chunk in chunks if chunk]


def _words(text: str, size_chars: int) -> list[str]:
    """Words with trailing whitespace; any "word" longer than a chunk is cut up.

    Some PDFs extract with no spaces at all. Without this, a whole page would
    become one oversized "word", one oversized chunk, and a truncated vector.
    """
    words: list[str] = []
    for word in _WORD.findall(text):
        while len(word) > size_chars:
            words.append(word[:size_chars])
            word = word[size_chars:]
        words.append(word)
    return words
