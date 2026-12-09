"""Tests for splitting pages into overlapping, page-bounded chunks."""

from __future__ import annotations

import pytest

from evals.make_sample_pdf import OUT_PATH as SAMPLE_PDF
from study_assistant.chunking import CHARS_PER_TOKEN, chunk_pages, split_text
from study_assistant.ingest import load_file
from study_assistant.schemas import Page


def _page(text: str, number: int = 1) -> Page:
    return Page(doc_id="doc1", source="notes.txt", page=number, text=text)


def _numbered_words(count: int) -> str:
    return " ".join(f"w{i:04d}" for i in range(count))


def test_no_chunk_is_longer_than_the_limit() -> None:
    chunks = split_text(_numbered_words(1000), size_chars=200, overlap_chars=40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)


def test_neighbouring_chunks_overlap() -> None:
    """The overlap is what keeps a sentence on a border findable."""
    chunks = split_text(_numbered_words(300), size_chars=200, overlap_chars=40)
    for first, second in zip(chunks, chunks[1:], strict=False):
        last_word_of_first = first.split()[-1]
        assert last_word_of_first in second.split()[:8]


def test_every_word_lands_in_some_chunk() -> None:
    text = _numbered_words(777)
    chunks = split_text(text, size_chars=150, overlap_chars=30)
    seen = {word for chunk in chunks for word in chunk.split()}
    assert seen == set(text.split())


def test_without_overlap_the_chunks_rebuild_the_text_exactly() -> None:
    text = _numbered_words(250)
    chunks = split_text(text, size_chars=120, overlap_chars=0)
    assert " ".join(chunks) == text


def test_short_text_is_a_single_chunk() -> None:
    assert split_text("just a few words", size_chars=880, overlap_chars=140) == ["just a few words"]


def test_paragraph_breaks_inside_a_chunk_survive() -> None:
    assert split_text("one\n\ntwo", size_chars=100, overlap_chars=10) == ["one\n\ntwo"]


def test_a_word_longer_than_a_chunk_is_cut_rather_than_kept_whole() -> None:
    """A PDF extracted without spaces must not become one giant chunk."""
    chunks = split_text("x" * 1000, size_chars=200, overlap_chars=40)
    assert all(len(c) <= 200 for c in chunks)
    assert sum(len(c) for c in chunks) >= 1000


def test_overlap_must_be_smaller_than_the_chunk() -> None:
    with pytest.raises(ValueError, match="overlap"):
        split_text("text", size_chars=100, overlap_chars=100)


def test_chunks_never_span_pages_and_keep_their_page_number() -> None:
    pages = [_page(_numbered_words(400), 1), _page("page two words", 2)]
    chunks = chunk_pages(pages, size_tokens=50, overlap_tokens=10)
    assert chunks[-1].page == 2
    assert chunks[-1].text == "page two words"
    for chunk in chunks:
        assert chunk.text in pages[chunk.page - 1].text


def test_chunk_indexes_run_across_the_whole_document() -> None:
    pages = [_page(_numbered_words(200), 1), _page(_numbered_words(200), 2)]
    chunks = chunk_pages(pages, size_tokens=50, overlap_tokens=10)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert len({c.id for c in chunks}) == len(chunks)


def test_defaults_come_from_settings() -> None:
    """220 tokens x 4 characters: the size the embedding window allows."""
    chunks = chunk_pages([_page(_numbered_words(2000))])
    assert max(len(c.text) for c in chunks) <= 220 * CHARS_PER_TOKEN
    assert max(len(c.text) for c in chunks) > 200 * CHARS_PER_TOKEN


def test_sample_pdf_chunks_fit_the_embedding_window() -> None:
    pages = load_file("photosynthesis_notes.pdf", SAMPLE_PDF.read_bytes())
    chunks = chunk_pages(pages)
    assert {c.page for c in chunks} == {1, 2, 3, 4, 5, 6}
    assert all(len(c.text) <= 220 * CHARS_PER_TOKEN for c in chunks)
