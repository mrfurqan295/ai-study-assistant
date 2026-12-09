"""Tests for turning files into Pages with page numbers."""

from __future__ import annotations

import io

import pytest
from pypdf import PdfWriter

from evals.make_sample_pdf import OUT_PATH as SAMPLE_PDF
from evals.make_sample_pdf import build_pdf
from study_assistant.ingest import (
    IngestError,
    clean_text,
    load_file,
    load_pdf,
    load_text,
    make_doc_id,
    split_into_pages,
)
from study_assistant.schemas import format_location


def _blank_pdf(pages: int = 2) -> bytes:
    """A PDF with no text layer at all, like a scanned document."""
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=612, height=792)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_sample_pdf_gives_one_page_per_pdf_page_in_order() -> None:
    pages = load_file("photosynthesis_notes.pdf", SAMPLE_PDF.read_bytes())
    assert [p.page for p in pages] == [1, 2, 3, 4, 5, 6]
    assert "RuBisCO" in pages[3].text
    assert "Engelmann" in pages[1].text
    assert all(p.source == "photosynthesis_notes.pdf" for p in pages)
    assert len({p.doc_id for p in pages}) == 1


def test_blank_pages_are_skipped_but_keep_true_page_numbers() -> None:
    """A citation must say p. 3 for the third sheet, even if p. 2 is blank."""
    writer = PdfWriter(clone_from=io.BytesIO(build_pdf([[("p", "first")], [("p", "third")]])))
    writer.insert_blank_page(width=612, height=792, index=1)
    buffer = io.BytesIO()
    writer.write(buffer)

    pages = load_pdf(buffer.getvalue(), source="gaps.pdf")
    assert [p.page for p in pages] == [1, 3]
    assert "third" in pages[1].text


def test_a_pdf_without_any_text_explains_that_it_is_probably_a_scan() -> None:
    with pytest.raises(IngestError, match="no selectable text"):
        load_pdf(_blank_pdf(), source="scan.pdf")


def test_a_damaged_pdf_gives_a_friendly_error() -> None:
    with pytest.raises(IngestError, match="could not be read as a PDF"):
        load_pdf(b"%PDF-1.4 this is not really a pdf", source="broken.pdf")


def test_a_password_protected_pdf_is_refused_clearly() -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.encrypt(user_password="secret", algorithm="RC4-128")
    buffer = io.BytesIO()
    writer.write(buffer)
    with pytest.raises(IngestError, match="password-protected"):
        load_pdf(buffer.getvalue(), source="locked.pdf")


@pytest.mark.parametrize("name", ["slides.pptx", "photo.png", "README"])
def test_unsupported_files_are_refused(name: str) -> None:
    with pytest.raises(IngestError, match="not supported"):
        load_file(name, b"whatever")


def test_text_file_is_split_into_page_sized_pieces_at_paragraphs() -> None:
    paragraph = "word " * 200  # about 1,000 characters
    data = "\n\n".join(paragraph.strip() for _ in range(7)).encode()
    pages = load_text(data, source="notes.txt")
    assert len(pages) >= 3
    assert [p.page for p in pages] == list(range(1, len(pages) + 1))
    assert all(len(p.text) <= 3100 for p in pages)


def test_markdown_goes_through_the_text_loader() -> None:
    pages = load_file("notes.md", b"# Title\n\nSome notes.")
    assert pages[0].text == "# Title\n\nSome notes."


def test_utf8_bom_and_windows_encodings_both_decode() -> None:
    assert load_text("﻿café".encode(), source="a.txt")[0].text == "café"
    assert load_text("café".encode("cp1252"), source="b.txt")[0].text == "café"


def test_an_empty_text_file_is_refused() -> None:
    with pytest.raises(IngestError, match="empty"):
        load_text(b"  \n\n \t ", source="empty.txt")


def test_doc_id_depends_only_on_the_content() -> None:
    assert make_doc_id(b"same") == make_doc_id(b"same")
    assert make_doc_id(b"same") != make_doc_id(b"different")


def test_clean_text_keeps_paragraphs_and_drops_junk_whitespace() -> None:
    raw = "  line   one \r\nline two\n\n\n\n\nnext\x00 para  "
    assert clean_text(raw) == "line one\nline two\n\nnext para"


def test_split_into_pages_never_drops_text() -> None:
    text = "\n\n".join(f"paragraph {i} " * 30 for i in range(20))
    pieces = split_into_pages(text, 1000)
    assert "\n\n".join(pieces) == text


def test_locations_format_pages_and_timestamps() -> None:
    assert format_location(4) == "p. 4"
    assert format_location(2, start_time=125.7) == "2:05"
    assert format_location(9, start_time=3725) == "1:02:05"
