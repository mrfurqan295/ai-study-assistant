"""Turn an uploaded file into a list of Pages with page numbers.

Everything downstream - chunking, retrieval, citations - depends on each piece
of text knowing where it came from, so this module never returns text without
its page number attached.
"""

from __future__ import annotations

import hashlib
import io
import logging
import re
from pathlib import Path

from pypdf import PdfReader

from study_assistant.schemas import Page

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".md")

# A text file has no pages, so we cut it into pieces about the size of a
# printed page. A citation then says roughly where in the file to look, and the
# UI shows the exact source text anyway.
TEXT_PAGE_CHARS = 3000


class IngestError(ValueError):
    """A problem with the user's file. The message is written to be shown to them."""


def make_doc_id(data: bytes) -> str:
    """Content hash, so uploading the same file twice is recognised and not re-indexed."""
    return hashlib.sha256(data).hexdigest()[:16]


def load_file(filename: str, data: bytes) -> list[Page]:
    """Dispatch on the file extension. Raises IngestError for anything unusable."""
    extension = Path(filename).suffix.lower()
    if extension == ".pdf":
        return load_pdf(data, source=filename)
    if extension in (".txt", ".md"):
        return load_text(data, source=filename)
    supported = ", ".join(SUPPORTED_EXTENSIONS)
    raise IngestError(
        f"{extension or 'Files without an extension'} is not supported. Use {supported}."
    )


def load_pdf(data: bytes, *, source: str) -> list[Page]:
    """One Page per PDF page that has text. Blank pages are skipped."""
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise IngestError(f"{source} is password-protected. Remove the password and retry.")
        raw_pages = [page.extract_text() or "" for page in reader.pages]
    except IngestError:
        raise
    except Exception as exc:
        # pypdf raises many different errors on damaged files; to the user they
        # all mean the same thing.
        logger.warning("Could not parse %s: %s: %s", source, type(exc).__name__, exc)
        raise IngestError(f"{source} could not be read as a PDF. Is the file damaged?") from exc

    doc_id = make_doc_id(data)
    pages = [
        Page(doc_id=doc_id, source=source, page=number, text=text)
        for number, raw in enumerate(raw_pages, start=1)
        if (text := clean_text(raw))
    ]
    if not pages:
        # A scanned PDF is a stack of images: there is no text layer to read.
        raise IngestError(
            f"{source} has no selectable text. It is probably a scan or photos of pages; "
            "this app needs a PDF whose text you can select and copy."
        )
    logger.info("Loaded %s: %d of %d pages have text", source, len(pages), len(raw_pages))
    return pages


def load_text(data: bytes, *, source: str) -> list[Page]:
    """Split a .txt or .md file into page-sized pieces at paragraph breaks."""
    text = clean_text(_decode(data))
    if not text:
        raise IngestError(f"{source} is empty.")
    doc_id = make_doc_id(data)
    return [
        Page(doc_id=doc_id, source=source, page=number, text=piece)
        for number, piece in enumerate(split_into_pages(text, TEXT_PAGE_CHARS), start=1)
    ]


def _decode(data: bytes) -> str:
    """UTF-8 first (with or without BOM), then the usual Windows encoding."""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        logger.info("Not UTF-8; decoding as cp1252")
        return data.decode("cp1252", errors="replace")


def clean_text(text: str) -> str:
    """Normalise whitespace but keep paragraph breaks."""
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_into_pages(text: str, max_chars: int) -> list[str]:
    """Group paragraphs into pieces of at most ~max_chars.

    A single paragraph longer than max_chars becomes a piece of its own; the
    chunker cuts it down further.
    """
    pieces: list[str] = []
    current: list[str] = []
    size = 0
    for paragraph in text.split("\n\n"):
        if current and size + len(paragraph) > max_chars:
            pieces.append("\n\n".join(current))
            current, size = [], 0
        current.append(paragraph)
        size += len(paragraph) + 2
    if current:
        pieces.append("\n\n".join(current))
    return pieces
