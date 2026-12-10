"""Turn an uploaded file or a YouTube video into a list of Pages.

Everything downstream - chunking, retrieval, citations - depends on each piece
of text knowing where it came from, so this module never returns text without
its page number (or, for a video, its timestamp) attached.
"""

from __future__ import annotations

import hashlib
import io
import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple
from urllib.parse import parse_qs, urlparse

from pypdf import PdfReader
from youtube_transcript_api import (
    InvalidVideoId,
    NoTranscriptFound,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
    YouTubeTranscriptApi,
)

from study_assistant.schemas import Page

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".md")

# A text file has no pages, so we cut it into pieces about the size of a
# printed page. A citation then says roughly where in the file to look, and the
# UI shows the exact source text anyway.
TEXT_PAGE_CHARS = 3000

# A video has no pages either, so its transcript is cut into time windows that
# play the part of pages. A minute of speech is ~150 words, about one 220-token
# chunk, so each chunk gets its own timestamp. Shorter windows would make
# undersized chunks (a chunk never crosses a page); longer ones blur citations.
TRANSCRIPT_WINDOW_SECONDS = 60

# The embedding model was trained on English, so retrieval over a transcript in
# another language would be poor even though the LLM could read it.
TRANSCRIPT_LANGUAGES = ("en", "en-US", "en-GB")

PASTE_HINT = (
    "Paste the transcript instead: on YouTube, open the video's description, "
    "click Show transcript, select all of it and copy."
)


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


# --------------------------------------------------------------------------- #
# YouTube
# --------------------------------------------------------------------------- #

_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
# Captions for sounds rather than speech carry nothing worth retrieving.
_SOUND_CAPTION = re.compile(r"\[(?:music|applause|laughter|silence)\]", re.IGNORECASE)


class Snippet(NamedTuple):
    """One caption line of a transcript."""

    text: str
    start: float


def parse_video_id(url: str) -> str:
    """The 11-character video id from any common YouTube link, or a bare id."""
    url = url.strip()
    if _VIDEO_ID.match(url):
        return url
    parsed = urlparse(url if "://" in url else f"https://{url}")
    host = parsed.netloc.lower().removeprefix("www.").removeprefix("m.")
    parts = parsed.path.strip("/").split("/")
    candidate = ""
    if host == "youtu.be":
        candidate = parts[0]
    elif host.endswith("youtube.com"):
        if parsed.path == "/watch":
            candidate = parse_qs(parsed.query).get("v", [""])[0]
        elif len(parts) >= 2 and parts[0] in ("shorts", "embed", "live", "v"):
            candidate = parts[1]
    if _VIDEO_ID.match(candidate):
        return candidate
    raise IngestError("That does not look like a YouTube video link.")


def video_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def fetch_transcript(video_id: str) -> list[Snippet]:
    """Download a video's English transcript. Every failure becomes an IngestError."""
    try:
        fetched = YouTubeTranscriptApi().fetch(video_id, languages=TRANSCRIPT_LANGUAGES)
    except (TranscriptsDisabled, NoTranscriptFound) as exc:
        raise IngestError(f"This video has no English transcript. {PASTE_HINT}") from exc
    except RequestBlocked as exc:
        # YouTube refuses most requests from cloud servers (Streamlit
        # Community Cloud included), so on a deployed app this is the common case.
        raise IngestError(
            f"YouTube blocked the transcript request, which is common on cloud servers. "
            f"{PASTE_HINT}"
        ) from exc
    except (VideoUnavailable, InvalidVideoId) as exc:
        raise IngestError("That video is unavailable: private, deleted or mistyped.") from exc
    except Exception as exc:
        # Network errors and YouTube page changes: all the same to the user.
        logger.warning("Transcript fetch for %s failed: %s", video_id, type(exc).__name__)
        reason = type(exc).__name__
        raise IngestError(f"Could not get the transcript ({reason}). {PASTE_HINT}") from exc
    return [Snippet(text=s.text, start=s.start) for s in fetched.snippets]


def transcript_to_pages(
    snippets: Sequence[Snippet],
    *,
    doc_id: str,
    source: str,
    window_seconds: float = TRANSCRIPT_WINDOW_SECONDS,
) -> list[Page]:
    """Group caption lines into time windows; each window becomes one Page.

    A window's start_time is what a citation shows, e.g. [12:05].
    """
    pages: list[Page] = []
    lines: list[str] = []
    window_start = 0.0

    def close_window() -> None:
        if lines:
            pages.append(
                Page(
                    doc_id=doc_id,
                    source=source,
                    page=len(pages) + 1,
                    start_time=window_start,
                    text=" ".join(lines),
                )
            )
            lines.clear()

    for snippet in snippets:
        text = clean_text(_SOUND_CAPTION.sub("", snippet.text).replace("\n", " "))
        if not text:
            continue
        if lines and snippet.start - window_start >= window_seconds:
            close_window()
        if not lines:
            window_start = snippet.start
        lines.append(text)
    close_window()

    if not pages:
        raise IngestError("The transcript has no spoken text.")
    return pages


def load_youtube(url: str) -> list[Page]:
    """Fetch a video's transcript and cut it into timestamped pages."""
    video_id = parse_video_id(url)
    pages = transcript_to_pages(
        fetch_transcript(video_id),
        # Keyed on the video, so adding the same video twice is recognised.
        doc_id=make_doc_id(f"youtube:{video_id}".encode()),
        source=video_url(video_id),
    )
    logger.info("Loaded video %s: %d time windows", video_id, len(pages))
    return pages


# "1:05", "12:05" or "1:02:05", alone or in front of the caption text.
_TIMESTAMP = re.compile(r"^(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?:\s+(.*))?$")
# YouTube's transcript panel also copies screen-reader lines like "1 minute, 5 seconds".
_UNIT = r"\d+ (?:hours?|minutes?|seconds?)"
_SPOKEN_TIME = re.compile(rf"^{_UNIT}(?:, {_UNIT})*$")


def parse_pasted_transcript(text: str) -> list[Snippet]:
    """Caption lines from a transcript copied off YouTube's Show transcript panel.

    Returns an empty list when the text has no timestamps at all.
    """
    snippets: list[Snippet] = []
    start: float | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or _SPOKEN_TIME.match(line):
            continue
        if match := _TIMESTAMP.match(line):
            hours, minutes, seconds, rest = match.groups()
            start = int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds)
            if rest:
                snippets.append(Snippet(text=rest, start=start))
            continue
        snippets.append(Snippet(text=line, start=start or 0.0))
    return snippets if start is not None else []


def load_pasted_transcript(text: str, *, video: str = "") -> list[Page]:
    """The fallback when YouTube refuses: a transcript the student pasted.

    With timestamps it becomes time windows like a fetched transcript;
    without, it is treated like a notes file with page-sized pieces.
    """
    cleaned = clean_text(text)
    if not cleaned:
        raise IngestError("The pasted transcript is empty.")
    source = video_url(parse_video_id(video)) if video.strip() else "Pasted transcript"
    doc_id = make_doc_id(cleaned.encode())
    snippets = parse_pasted_transcript(cleaned)
    if snippets:
        return transcript_to_pages(snippets, doc_id=doc_id, source=source)
    return [
        Page(doc_id=doc_id, source=source, page=number, text=piece)
        for number, piece in enumerate(split_into_pages(cleaned, TEXT_PAGE_CHARS), start=1)
    ]
