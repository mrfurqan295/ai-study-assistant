"""Tests for YouTube transcripts and the paste fallback. No network: the
transcript API is replaced by a fake."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from youtube_transcript_api import (
    IpBlocked,
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
)

from study_assistant import ingest
from study_assistant.ingest import (
    IngestError,
    Snippet,
    load_pasted_transcript,
    load_youtube,
    parse_pasted_transcript,
    parse_video_id,
    transcript_to_pages,
)

VIDEO = "dQw4w9WgXcQ"


class FakeTranscriptApi:
    """Stands in for YouTubeTranscriptApi: returns snippets or raises."""

    result: Any = []

    def fetch(self, video_id: str, languages: Any = ("en",)) -> Any:
        if isinstance(self.result, Exception):
            raise self.result
        snippets = [SimpleNamespace(text=t, start=s, duration=2.0) for t, s in self.result]
        return SimpleNamespace(snippets=snippets)


@pytest.fixture
def youtube(monkeypatch: pytest.MonkeyPatch) -> type[FakeTranscriptApi]:
    monkeypatch.setattr(ingest, "YouTubeTranscriptApi", FakeTranscriptApi)
    FakeTranscriptApi.result = []
    return FakeTranscriptApi


# --- links ---------------------------------------------------------------- #


@pytest.mark.parametrize(
    "url",
    [
        f"https://www.youtube.com/watch?v={VIDEO}",
        f"https://www.youtube.com/watch?v={VIDEO}&t=42s&list=PL123",
        f"https://youtu.be/{VIDEO}?si=abc",
        f"youtube.com/shorts/{VIDEO}",
        f"https://m.youtube.com/watch?v={VIDEO}",
        f"https://www.youtube.com/embed/{VIDEO}",
        f"https://www.youtube.com/live/{VIDEO}?feature=share",
        f"  {VIDEO}  ",
    ],
)
def test_every_common_link_form_gives_the_video_id(url: str) -> None:
    assert parse_video_id(url) == VIDEO


@pytest.mark.parametrize(
    "url",
    ["", "https://vimeo.com/123456789", "https://www.youtube.com/@somechannel", "not a link"],
)
def test_other_links_are_refused(url: str) -> None:
    with pytest.raises(IngestError, match="does not look like a YouTube"):
        parse_video_id(url)


# --- time windows ------------------------------------------------------------ #


def test_captions_are_grouped_into_timestamped_windows() -> None:
    snippets = [Snippet("intro", 0.0), Snippet("more", 30.0), Snippet("next", 61.5)]
    pages = transcript_to_pages(snippets, doc_id="d", source="yt", window_seconds=60)

    assert [(p.page, p.start_time, p.text) for p in pages] == [
        (1, 0.0, "intro more"),
        (2, 61.5, "next"),
    ]
    assert pages[1].location == "1:01"


def test_sound_captions_and_line_breaks_are_cleaned() -> None:
    snippets = [Snippet("[Music]", 0.0), Snippet("light\nreactions", 3.0)]
    pages = transcript_to_pages(snippets, doc_id="d", source="yt")
    assert [(p.start_time, p.text) for p in pages] == [(3.0, "light reactions")]


def test_a_transcript_with_no_speech_is_refused() -> None:
    with pytest.raises(IngestError, match="no spoken text"):
        transcript_to_pages([Snippet("[Applause]", 0.0)], doc_id="d", source="yt")


# --- fetching ------------------------------------------------------------------ #


def test_a_video_becomes_pages_with_its_link_as_source(youtube: type[FakeTranscriptApi]) -> None:
    youtube.result = [("Plants make sugar.", 0.0), ("RuBisCO fixes CO2.", 75.0)]
    pages = load_youtube(f"https://youtu.be/{VIDEO}")

    assert [p.location for p in pages] == ["0:00", "1:15"]
    assert pages[0].source == f"https://www.youtube.com/watch?v={VIDEO}"
    # The same video always gets the same id, so it is not indexed twice.
    assert load_youtube(VIDEO)[0].doc_id == pages[0].doc_id


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (TranscriptsDisabled(VIDEO), "no English transcript"),
        (NoTranscriptFound(VIDEO, ["en"], None), "no English transcript"),
        (IpBlocked(VIDEO), "blocked the transcript request"),
        (VideoUnavailable(VIDEO), "unavailable"),
        (ConnectionError("offline"), "Could not get the transcript"),
    ],
)
def test_fetch_failures_become_friendly_messages(
    youtube: type[FakeTranscriptApi], error: Exception, message: str
) -> None:
    youtube.result = error
    with pytest.raises(IngestError, match=message):
        load_youtube(VIDEO)


def test_blocked_and_missing_transcripts_point_to_the_paste_fallback(
    youtube: type[FakeTranscriptApi],
) -> None:
    youtube.result = IpBlocked(VIDEO)
    with pytest.raises(IngestError, match="Paste the transcript instead"):
        load_youtube(VIDEO)


# --- the paste fallback --------------------------------------------------------- #

# What YouTube's "Show transcript" panel gives when copied: a timestamp line,
# sometimes a screen-reader line, then the caption.
PANEL_COPY = """0:00
0 seconds
Today: photosynthesis.
0:42
42 seconds
Chlorophyll absorbs red and blue light.
1:02:05
1 hour, 2 minutes, 5 seconds
The Calvin cycle builds sugar.
"""


def test_a_copied_transcript_panel_keeps_its_timestamps() -> None:
    snippets = parse_pasted_transcript(PANEL_COPY)
    assert snippets == [
        Snippet("Today: photosynthesis.", 0),
        Snippet("Chlorophyll absorbs red and blue light.", 42),
        Snippet("The Calvin cycle builds sugar.", 3725),
    ]


def test_one_line_timestamps_are_read_too() -> None:
    snippets = parse_pasted_transcript("0:05 Hello there\n1:10 Light reactions")
    assert snippets == [Snippet("Hello there", 5), Snippet("Light reactions", 70)]


def test_a_pasted_transcript_becomes_timestamped_pages() -> None:
    pages = load_pasted_transcript(PANEL_COPY, video=f"https://youtu.be/{VIDEO}")
    assert [p.location for p in pages] == ["0:00", "1:02:05"]
    assert pages[0].source == f"https://www.youtube.com/watch?v={VIDEO}"


def test_text_without_timestamps_is_treated_like_notes() -> None:
    pages = load_pasted_transcript("Just a plain transcript with no times.")
    assert [(p.page, p.start_time, p.source) for p in pages] == [(1, None, "Pasted transcript")]


def test_an_empty_paste_is_refused() -> None:
    with pytest.raises(IngestError, match="empty"):
        load_pasted_transcript("   \n  ")
