"""UI tests for app.py, driven by Streamlit's AppTest.

These exist because one real bug got through unit tests: the per-call usage
line rendered during streaming and then vanished on the rerun that refreshes
the sidebar total. Nothing here touches the network: stream_chat is stubbed,
the embedding model is fake, and Chroma lives in a temp folder.
"""

from __future__ import annotations

import io
from collections.abc import Generator, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pypdf import PdfWriter
from streamlit.testing.v1 import AppTest

from study_assistant import generators, ingest, llm
from study_assistant.config import get_settings
from study_assistant.llm import StructuredOutputError
from study_assistant.rag import NOT_FOUND
from study_assistant.schemas import Flashcard, FlashcardSet, Quiz, QuizQuestion, Summary, Usage
from tests.conftest import FakeEmbeddingModel

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")

NOTES = (
    b"Photosynthesis turns light into chemical energy.\n\n"
    b"RuBisCO is the enzyme that fixes carbon dioxide in the Calvin cycle."
)


def _usage(prompt_tokens: int = 40, completion_tokens: int = 2) -> Usage:
    return Usage(
        timestamp=datetime.now(UTC),
        feature="chat",
        model="gpt-4o-mini",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=1234,
        cost_usd=0.000042,
    )


class StreamRecorder:
    """Stands in for llm.stream_chat and remembers what it was sent."""

    def __init__(self, pieces: Sequence[str] = ("Hello", " world [1].")) -> None:
        self.pieces = list(pieces)
        self.calls: list[list[dict[str, str]]] = []

    def __call__(
        self, messages: Sequence[dict[str, str]], **_kwargs: Any
    ) -> Generator[str, None, Usage]:
        self.calls.append(list(messages))

        def generate() -> Generator[str, None, Usage]:
            yield from self.pieces
            return _usage()

        return generate()


@pytest.fixture
def stream(monkeypatch: pytest.MonkeyPatch, fake_embedder: FakeEmbeddingModel) -> StreamRecorder:
    recorder = StreamRecorder()
    monkeypatch.setattr(llm, "stream_chat", recorder)
    return recorder


@pytest.fixture
def app(stream: StreamRecorder) -> AppTest:
    """app.py with the LLM and the embedding model stubbed out.

    AppTest re-executes the script on every run in this same process, so the
    patches on the study_assistant modules are what the script sees.
    """
    return AppTest.from_file(APP_PATH, default_timeout=30)


def _upload(app_test: AppTest, name: str = "notes.txt", data: bytes = NOTES) -> AppTest:
    app_test.sidebar.file_uploader(key="upload").set_value((name, data, "text/plain")).run()
    return app_test


def _ready(app_test: AppTest) -> AppTest:
    """Started, with the notes uploaded and selected."""
    app_test.run()
    return _upload(app_test)


def _captions(app_test: AppTest) -> list[str]:
    return [c.value for message in app_test.chat_message for c in message.caption]


# --- starting up ------------------------------------------------------------ #


def test_the_app_starts_without_an_exception(app: AppTest) -> None:
    app.run()
    assert not app.exception
    assert app.title[0].value.endswith("AI Study Assistant")


def test_without_a_document_the_chat_is_disabled_and_explains_why(app: AppTest) -> None:
    app.run()
    assert app.chat_input[0].disabled is True
    assert any("in the sidebar" in c.value for c in app.caption)  # the how-it-works cards
    assert app.button(key="sample_main").label == "Try the sample notes"


def test_the_welcome_screen_button_loads_the_sample(app: AppTest) -> None:
    """It hands off to the sidebar: the document picker is drawn before it."""
    app.run()
    app.button(key="sample_main").click().run()
    assert not app.exception
    assert any("photosynthesis_notes.pdf" in s.value for s in app.sidebar.success)
    assert app.chat_input[0].disabled is False
    assert not any(b.key == "sample_main" for b in app.button)  # welcome screen is gone


def test_the_expected_controls_are_present(app: AppTest) -> None:
    app.run()
    assert app.sidebar.slider("temperature").value == 0.3
    assert app.sidebar.slider("max_tokens").value == 600
    assert "ONLY the numbered context blocks" in app.sidebar.text_area("system_prompt").value


def test_temperature_slider_is_enabled_for_a_normal_model(app: AppTest) -> None:
    app.run()
    assert app.sidebar.slider("temperature").disabled is False


def test_temperature_slider_is_disabled_for_a_reasoning_model(
    app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slider that cannot reach the model would be lying to the user."""
    monkeypatch.setenv("LLM_MODEL", "gpt-5-nano")
    get_settings.cache_clear()
    app.run()
    assert app.sidebar.slider("temperature").disabled is True


# --- uploading ---------------------------------------------------------------- #


def test_uploading_notes_indexes_and_selects_them(app: AppTest) -> None:
    _ready(app)
    assert not app.exception
    assert any("Indexed notes.txt" in s.value for s in app.sidebar.success)
    assert app.sidebar.selectbox("doc_select").value is not None
    assert app.chat_input[0].disabled is False


def test_a_scanned_pdf_shows_a_friendly_error(app: AppTest) -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buffer = io.BytesIO()
    writer.write(buffer)

    app.run()
    _upload(app, "scan.pdf", buffer.getvalue())
    assert not app.exception
    assert any("no selectable text" in e.value for e in app.sidebar.error)
    assert app.chat_input[0].disabled is True


def test_removing_the_document_returns_to_the_empty_state(app: AppTest) -> None:
    _ready(app)
    app.sidebar.button("remove_doc").click().run()
    assert not app.exception
    assert app.chat_input[0].disabled is True


# --- YouTube ----------------------------------------------------------------- #

VIDEO_LINK = "https://youtu.be/dQw4w9WgXcQ"
CAPTIONS = [
    ingest.Snippet("Photosynthesis turns light into chemical energy.", 0.0),
    ingest.Snippet("RuBisCO is the enzyme that fixes carbon dioxide.", 125.0),
]


def _add_video(app_test: AppTest) -> AppTest:
    app_test.sidebar.text_input(key="video_url").set_value(VIDEO_LINK)
    app_test.sidebar.button(key="fetch_video").click().run()
    return app_test


def test_a_youtube_link_is_indexed_in_time_windows(
    app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ingest, "fetch_transcript", lambda _video_id: CAPTIONS)
    app.run()
    _add_video(app)

    assert not app.exception
    assert any("2 time windows" in s.value for s in app.sidebar.success)
    assert app.chat_input[0].disabled is False


def test_an_answer_from_a_video_cites_the_timestamp(
    app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ingest, "fetch_transcript", lambda _video_id: CAPTIONS)
    app.run()
    _add_video(app)
    app.chat_input[0].set_value("Which enzyme fixes carbon dioxide?").run()

    answer_text = " ".join(m.value for m in app.chat_message[1].markdown)
    assert "[2:05]" in answer_text  # the stub always cites block [1], the RuBisCO window


def test_a_blocked_video_explains_and_the_pasted_transcript_works(
    app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    def blocked(_video_id: str) -> list[ingest.Snippet]:
        raise ingest.IngestError(f"YouTube blocked the transcript request. {ingest.PASTE_HINT}")

    monkeypatch.setattr(ingest, "fetch_transcript", blocked)
    app.run()
    _add_video(app)
    assert any("blocked" in e.value for e in app.sidebar.error)
    assert app.chat_input[0].disabled is True

    app.sidebar.text_area(key="pasted_transcript").set_value(
        "0:00\nPhotosynthesis turns light into energy.\n2:05\nRuBisCO fixes carbon dioxide."
    )
    app.sidebar.button(key="use_transcript").click().run()

    assert not app.exception
    assert any("Indexed https://www.youtube.com/watch" in s.value for s in app.sidebar.success)
    assert app.chat_input[0].disabled is False


def test_buttons_without_input_ask_for_it(app: AppTest) -> None:
    app.run()
    app.sidebar.button(key="fetch_video").click().run()
    app.sidebar.button(key="use_transcript").click().run()
    assert not app.exception
    assert any("Paste the transcript text first" in w.value for w in app.sidebar.warning)


# --- asking ----------------------------------------------------------------- #


def test_an_answer_shows_page_citations_usage_and_sources(app: AppTest) -> None:
    _ready(app)
    app.chat_input[0].set_value("Which enzyme fixes carbon dioxide?").run()

    assert not app.exception
    assert [m.name for m in app.chat_message] == ["user", "assistant"]
    answer_text = " ".join(m.value for m in app.chat_message[1].markdown)
    assert "Hello world [p. 1]." in answer_text

    captions = _captions(app)
    assert len(captions) == 1
    assert "40 in + 2 out tokens" in captions[0]
    assert "$0.00004" in captions[0]

    assert app.chat_message[1].expander[0].label == "Sources (1)"


def test_the_model_receives_numbered_context_blocks(app: AppTest, stream: StreamRecorder) -> None:
    _ready(app)
    app.chat_input[0].set_value("Which enzyme fixes carbon dioxide?").run()
    sent = stream.calls[0]
    assert sent[0]["role"] == "system"
    assert "[1] (p. 1)" in sent[-1]["content"]
    assert "RuBisCO" in sent[-1]["content"]


def test_every_answer_keeps_its_own_usage_line(app: AppTest) -> None:
    """The regression test: this line used to disappear on the rerun."""
    _ready(app)
    app.chat_input[0].set_value("carbon dioxide enzyme?").run()
    app.chat_input[0].set_value("light energy?").run()

    assert not app.exception
    assert len(app.chat_message) == 4
    assert len(_captions(app)) == 2


def test_follow_up_questions_carry_the_earlier_turns(app: AppTest, stream: StreamRecorder) -> None:
    _ready(app)
    app.chat_input[0].set_value("carbon dioxide enzyme?").run()
    app.chat_input[0].set_value("and light energy?").run()
    roles = [m["role"] for m in stream.calls[1]]
    assert roles == ["system", "user", "assistant", "user"]
    # History holds the page-referenced answer, not stale block numbers.
    assert stream.calls[1][2]["content"] == "Hello world [p. 1]."


def test_estimated_usage_is_labelled_as_such(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    def estimated_stream(*_args: Any, **_kwargs: Any) -> Generator[str, None, Usage]:
        def generate() -> Generator[str, None, Usage]:
            yield "hi"
            usage = _usage()
            usage.estimated = True
            return usage

        return generate()

    monkeypatch.setattr(llm, "stream_chat", estimated_stream)
    _ready(app)
    app.chat_input[0].set_value("carbon dioxide?").run()

    assert "estimated" in _captions(app)[0]


def test_an_unrelated_question_is_answered_not_found_without_a_call(
    app: AppTest, stream: StreamRecorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MIN_SIMILARITY", "0.99")
    get_settings.cache_clear()
    _ready(app)
    app.chat_input[0].set_value("Who won the 2018 World Cup?").run()

    assert not app.exception
    assert stream.calls == []
    assert NOT_FOUND in app.chat_message[1].markdown[0].value
    assert "the model was not called, $0" in _captions(app)[0]


def test_a_budget_failure_is_shown_and_the_question_is_not_kept(
    app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused call must leave the chat ready to retry, not half-finished."""

    def refuse(*_args: Any, **_kwargs: Any) -> Generator[str, None, Usage]:
        raise llm.BudgetExceededError("Estimated spend $2.0000 has reached the $2.00 limit.")

    monkeypatch.setattr(llm, "stream_chat", refuse)
    _ready(app)
    app.chat_input[0].set_value("carbon dioxide?").run()

    assert not app.exception
    assert any("reached the $2.00 limit" in e.value for e in app.error)
    assert app.session_state["messages"] == []


def test_clear_chat_empties_the_history(app: AppTest) -> None:
    _ready(app)
    app.chat_input[0].set_value("carbon dioxide?").run()
    assert len(app.chat_message) == 2

    app.sidebar.button("clear_chat").click().run()
    assert len(app.chat_message) == 0


def test_old_turns_are_trimmed_and_the_user_is_told(
    app: AppTest, stream: StreamRecorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a 200-token budget, two ~150-token questions no longer fit together."""
    monkeypatch.setenv("HISTORY_TOKEN_BUDGET", "200")
    get_settings.cache_clear()
    long_question = "carbon dioxide " * 40
    _ready(app)
    for _ in range(3):
        app.chat_input[0].set_value(long_question).run()

    assert not app.exception
    assert [m["role"] for m in stream.calls[1]] == ["system", "user", "assistant", "user"]
    # Third call: the first turn was left out, only the second is sent.
    assert [m["role"] for m in stream.calls[2]] == ["system", "user", "assistant", "user"]
    assert any("2 older messages were left out" in c for c in _captions(app))


# --- summary, flashcards, quiz ----------------------------------------------- #


def _study_usage(feature: str) -> Usage:
    usage = _usage(prompt_tokens=900, completion_tokens=300)
    usage.feature = feature
    return usage


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Stub the three generators and count how often each is called."""
    calls = {"summary": 0, "flashcards": 0, "quiz": 0}

    def summarize(_doc_id: str, **_kwargs: Any) -> tuple[Summary, list[Usage]]:
        calls["summary"] += 1
        summary = Summary(short="Plants turn light into sugar.", detailed="## Light\n- (p. 1)")
        return summary, [_study_usage("summary-map"), _study_usage("summary")]

    def make_flashcards(_doc_id: str, count: int = 10, **_kwargs: Any) -> Any:
        calls["flashcards"] += 1
        cards = [Flashcard(front=f"Card {i}", back="Back", location="p. 1") for i in range(count)]
        return FlashcardSet(cards=cards), _study_usage("flashcards")

    def make_quiz(_doc_id: str, count: int = 5, **_kwargs: Any) -> Any:
        calls["quiz"] += 1
        question = QuizQuestion(
            question="Which enzyme fixes carbon dioxide?",
            options=["Amylase", "RuBisCO", "Lipase", "Pepsin"],
            answer_index=1,
            explanation="The notes name RuBisCO.",
            location="p. 1",
        )
        return Quiz(questions=[question] * count), _study_usage("quiz")

    monkeypatch.setattr(generators, "summarize", summarize)
    monkeypatch.setattr(generators, "make_flashcards", make_flashcards)
    monkeypatch.setattr(generators, "make_quiz", make_quiz)
    return calls


def _all_captions(app_test: AppTest) -> list[str]:
    return [c.value for c in app_test.caption]


def test_generator_tabs_explain_themselves_without_a_document(app: AppTest) -> None:
    app.run()
    assert [t.label for t in app.tabs] == [
        ":material/forum: Chat",
        ":material/summarize: Summary",
        ":material/style: Flashcards",
        ":material/quiz: Quiz",
    ]
    for tab in app.tabs[1:]:
        assert tab.info[0].value == "Upload a document first."


def test_a_summary_shows_both_versions_and_the_combined_usage(
    app: AppTest, study: dict[str, int]
) -> None:
    _ready(app)
    app.button(key="make_summary").click().run()

    assert not app.exception
    summary_tab = app.tabs[1]
    text = " ".join(m.value for m in summary_tab.markdown)
    assert "Plants turn light into sugar." in text
    assert "##### Light" in text  # the model's "## Light", moved under "Study sheet"
    # Map and reduce calls are added up into one line: 2 x 900 in, 2 x 300 out.
    assert any("1800 in + 600 out tokens" in c.value for c in summary_tab.caption)
    assert app.button(key="make_summary").label == "Summarise again"


def test_a_summary_survives_other_clicks_without_a_second_call(
    app: AppTest, study: dict[str, int]
) -> None:
    _ready(app)
    app.button(key="make_summary").click().run()
    app.chat_input[0].set_value("carbon dioxide?").run()

    assert study["summary"] == 1
    assert any("Plants turn light" in m.value for m in app.tabs[1].markdown)


def test_flashcards_follow_the_slider(app: AppTest, study: dict[str, int]) -> None:
    _ready(app)
    app.slider(key="card_count").set_value(6).run()
    app.button(key="make_flashcards").click().run()

    assert not app.exception
    cards_tab = app.tabs[2]
    # Two columns, so the tree lists the left column's cards before the right's.
    fronts = sorted(m.value for m in cards_tab.markdown if m.value.startswith("**Card"))
    assert fronts == [f"**Card {i}**" for i in range(6)]
    # The answer stays hidden until the student opens it.
    assert [e.label for e in cards_tab.expander] == ["Show answer"] * 6
    assert cards_tab.expander[0].markdown[0].value == "Back"


def test_a_quiz_answer_is_marked_right_or_wrong(app: AppTest, study: dict[str, int]) -> None:
    _ready(app)
    app.slider(key="quiz_count").set_value(3).run()
    app.button(key="make_quiz").click().run()
    quiz_tab = app.tabs[3]
    assert len(quiz_tab.radio) == 3

    quiz_tab.radio[0].set_value("RuBisCO")
    quiz_tab.radio[1].set_value("Lipase")
    app.run()

    assert not app.exception
    quiz_tab = app.tabs[3]
    assert quiz_tab.success[0].value.startswith("Correct. The notes name RuBisCO.")
    assert "it is **RuBisCO**" in quiz_tab.error[0].value
    assert len(quiz_tab.success) + len(quiz_tab.error) == 2  # the 3rd is unanswered
    assert "Score: 1 of 2 so far · 1 to go" in str(quiz_tab.get("progress")[0].proto)


def test_malformed_output_twice_shows_a_friendly_error(
    app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise StructuredOutputError("quiz: the model did not return valid Quiz JSON")

    monkeypatch.setattr(generators, "make_quiz", broken)
    _ready(app)
    app.button(key="make_quiz").click().run()

    assert not app.exception
    assert any("malformed quiz twice" in e.value for e in app.tabs[3].error)
    assert app.button(key="make_quiz").label == "Make a quiz"


def test_a_budget_refusal_on_a_generator_is_shown(
    app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise llm.BudgetExceededError("Estimated spend $2.0000 has reached the $2.00 limit.")

    monkeypatch.setattr(generators, "make_flashcards", refuse)
    _ready(app)
    app.button(key="make_flashcards").click().run()

    assert not app.exception
    assert any("reached the $2.00 limit" in e.value for e in app.tabs[2].error)


# --- usage panel ------------------------------------------------------------- #


def _log_call(feature: str, *, model: str = "gpt-4o-mini", minutes_ago: int = 0) -> None:
    llm.log_usage(
        Usage(
            timestamp=datetime.now(UTC) - timedelta(minutes=minutes_ago),
            feature=feature,
            model=model,
            prompt_tokens=1000,
            completion_tokens=100,
            latency_ms=900,
            cost_usd=llm.cost_usd(model, 1000, 100),
        )
    )


def _metric(app_test: AppTest, label: str) -> Any:
    return next(m for m in app_test.sidebar.metric if m.label == label)


def test_the_usage_panel_starts_empty(app: AppTest) -> None:
    app.run()
    assert _metric(app, "This session").value == "$0.0000"
    assert _metric(app, "All time").value == "$0.0000"
    assert any("No LLM calls yet" in c.value for c in app.sidebar.caption)


def test_this_session_counts_only_calls_since_the_app_opened(app: AppTest) -> None:
    _log_call("chat", minutes_ago=60)  # yesterday's work
    app.run()
    _log_call("quiz")
    app.run()

    assert not app.exception
    assert _metric(app, "This session").value == "$0.0002"
    assert _metric(app, "This session").delta == "1 call"
    assert _metric(app, "All time").value == "$0.0004"
    by_feature = app.sidebar.dataframe[0].value
    assert sorted(by_feature["feature"]) == ["chat", "quiz"]
    assert len(app.sidebar.dataframe[1].value) == 2  # latest calls


def test_free_model_calls_show_what_they_would_cost_on_a_paid_model(app: AppTest) -> None:
    _log_call("chat", model="llama-3.1-8b-instant")
    app.run()
    assert any(
        "1 call ran on a free or unpriced model" in c.value and "$0.0002" in c.value
        for c in app.sidebar.caption
    )


# --- public demo mode -------------------------------------------------------- #


def test_the_sample_notes_button_loads_the_sample_pdf(app: AppTest) -> None:
    app.run()
    app.sidebar.button(key="sample").click().run()
    assert not app.exception
    assert any("photosynthesis_notes.pdf" in s.value for s in app.sidebar.success)
    assert app.chat_input[0].disabled is False


def test_a_public_demo_hides_other_visitors_documents(
    app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    from study_assistant import rag
    from study_assistant.schemas import Page

    rag.index_pages([Page(doc_id="someone-else", source="private.txt", page=1, text="secret")])
    monkeypatch.setenv("PUBLIC_DEMO", "true")
    get_settings.cache_clear()

    app.run()
    assert app.chat_input[0].disabled is True  # the other visitor's file is not listed
    _upload(app)
    assert app.sidebar.selectbox("doc_select").options == ["notes.txt"]

    app.sidebar.button("remove_doc").click().run()
    assert app.chat_input[0].disabled is True
    # Hidden for this visitor, but still there for whoever else added it.
    from study_assistant import vector_store

    assert vector_store.has_document("someone-else")


def test_public_demo_set_as_a_streamlit_secret_is_honoured(
    app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Streamlit Cloud: `PUBLIC_DEMO = true` is a TOML boolean, not text."""
    from study_assistant import rag
    from study_assistant.schemas import Page

    rag.index_pages([Page(doc_id="someone-else", source="private.txt", page=1, text="secret")])
    monkeypatch.delenv("PUBLIC_DEMO")  # set by conftest, so restored after the test
    # On the Cloud nothing reads settings before app.py does; indexing above did.
    get_settings.cache_clear()
    app.secrets["PUBLIC_DEMO"] = True

    app.run()
    assert not app.exception
    assert get_settings().public_demo is True
    assert app.chat_input[0].disabled is True  # the other visitor's file is not listed
