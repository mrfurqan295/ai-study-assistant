"""UI tests for app.py, driven by Streamlit's AppTest.

These exist because one real bug got through unit tests: the per-call usage
line rendered during streaming and then vanished on the rerun that refreshes
the sidebar total. Nothing here touches the network; stream_chat is stubbed.
"""

from __future__ import annotations

from collections.abc import Generator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from study_assistant import llm
from study_assistant.schemas import Usage

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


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


def _fake_stream(
    _messages: Sequence[dict[str, str]],
    *,
    feature: str = "chat",
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int = 600,
) -> Generator[str, None, Usage]:
    """Stand in for llm.stream_chat: two pieces, then a Usage row."""

    def generate() -> Generator[str, None, Usage]:
        yield "Hello"
        yield " world"
        return _usage()

    return generate()


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> AppTest:
    """app.py with the LLM stubbed out.

    app.py does `from study_assistant.llm import stream_chat`, and AppTest
    re-executes the script on every run, so patching the attribute here is
    picked up by that import.
    """
    monkeypatch.setattr(llm, "stream_chat", _fake_stream)
    return AppTest.from_file(APP_PATH, default_timeout=30)


def _captions(app_test: AppTest) -> list[str]:
    return [c.value for message in app_test.chat_message for c in message.caption]


def test_the_app_starts_without_an_exception(app: AppTest) -> None:
    app.run()
    assert not app.exception
    assert app.title[0].value.endswith("AI Study Assistant")


def test_the_expected_controls_are_present(app: AppTest) -> None:
    app.run()
    assert app.sidebar.slider("temperature").value == 0.3
    assert app.sidebar.slider("max_tokens").value == 600
    assert app.sidebar.text_area("system_prompt").value
    assert len(app.chat_input) == 1


def test_temperature_slider_is_enabled_for_a_normal_model(app: AppTest) -> None:
    app.run()
    assert app.sidebar.slider("temperature").disabled is False


def test_temperature_slider_is_disabled_for_a_reasoning_model(
    app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slider that cannot reach the model would be lying to the user."""
    from study_assistant.config import get_settings

    monkeypatch.setenv("LLM_MODEL", "gpt-5-nano")
    get_settings.cache_clear()
    app.run()
    assert app.sidebar.slider("temperature").disabled is True


def test_an_answer_shows_its_own_token_and_cost_line(app: AppTest) -> None:
    """The regression test: this line used to disappear on the rerun."""
    app.run()
    app.chat_input[0].set_value("hello?").run()

    assert not app.exception
    assert [m.name for m in app.chat_message] == ["user", "assistant"]
    assert "Hello world" in " ".join(m.value for m in app.chat_message[1].markdown)

    captions = _captions(app)
    assert len(captions) == 1
    assert "40 in + 2 out tokens" in captions[0]
    assert "$0.00004" in captions[0]


def test_every_answer_keeps_its_own_usage_line(app: AppTest) -> None:
    app.run()
    app.chat_input[0].set_value("first").run()
    app.chat_input[0].set_value("second").run()

    assert not app.exception
    assert len(app.chat_message) == 4
    assert len(_captions(app)) == 2


def test_estimated_usage_is_labelled_as_such(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    def estimated_stream(*_args: Any, **_kwargs: Any) -> Generator[str, None, Usage]:
        def generate() -> Generator[str, None, Usage]:
            yield "hi"
            usage = _usage()
            usage.estimated = True
            return usage

        return generate()

    monkeypatch.setattr(llm, "stream_chat", estimated_stream)
    app.run()
    app.chat_input[0].set_value("hello?").run()

    assert "estimated" in _captions(app)[0]


def test_a_budget_failure_is_shown_and_the_question_is_not_kept(
    app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused call must leave the chat ready to retry, not half-finished."""

    def refuse(*_args: Any, **_kwargs: Any) -> Generator[str, None, Usage]:
        raise llm.BudgetExceededError("Estimated spend $2.0000 has reached the $2.00 limit.")

    monkeypatch.setattr(llm, "stream_chat", refuse)
    app.run()
    app.chat_input[0].set_value("expensive question").run()

    assert not app.exception
    assert any("reached the $2.00 limit" in e.value for e in app.error)
    assert app.session_state["messages"] == []


def test_clear_chat_empties_the_history(app: AppTest) -> None:
    app.run()
    app.chat_input[0].set_value("hello?").run()
    assert len(app.chat_message) == 2

    app.sidebar.button("clear_chat").click().run()
    assert len(app.chat_message) == 0
