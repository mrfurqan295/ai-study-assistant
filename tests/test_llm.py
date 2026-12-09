"""Tests for llm.py: cost maths, the usage log, retries and JSON validation.

Every test runs against LlmStub, so nothing here touches the network.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime

import httpx
import pytest
from openai import APITimeoutError, BadRequestError
from pydantic import BaseModel

from study_assistant import llm
from study_assistant.config import get_settings
from study_assistant.schemas import Usage
from tests.conftest import LlmStub


class _Note(BaseModel):
    """Tiny schema used to exercise structured output."""

    title: str
    pages: int


def _timeout_error() -> APITimeoutError:
    return APITimeoutError(request=httpx.Request("POST", "https://example.invalid/v1/x"))


def _bad_request(message: str) -> BadRequestError:
    request = httpx.Request("POST", "https://example.invalid/v1/x")
    return BadRequestError(message, response=httpx.Response(400, request=request), body=None)


def _seed_spend(amount_usd: float) -> None:
    """Put a row in the usage log so the budget guard has something to read."""
    llm.log_usage(
        Usage(
            timestamp=datetime.now(UTC),
            feature="seed",
            model="gpt-4o-mini",
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=0,
            cost_usd=amount_usd,
        )
    )


def _log_rows() -> list[dict[str, object]]:
    path = get_settings().usage_log_path
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8").strip()
    return [json.loads(line) for line in text.splitlines() if line.strip()]


# --------------------------------------------------------------------------- #
# Tokens and cost
# --------------------------------------------------------------------------- #


def test_estimate_tokens_is_about_four_characters_each() -> None:
    assert llm.estimate_tokens("a" * 400) == 100
    # Never zero, so an empty string cannot hide a call from the log.
    assert llm.estimate_tokens("") == 1


def test_cost_uses_the_price_table() -> None:
    # 1M input at $0.15 plus 1M output at $0.60.
    assert llm.cost_usd("gpt-4o-mini", 1_000_000, 1_000_000) == pytest.approx(0.75)
    # A realistic RAG question: about 2,000 in and 300 out.
    assert llm.cost_usd("gpt-4o-mini", 2_000, 300) == pytest.approx(0.00048)


def test_unknown_model_costs_zero_and_warns_only_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="study_assistant.llm"):
        assert llm.cost_usd("mystery-model", 1_000, 1_000) == 0.0
        assert llm.cost_usd("mystery-model", 1_000, 1_000) == 0.0
    assert caplog.text.count("No price for") == 1


def test_reference_cost_prices_a_free_run_against_the_paid_model() -> None:
    assert llm.reference_cost_usd(2_000, 300) == pytest.approx(0.00048)


# --------------------------------------------------------------------------- #
# Model quirks
# --------------------------------------------------------------------------- #


def test_reasoning_model_detection() -> None:
    assert llm.is_reasoning_model("gpt-5-nano")
    assert llm.is_reasoning_model("o3-mini")
    assert not llm.is_reasoning_model("gpt-4o-mini")


def test_params_for_a_normal_model_include_temperature() -> None:
    params = llm._build_params(model="gpt-4o-mini", messages=[], temperature=0.7, max_tokens=500)
    assert params["temperature"] == 0.7
    assert params["max_tokens"] == 500
    assert "max_completion_tokens" not in params


def test_params_for_a_reasoning_model_drop_temperature() -> None:
    """gpt-5-nano rejects temperature and renames the output cap."""
    params = llm._build_params(model="gpt-5-nano", messages=[], temperature=0.7, max_tokens=500)
    assert "temperature" not in params
    assert "max_tokens" not in params
    assert params["max_completion_tokens"] == 500 + llm.REASONING_HEADROOM_TOKENS
    assert params["reasoning_effort"] == "low"


# --------------------------------------------------------------------------- #
# chat()
# --------------------------------------------------------------------------- #


def test_chat_returns_text_and_logs_one_usage_row(stub: LlmStub) -> None:
    stub.queue(stub.reply("  Paris.  ", prompt_tokens=120, completion_tokens=5))

    text, usage = llm.chat([{"role": "user", "content": "Capital of France?"}], feature="chat")

    assert text == "Paris."
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (120, 5, 125)
    assert usage.estimated is False
    assert usage.cost_usd == pytest.approx((120 * 0.15 + 5 * 0.60) / 1_000_000)

    rows = _log_rows()
    assert len(rows) == 1
    assert rows[0]["feature"] == "chat"
    assert rows[0]["model"] == "gpt-4o-mini"


def test_missing_usage_is_estimated_and_marked(stub: LlmStub) -> None:
    """Some OpenAI-compatible providers omit usage. We estimate, and say so."""
    stub.queue(stub.reply("x" * 40, with_usage=False))

    _text, usage = llm.chat([{"role": "user", "content": "y" * 400}], feature="chat")

    assert usage.estimated is True
    assert usage.prompt_tokens == 100
    assert usage.completion_tokens == 10


def test_max_tokens_is_always_sent(stub: LlmStub) -> None:
    """An unbounded reply is the easiest way to burn the budget by accident."""
    stub.queue(stub.reply("ok"))
    llm.chat([{"role": "user", "content": "hi"}], feature="chat")
    assert stub.calls[0]["max_tokens"] > 0


# --------------------------------------------------------------------------- #
# Usage log and budget guard
# --------------------------------------------------------------------------- #


def test_total_spend_sums_the_log_and_survives_a_corrupt_line(stub: LlmStub) -> None:
    stub.queue(stub.reply("a"), stub.reply("b"))
    llm.chat([{"role": "user", "content": "1"}], feature="chat")
    llm.chat([{"role": "user", "content": "2"}], feature="summary")

    # Simulate a process killed halfway through writing the last line.
    with get_settings().usage_log_path.open("a", encoding="utf-8") as handle:
        handle.write('{"cost_usd": not-json\n')

    assert llm.total_spend_usd() == pytest.approx(2 * llm.cost_usd("gpt-4o-mini", 100, 20))


def test_total_spend_is_zero_before_any_call() -> None:
    assert llm.total_spend_usd() == 0.0


def test_budget_guard_blocks_calls_past_the_limit(stub: LlmStub) -> None:
    _seed_spend(2.5)
    stub.queue(stub.reply("this must never be sent"))

    with pytest.raises(llm.BudgetExceededError, match=r"\$2\.00 limit"):
        llm.chat([{"role": "user", "content": "hi"}], feature="chat")

    assert stub.calls == []


def test_budget_guard_warns_before_the_limit(caplog: pytest.LogCaptureFixture) -> None:
    _seed_spend(1.75)
    with caplog.at_level(logging.WARNING, logger="study_assistant.llm"):
        spent = llm.check_budget()
    assert spent == pytest.approx(1.75)
    assert "warning line" in caplog.text


def test_missing_api_key_gives_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "")
    get_settings.cache_clear()
    llm.get_client.cache_clear()
    with pytest.raises(RuntimeError, match="LLM_API_KEY is not set"):
        llm.get_client()


# --------------------------------------------------------------------------- #
# Retries
# --------------------------------------------------------------------------- #


def test_transient_failure_is_retried(stub: LlmStub) -> None:
    stub.queue(_timeout_error(), stub.reply("second try"))

    text, _usage = llm.chat([{"role": "user", "content": "hi"}], feature="chat")

    assert text == "second try"
    assert len(stub.calls) == 2


def test_retries_give_up_after_max_attempts(stub: LlmStub) -> None:
    stub.queue(_timeout_error(), _timeout_error(), _timeout_error())

    with pytest.raises(APITimeoutError):
        llm.chat([{"role": "user", "content": "hi"}], feature="chat")

    assert len(stub.calls) == llm.MAX_ATTEMPTS


# --------------------------------------------------------------------------- #
# Streaming
# --------------------------------------------------------------------------- #


def test_stream_chat_yields_pieces_and_logs_usage(stub: LlmStub) -> None:
    stub.queue(stub.stream(["Par", "is", "."], prompt_tokens=90, completion_tokens=3))

    pieces = list(llm.stream_chat([{"role": "user", "content": "Capital?"}], feature="chat"))

    assert "".join(pieces) == "Paris."
    assert stub.calls[0]["stream"] is True
    # Without include_usage, a streamed call reports no tokens at all.
    assert stub.calls[0]["stream_options"] == {"include_usage": True}
    assert _log_rows()[0]["completion_tokens"] == 3


def test_stream_chat_checks_the_budget_before_sending(stub: LlmStub) -> None:
    """The error must arrive at call time, not halfway through the answer."""
    _seed_spend(2.5)
    with pytest.raises(llm.BudgetExceededError):
        llm.stream_chat([{"role": "user", "content": "hi"}], feature="chat")
    assert stub.calls == []


# --------------------------------------------------------------------------- #
# Structured output
# --------------------------------------------------------------------------- #


def test_structured_output_validates_and_returns_the_model(stub: LlmStub) -> None:
    stub.queue(stub.reply('{"title": "Chapter 1", "pages": 12}'))

    note, usage = llm.generate_structured(
        _Note, feature="flashcards", system="You extract notes.", user="Chapter 1"
    )

    assert (note.title, note.pages) == ("Chapter 1", 12)
    assert usage.feature == "flashcards"


def test_the_schema_is_sent_in_the_prompt_as_well(stub: LlmStub) -> None:
    """Keeps structured output working on providers that have no JSON mode."""
    stub.queue(stub.reply('{"title": "T", "pages": 1}'))

    llm.generate_structured(_Note, feature="quiz", system="s", user="u")

    system_message = str(stub.calls[0]["messages"][0]["content"])
    assert "JSON Schema" in system_message
    assert '"pages"' in system_message
    assert stub.calls[0]["response_format"] == {"type": "json_object"}


def test_structured_output_retries_with_the_validation_error(stub: LlmStub) -> None:
    stub.queue(
        stub.reply('{"title": "Chapter 1"}'),  # "pages" missing
        stub.reply('{"title": "Chapter 1", "pages": 12}'),
    )

    note, _usage = llm.generate_structured(_Note, feature="flashcards", system="s", user="u")

    assert note.pages == 12
    assert len(stub.calls) == 2
    # The retry has to tell the model exactly what was wrong.
    retry_prompt = str(stub.calls[1]["messages"][-1]["content"])
    assert "did not validate" in retry_prompt
    assert "pages" in retry_prompt
    # Both attempts were billed, so both are in the log.
    assert len(_log_rows()) == 2


def test_structured_output_gives_up_after_two_attempts(stub: LlmStub) -> None:
    stub.queue(stub.reply("not json at all"), stub.reply("still not json"))

    with pytest.raises(llm.StructuredOutputError, match="_Note"):
        llm.generate_structured(_Note, feature="quiz", system="s", user="u")

    assert len(stub.calls) == 2


def test_structured_output_survives_a_markdown_fence(stub: LlmStub) -> None:
    """Models add code fences even when the prompt forbids them."""
    stub.queue(stub.reply('```json\n{"title": "T", "pages": 3}\n```'))

    note, _usage = llm.generate_structured(_Note, feature="quiz", system="s", user="u")

    assert note.title == "T"


def test_a_refused_optional_parameter_is_dropped_and_remembered(stub: LlmStub) -> None:
    """Providers without JSON mode must still work, not hard-fail."""
    stub.queue(
        _bad_request("Unrecognized request argument supplied: response_format"),
        stub.reply('{"title": "T", "pages": 1}'),
        stub.reply('{"title": "U", "pages": 2}'),
    )

    llm.generate_structured(_Note, feature="quiz", system="s", user="u")
    assert "response_format" in stub.calls[0]
    assert "response_format" not in stub.calls[1]

    # The same mistake must not be paid for twice.
    llm.generate_structured(_Note, feature="quiz", system="s", user="u")
    assert "response_format" not in stub.calls[2]


def test_a_provider_without_reasoning_effort_gets_it_dropped(stub: LlmStub) -> None:
    refused = _bad_request("Unrecognized request argument supplied: reasoning_effort")
    stub.queue(refused, stub.reply("ok"))

    text, _ = llm.chat([{"role": "user", "content": "hi"}], feature="t", model="gpt-5-nano")

    assert text == "ok"
    assert "reasoning_effort" in stub.calls[0]
    assert "reasoning_effort" not in stub.calls[1]
