"""The single door to the LLM.

Every call in this project goes through this module, so usage, cost and the
budget guard can never be skipped by accident. Only the OpenAI-compatible Chat
Completions API is used, which is what keeps the project provider-agnostic:
pointing LLM_BASE_URL at Gemini, Groq, OpenRouter or a local Ollama is enough.
"""

from __future__ import annotations

import json
import logging
import random
import time
from collections.abc import Callable, Generator, Sequence
from datetime import UTC, datetime
from functools import cache
from typing import Any

from openai import (
    APIConnectionError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel, ValidationError

from study_assistant.config import REFERENCE_MODEL, get_price, get_settings
from study_assistant.prompts import render_prompt
from study_assistant.schemas import Usage

logger = logging.getLogger(__name__)

Message = dict[str, str]

MAX_ATTEMPTS = 3

# Only transient failures are worth retrying. A malformed request fails again
# just as fast, so retrying it would only waste time and tokens.
RETRYABLE_ERRORS = (
    RateLimitError,
    APITimeoutError,
    APIConnectionError,
    InternalServerError,
)

# Reasoning models run a hidden thinking pass before answering. They reject
# `temperature` and take `max_completion_tokens` instead of `max_tokens`.
REASONING_MODEL_PREFIXES = ("gpt-5", "o1", "o3", "o4")
# The hidden thinking is billed as output and comes out of the same cap as the
# visible reply. A caller's max_tokens is meant for the reply, so reasoning
# models get this much extra; without it a 150-token cap can be spent on
# thinking alone and the reply comes back empty.
REASONING_HEADROOM_TOKENS = 1000
# Short thinking is enough for grading, summarising and grounded answers, and
# it is what keeps a reasoning model's hidden tokens (and cost) small.
REASONING_EFFORT = "low"

# Parameters the OpenAI API accepts but some compatible providers reject. When
# one is refused we drop it and carry on: estimated usage or a schema that
# lives only in the prompt are both recoverable, a hard failure is not.
OPTIONAL_PARAMS = ("stream_options", "response_format", "reasoning_effort")
_REJECTED_PARAMS: dict[str, set[str]] = {}
_WARNED_UNPRICED: set[str] = set()


class BudgetExceededError(RuntimeError):
    """Raised instead of spending past BUDGET_LIMIT_USD."""


class StructuredOutputError(RuntimeError):
    """The model failed twice to produce JSON matching the schema."""


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #


@cache
def get_client() -> OpenAI:
    """One client per process, configured entirely from .env."""
    settings = get_settings()
    if not settings.llm_api_key.get_secret_value():
        raise RuntimeError("LLM_API_KEY is not set. Copy .env.example to .env and add your key.")
    return OpenAI(
        api_key=settings.llm_api_key.get_secret_value(),
        base_url=settings.llm_base_url,
        timeout=60.0,
        # The SDK can retry on its own, but then each attempt is invisible to
        # us. We do our own backoff below so every try can be logged.
        max_retries=0,
    )


def is_reasoning_model(model: str) -> bool:
    """Whether `model` rejects temperature and renames the output cap."""
    return model.startswith(REASONING_MODEL_PREFIXES)


# --------------------------------------------------------------------------- #
# Tokens, cost and the usage log
# --------------------------------------------------------------------------- #


def estimate_tokens(text: str) -> int:
    """Rough token count at about 4 characters per token.

    This is an approximation, not a tokenizer. It is accurate enough for
    trimming chat history and for filling in usage when a provider does not
    report it, and it costs nothing to compute.
    """
    return max(1, len(text) // 4)


def cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimated USD for one call. Unknown models cost 0.0 and warn once."""
    price = get_price(model)
    if price is None:
        if model not in _WARNED_UNPRICED:
            _WARNED_UNPRICED.add(model)
            logger.warning(
                "No price for %r, logging its cost as $0.00. Add it to "
                "MODEL_PRICES in config.py if it is a paid model.",
                model,
            )
        return 0.0
    return (prompt_tokens * price.input_per_m + completion_tokens * price.output_per_m) / 1_000_000


def reference_cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    """What the same call would have cost on the default paid model.

    Lets a free-tier run still show a number worth comparing.
    """
    return cost_usd(REFERENCE_MODEL, prompt_tokens, completion_tokens)


def log_usage(usage: Usage) -> None:
    """Append one line to data/usage_log.jsonl.

    One JSON object per line, so the file can grow forever and still be read a
    line at a time without parsing all of it as one document.
    """
    path = get_settings().usage_log_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(usage.model_dump_json() + "\n")


def total_spend_usd() -> float:
    """Sum of estimated cost across the whole usage log.

    Re-reads the file on every call. It holds at most a few thousand lines in
    this project, so simple beats clever here.
    """
    path = get_settings().usage_log_path
    if not path.is_file():
        return 0.0
    total = 0.0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                total += float(json.loads(line)["cost_usd"])
            except (ValueError, TypeError, KeyError):
                # A half-written final line must not break the whole app.
                logger.warning("Skipping an unreadable line in %s", path)
    return total


def check_budget() -> float:
    """Refuse to spend past the limit, warn when close. Returns spend so far."""
    settings = get_settings()
    spent = total_spend_usd()
    if spent >= settings.budget_limit_usd:
        raise BudgetExceededError(
            f"Estimated spend ${spent:.4f} has reached the "
            f"${settings.budget_limit_usd:.2f} limit. Raise BUDGET_LIMIT_USD in "
            ".env, or point LLM_BASE_URL at a free provider (Gemini, Groq, "
            "OpenRouter) or a local Ollama."
        )
    if spent >= settings.budget_warn_usd:
        logger.warning(
            "Estimated spend $%.4f is past the $%.2f warning line.",
            spent,
            settings.budget_warn_usd,
        )
    return spent


def _make_usage(
    raw: Any,
    *,
    model: str,
    feature: str,
    latency_ms: int,
    prompt_messages: Sequence[Message],
    completion_text: str,
) -> Usage:
    """Build a Usage row from the provider's usage block, or estimate one."""
    estimated = raw is None
    if raw is None:
        # Some OpenAI-compatible providers omit usage entirely. Estimating is
        # better than logging zeros, as long as the row says it was estimated.
        prompt_tokens = sum(estimate_tokens(m.get("content", "")) for m in prompt_messages)
        completion_tokens = estimate_tokens(completion_text)
    else:
        prompt_tokens = int(getattr(raw, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(raw, "completion_tokens", 0) or 0)
    return Usage(
        timestamp=datetime.now(UTC),
        feature=feature,
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
        cost_usd=cost_usd(model, prompt_tokens, completion_tokens),
        estimated=estimated,
    )


# --------------------------------------------------------------------------- #
# Calling the API
# --------------------------------------------------------------------------- #


def _with_retries(call: Callable[[], Any], *, feature: str) -> Any:
    """Retry transient failures with exponential backoff and jitter.

    The jitter matters: without it, several retries line up and hit the rate
    limit together, so the backoff buys nothing.
    """
    delay = 1.0
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return call()
        except RETRYABLE_ERRORS as exc:
            if attempt == MAX_ATTEMPTS:
                logger.error(
                    "%s failed after %d attempts: %s", feature, attempt, type(exc).__name__
                )
                raise
            sleep_for = delay + random.uniform(0, 0.5)
            logger.warning(
                "%s: %s, retrying in %.1fs (attempt %d of %d)",
                feature,
                type(exc).__name__,
                sleep_for,
                attempt,
                MAX_ATTEMPTS,
            )
            time.sleep(sleep_for)
            delay *= 2
    raise AssertionError("unreachable: the loop either returns or raises")


def _build_params(
    *,
    model: str,
    messages: Sequence[Message],
    temperature: float | None,
    max_tokens: int,
    **extra: Any,
) -> dict[str, Any]:
    """Assemble create() kwargs, leaving out whatever this model would reject."""
    params: dict[str, Any] = {"model": model, "messages": list(messages)}
    if is_reasoning_model(model):
        params["max_completion_tokens"] = max_tokens + REASONING_HEADROOM_TOKENS
        params["reasoning_effort"] = REASONING_EFFORT
    else:
        params["max_tokens"] = max_tokens
        if temperature is not None:
            params["temperature"] = temperature
    params.update(extra)
    return params


def _create(params: dict[str, Any], *, feature: str) -> Any:
    """create() with retries, dropping optional params the provider refuses."""
    model = str(params["model"])
    for key in _REJECTED_PARAMS.get(model, set()):
        params.pop(key, None)

    def call() -> Any:
        return get_client().chat.completions.create(**params)

    try:
        return _with_retries(call, feature=feature)
    except BadRequestError as exc:
        refused = [key for key in OPTIONAL_PARAMS if key in params and key in str(exc)]
        if not refused:
            raise
        for key in refused:
            params.pop(key)
            _REJECTED_PARAMS.setdefault(model, set()).add(key)
        logger.warning("%s refused %s; retrying without it.", model, ", ".join(refused))
        return _with_retries(call, feature=feature)


def chat(
    messages: Sequence[Message],
    *,
    feature: str,
    model: str | None = None,
    temperature: float | None = 0.3,
    max_tokens: int = 800,
) -> tuple[str, Usage]:
    """One non-streaming chat call. Returns the reply and what it cost."""
    model = model or get_settings().llm_model
    check_budget()
    params = _build_params(
        model=model, messages=messages, temperature=temperature, max_tokens=max_tokens
    )
    started = time.perf_counter()
    response = _create(params, feature=feature)
    latency_ms = int((time.perf_counter() - started) * 1000)

    text = (response.choices[0].message.content or "").strip()
    usage = _make_usage(
        getattr(response, "usage", None),
        model=model,
        feature=feature,
        latency_ms=latency_ms,
        prompt_messages=messages,
        completion_text=text,
    )
    log_usage(usage)
    return text, usage


def stream_chat(
    messages: Sequence[Message],
    *,
    feature: str,
    model: str | None = None,
    temperature: float | None = 0.3,
    max_tokens: int = 800,
) -> Generator[str, None, Usage]:
    """Stream a reply piece by piece.

    Yields text as it arrives; the Usage is the generator's *return* value.
    Streamlit's st.write_stream discards that return value, which is fine:
    usage is also appended to the log, and the sidebar totals read the log.

    The budget check and the request both happen before this returns, so a
    budget or auth failure surfaces immediately rather than mid-stream.
    """
    model = model or get_settings().llm_model
    check_budget()
    params = _build_params(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
        # Ask for a final usage block with the last chunk. Without this, a
        # streamed call reports no tokens at all.
        stream_options={"include_usage": True},
    )
    started = time.perf_counter()
    # Retries wrap only the request. Once chunks start arriving a retry would
    # repeat text the user has already seen, so failures mid-stream propagate.
    stream = _create(params, feature=feature)
    return _consume_stream(
        stream,
        model=model,
        feature=feature,
        started=started,
        prompt_messages=messages,
    )


def _consume_stream(
    stream: Any,
    *,
    model: str,
    feature: str,
    started: float,
    prompt_messages: Sequence[Message],
) -> Generator[str, None, Usage]:
    """Yield text pieces from a stream, then log and return its Usage."""
    pieces: list[str] = []
    raw_usage: Any = None
    for chunk in stream:
        if getattr(chunk, "usage", None):
            raw_usage = chunk.usage
        for choice in chunk.choices or []:
            piece = getattr(choice.delta, "content", None)
            if piece:
                pieces.append(piece)
                yield piece

    latency_ms = int((time.perf_counter() - started) * 1000)
    usage = _make_usage(
        raw_usage,
        model=model,
        feature=feature,
        latency_ms=latency_ms,
        prompt_messages=prompt_messages,
        completion_text="".join(pieces),
    )
    log_usage(usage)
    return usage


# --------------------------------------------------------------------------- #
# Structured output
# --------------------------------------------------------------------------- #


def _strip_code_fence(text: str) -> str:
    """Unwrap a markdown fence, which models add even when told not to."""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def generate_structured[T: BaseModel](
    schema: type[T],
    *,
    feature: str,
    system: str,
    user: str,
    model: str | None = None,
    temperature: float | None = 0.2,
    max_tokens: int = 1500,
) -> tuple[T, Usage]:
    """Ask for JSON that validates against `schema`, retrying once on failure.

    Portable across providers because it does not rely on any one vendor's
    schema feature: the schema goes in the prompt, JSON mode is requested when
    the provider supports it, and Pydantic has the final say. On a validation
    error the error text is sent back, because models fix their own JSON well
    when told exactly what was wrong.
    """
    model = model or get_settings().llm_model
    schema_text = json.dumps(schema.model_json_schema(), indent=2)
    messages: list[Message] = [
        {
            "role": "system",
            "content": system + "\n\n" + render_prompt("json_output", schema=schema_text),
        },
        {"role": "user", "content": user},
    ]

    last_error = ""
    for attempt in (1, 2):
        check_budget()
        params = _build_params(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
        started = time.perf_counter()
        response = _create(params, feature=feature)
        latency_ms = int((time.perf_counter() - started) * 1000)

        text = (response.choices[0].message.content or "").strip()
        usage = _make_usage(
            getattr(response, "usage", None),
            model=model,
            feature=feature,
            latency_ms=latency_ms,
            prompt_messages=messages,
            completion_text=text,
        )
        log_usage(usage)

        try:
            return schema.model_validate_json(_strip_code_fence(text)), usage
        except ValidationError as exc:
            last_error = str(exc)
            logger.warning("%s: invalid JSON on attempt %d of 2", feature, attempt)
            if attempt == 2:
                break
            messages.append({"role": "assistant", "content": text})
            messages.append(
                {"role": "user", "content": render_prompt("json_retry", error=last_error)}
            )

    raise StructuredOutputError(
        f"{feature}: the model did not return valid {schema.__name__} JSON after "
        f"2 attempts. Last validation error:\n{last_error}"
    )
