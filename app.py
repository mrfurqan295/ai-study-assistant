"""Streamlit UI and nothing else.

Every decision about prompts, cost or retries lives in study_assistant/.
This file only draws widgets and passes their values along.
"""

from __future__ import annotations

import streamlit as st

from study_assistant.config import get_settings
from study_assistant.llm import (
    BudgetExceededError,
    is_reasoning_model,
    stream_chat,
    total_spend_usd,
)
from study_assistant.schemas import Usage

DEFAULT_SYSTEM_PROMPT = (
    "You are a concise study assistant. Answer clearly and briefly. "
    "If you are not sure of something, say so rather than guessing."
)

st.set_page_config(page_title="AI Study Assistant", page_icon="📚", layout="centered")

try:
    settings = get_settings()
except Exception as exc:  # pragma: no cover - a UI guard, not logic
    st.error(f"Could not load settings. Copy .env.example to .env and fill it in.\n\n{exc}")
    st.stop()


def usage_line(usage: Usage) -> str:
    """One line of what a call cost, shown under every answer."""
    line = (
        f"{usage.prompt_tokens} in + {usage.completion_tokens} out tokens · "
        f"{usage.latency_ms} ms · ${usage.cost_usd:.5f}"
    )
    # Say so when the provider reported no usage and we had to guess.
    return (line + " · estimated") if usage.estimated else line


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.subheader("Model")
    st.caption(f"`{settings.llm_model}` at `{settings.llm_base_url}`")

    reasoning = is_reasoning_model(settings.llm_model)
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.1,
        disabled=reasoning,
        key="temperature",
        help="Low is focused and repeatable, high is more varied.",
    )
    if reasoning:
        # Reasoning models reject the parameter outright, so the slider would lie.
        st.caption(f"`{settings.llm_model}` is a reasoning model: temperature is not sent.")

    max_tokens = st.slider(
        "Max reply tokens",
        min_value=100,
        max_value=2000,
        value=600,
        step=100,
        key="max_tokens",
        help="A hard cap on the answer. The cheapest protection the budget has.",
    )

    system_prompt = st.text_area(
        "System prompt",
        value=DEFAULT_SYSTEM_PROMPT,
        height=130,
        key="system_prompt",
    )

    st.divider()
    st.subheader("Budget")
    spent = total_spend_usd()
    remaining = max(settings.budget_limit_usd - spent, 0.0)
    st.metric("Estimated spend", f"${spent:.5f}", delta=f"${remaining:.5f} left")
    st.progress(min(spent / settings.budget_limit_usd, 1.0) if settings.budget_limit_usd else 0.0)
    st.caption(
        f"Warns at ${settings.budget_warn_usd:.2f}, refuses new calls at "
        f"${settings.budget_limit_usd:.2f}. Totals come from the usage log."
    )

    st.divider()
    if st.button("Clear chat", use_container_width=True, key="clear_chat"):
        st.session_state.messages = []
        st.rerun()


# --------------------------------------------------------------------------- #
# Chat
# --------------------------------------------------------------------------- #

st.title("📚 AI Study Assistant")
st.caption(
    "Day 1: plain chat, to prove the LLM plumbing works. Document upload, "
    "page citations, flashcards and quizzes come next."
)

if "messages" not in st.session_state:
    st.session_state.messages = []

# History carries each answer's Usage, so the cost of a call stays visible
# instead of disappearing on the next rerun.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("usage") is not None:
            st.caption(usage_line(message["usage"]))

if question := st.chat_input("Ask anything...", key="question"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # The system prompt is not stored in history. It is re-applied every turn,
    # so editing it in the sidebar takes effect on the very next message.
    payload = [
        {"role": "system", "content": system_prompt},
        *({"role": m["role"], "content": m["content"]} for m in st.session_state.messages),
    ]

    with st.chat_message("assistant"):
        slot = st.empty()
        pieces: list[str] = []
        usage: Usage | None = None
        error: str | None = None

        try:
            # Driving the generator by hand rather than using st.write_stream,
            # because its return value is the Usage row we want to keep.
            stream = stream_chat(
                payload,
                feature="chat",
                temperature=temperature,
                max_tokens=max_tokens,
            )
            while True:
                try:
                    pieces.append(next(stream))
                    slot.markdown("".join(pieces))
                except StopIteration as stop:
                    usage = stop.value
                    break
        except BudgetExceededError as exc:
            error = str(exc)
        except RuntimeError as exc:
            # Raised by get_client() when LLM_API_KEY is missing.
            error = str(exc)
        except Exception as exc:  # pragma: no cover - provider and network failures
            error = f"The model call failed: {type(exc).__name__}: {exc}"

        if error:
            slot.error(error)

    if error:
        # Drop the question again so the next attempt starts from a clean turn.
        st.session_state.messages.pop()
    else:
        st.session_state.messages.append(
            {"role": "assistant", "content": "".join(pieces), "usage": usage}
        )
        # Rerun so the sidebar total includes the call that just happened. The
        # answer and its usage line survive because both live in history now.
        st.rerun()
