"""Streamlit UI and nothing else.

Every decision about prompts, retrieval, cost or retries lives in
study_assistant/. This file only draws widgets and passes their values along.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import streamlit as st

from study_assistant import generators, ingest, llm, rag, usage, vector_store
from study_assistant.config import REFERENCE_MODEL, export_secrets_to_env, get_settings
from study_assistant.llm import (
    BudgetExceededError,
    StructuredOutputError,
    is_reasoning_model,
    total_spend_usd,
)
from study_assistant.prompts import load_prompt
from study_assistant.schemas import Answer, FlashcardSet, Page, Quiz, Summary, Usage

# Six pages of original notes, shipped with the app so anyone can try it.
SAMPLE_PDF = Path(__file__).parent / "evals" / "docs" / "photosynthesis_notes.pdf"

st.set_page_config(page_title="AI Study Assistant", page_icon="📚", layout="centered")

# On Streamlit Community Cloud the settings are secrets, not a .env file.
# Must run before the first get_settings(), which is cached for the process.
if st.secrets.load_if_toml_exists():
    export_secrets_to_env(st.secrets.to_dict())

try:
    settings = get_settings()
except Exception as exc:  # pragma: no cover - a UI guard, not logic
    st.error(f"Could not load settings. Copy .env.example to .env and fill it in.\n\n{exc}")
    st.stop()

st.session_state.setdefault("messages", [])
st.session_state.setdefault("active_doc", None)
st.session_state.setdefault("handled_uploads", set())
# Documents this visitor added; in PUBLIC_DEMO mode the only ones they see.
st.session_state.setdefault("my_docs", set())
# doc_id -> {"summary" | "flashcards" | "quiz": (result, Usage)}. Kept per
# document, so switching documents and back does not pay for them twice.
st.session_state.setdefault("study", {})
# The usage panel's "this session" counts calls logged after this moment.
st.session_state.setdefault("session_started", datetime.now(UTC))


def usage_line(usage: Usage) -> str:
    """One line of what a call cost, shown under every answer."""
    line = (
        f"{usage.prompt_tokens} in + {usage.completion_tokens} out tokens · "
        f"{usage.latency_ms} ms · ${usage.cost_usd:.5f}"
    )
    # Say so when the provider reported no usage and we had to guess.
    return (line + " · estimated") if usage.estimated else line


def show_sources(answer: Answer) -> None:
    """The cited passages, so the student can check the answer against the source."""
    if not answer.citations:
        return
    with st.expander(f"Sources ({len(answer.citations)})"):
        for citation in answer.citations:
            st.markdown(
                f"**[{citation.number}] {citation.chunk.location}** · "
                f"similarity {citation.similarity:.2f}"
            )
            st.text(citation.chunk.text)


def add_document(name: str, load: Callable[[], list[Page]]) -> None:
    """Read, chunk, embed and store a document, then select it.

    `load` is whichever ingest function fits: a file, a video or a paste.
    """
    try:
        with st.spinner(f"Reading {name}..."):
            pages = load()
        with st.spinner(f"Indexing {name}... The first one also loads the embedding model."):
            info = rag.index_pages(pages)
    except ingest.IngestError as exc:
        st.error(str(exc))
        return
    except Exception as exc:  # pragma: no cover - model download or disk failures
        st.error(f"Could not index {name}: {type(exc).__name__}: {exc}")
        return
    # Setting a widget's key before the widget is drawn selects that option.
    st.session_state.doc_select = info.doc_id
    st.session_state.my_docs.add(info.doc_id)
    if info.already_indexed:
        st.info(f"{info.source} was already indexed ({info.chunks} chunks).")
    else:
        unit = "time windows" if pages[0].start_time is not None else "pages"
        st.success(f"Indexed {info.source}: {info.pages} {unit}, {info.chunks} chunks.")


def run_generator(
    doc_id: str, kind: str, label: str, make: Callable[[], tuple[Any, Usage]]
) -> None:
    """Run one generator, keep its result for this document, refresh the sidebar."""
    try:
        with st.spinner(f"Writing your {label}..."):
            result, usage = make()
    except BudgetExceededError as exc:
        st.error(str(exc))
        return
    except StructuredOutputError as exc:
        st.error(
            f"The model sent back malformed {label} twice, so nothing was saved. "
            "Try again; asking for fewer items also helps."
        )
        with st.expander("Details"):
            st.code(str(exc), language=None)
        return
    except (generators.EmptyDocumentError, RuntimeError) as exc:
        # RuntimeError: get_client() when LLM_API_KEY is missing.
        st.error(str(exc))
        return
    except Exception as exc:  # pragma: no cover - provider and network failures
        st.error(f"The model call failed: {type(exc).__name__}: {exc}")
        return
    st.session_state.study.setdefault(doc_id, {})[kind] = (result, usage)
    # Same as after a chat answer: rerun so the sidebar total includes this call.
    st.rerun()


def summarize_once(doc_id: str) -> tuple[Summary, Usage]:
    """A summary and the combined cost of its map and reduce calls."""
    summary, usages = generators.summarize(doc_id)
    return summary, generators.total_usage(usages)


def show_summary(summary: Summary, usage: Usage) -> None:
    st.markdown("#### Short")
    st.markdown(summary.short)
    st.markdown("#### Detailed")
    st.markdown(summary.detailed)
    st.caption(usage_line(usage))


def show_flashcards(cards: FlashcardSet, usage: Usage) -> None:
    st.caption(f"{len(cards.cards)} cards. Open one to see its answer. · {usage_line(usage)}")
    for number, card in enumerate(cards.cards, start=1):
        with st.expander(f"{number}. {card.front}"):
            st.markdown(card.back)
            if card.location:
                st.caption(card.location)


def show_quiz(quiz: Quiz, usage: Usage) -> None:
    st.caption(f"{len(quiz.questions)} questions · {usage_line(usage)}")
    # A new quiz gets new widget keys, so old answers never stick to new questions.
    batch = int(usage.timestamp.timestamp() * 1000)
    for number, question in enumerate(quiz.questions, start=1):
        st.markdown(f"**{number}. {question.question}**")
        choice = st.radio(
            f"Answer to question {number}",
            question.options,
            index=None,
            key=f"quiz-{batch}-{number}",
            label_visibility="collapsed",
        )
        if choice is not None:
            where = f" ({question.location})" if question.location else ""
            if choice == question.answer:
                st.success(f"Correct. {question.explanation}{where}")
            else:
                st.error(f"Not quite: it is **{question.answer}**. {question.explanation}{where}")


def show_usage_panel() -> None:
    """Spend this session and overall, by feature, and the latest calls."""
    st.subheader("Usage")
    log = usage.load_usage()
    session = usage.totals([u for u in log if u.timestamp >= st.session_state.session_started])
    # The budget guard's own number, so the panel and the guard never disagree.
    spent = total_spend_usd()
    remaining = max(settings.budget_limit_usd - spent, 0.0)

    left, right = st.columns(2)
    left.metric(
        "This session",
        f"${session.cost_usd:.4f}",
        delta=f"{session.calls} calls",
        delta_color="off",
    )
    right.metric("All time", f"${spent:.4f}", delta=f"${remaining:.4f} left", delta_color="off")
    st.progress(min(spent / settings.budget_limit_usd, 1.0) if settings.budget_limit_usd else 0.0)
    st.caption(
        f"Warns at ${settings.budget_warn_usd:.2f}, refuses new calls at "
        f"${settings.budget_limit_usd:.2f}. Totals come from the usage log."
    )

    overall = usage.totals(log)
    if overall.unpriced_calls:
        # A free provider logs $0; this is what the same tokens cost on a paid model.
        st.caption(
            f"{overall.unpriced_calls} calls ran on a free or unpriced model. On "
            f"{REFERENCE_MODEL} all calls so far would cost ${overall.reference_cost_usd:.4f}."
        )
    if not log:
        st.caption("No LLM calls yet.")
        return
    with st.expander("By feature"):
        groups = usage.totals_by(log, key=lambda u: u.feature)
        st.dataframe(usage.table_rows(groups, "feature"), hide_index=True)
    with st.expander("Latest calls"):
        latest = [
            {
                "time": u.timestamp.astimezone().strftime("%H:%M:%S"),
                "feature": u.feature,
                "model": u.model,
                "in": u.prompt_tokens,
                "out": u.completion_tokens,
                "ms": u.latency_ms,
                "cost $": round(u.cost_usd, 5),
            }
            for u in reversed(log[-10:])
        ]
        st.dataframe(latest, hide_index=True)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.subheader("Your material")
    if st.button("Try the sample notes", key="sample", use_container_width=True):
        add_document(
            "the sample notes", lambda: ingest.load_file(SAMPLE_PDF.name, SAMPLE_PDF.read_bytes())
        )
    uploaded = st.file_uploader("Upload a PDF or notes", type=["pdf", "txt", "md"], key="upload")
    if uploaded is not None and uploaded.file_id not in st.session_state.handled_uploads:
        # Streamlit reruns this script on every click; index each upload once.
        st.session_state.handled_uploads.add(uploaded.file_id)
        add_document(uploaded.name, lambda: ingest.load_file(uploaded.name, uploaded.getvalue()))

    with st.expander("Or a YouTube video"):
        video = st.text_input(
            "Video link", key="video_url", placeholder="https://www.youtube.com/watch?v=..."
        )
        if st.button("Get transcript", key="fetch_video", use_container_width=True):
            if video.strip():
                add_document("the video", lambda: ingest.load_youtube(video))
            else:
                st.warning("Paste a YouTube link first.")
        st.caption(
            "YouTube often blocks transcript requests from cloud servers. If it does, "
            "open the video, click **Show transcript** under the description, copy it "
            "all and paste it here."
        )
        pasted = st.text_area("Transcript", key="pasted_transcript", height=120)
        if st.button("Use this transcript", key="use_transcript", use_container_width=True):
            if pasted.strip():
                add_document(
                    "the transcript", lambda: ingest.load_pasted_transcript(pasted, video=video)
                )
            else:
                st.warning("Paste the transcript text first.")

    documents = vector_store.list_documents()
    if settings.public_demo:
        # Shared index: never list another visitor's notes.
        documents = {d: name for d, name in documents.items() if d in st.session_state.my_docs}
    if st.session_state.get("doc_select") not in documents:
        st.session_state.pop("doc_select", None)
    doc_id: str | None = None
    if documents:
        doc_id = st.selectbox(
            "Study from",
            options=list(documents),
            format_func=lambda d: documents[d],
            key="doc_select",
        )
        if st.button("Remove this document", key="remove_doc", use_container_width=True):
            if settings.public_demo:
                # Another visitor may have added the same file; only hide it here.
                st.session_state.my_docs.discard(doc_id)
            else:
                vector_store.delete_document(doc_id)
            st.session_state.pop("doc_select", None)
            st.rerun()

    # A conversation belongs to one document; switching starts a fresh one.
    if doc_id != st.session_state.active_doc:
        st.session_state.active_doc = doc_id
        st.session_state.messages = []

    st.divider()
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

    with st.expander("Advanced: grounding prompt"):
        system_prompt = st.text_area(
            "System prompt",
            value=load_prompt("rag_system"),
            height=260,
            key="system_prompt",
            help="Edit to experiment. The default lives in study_assistant/prompts/.",
        )

    st.divider()
    show_usage_panel()

    st.divider()
    if st.button("Clear chat", use_container_width=True, key="clear_chat"):
        st.session_state.messages = []
        st.rerun()


# --------------------------------------------------------------------------- #
# Chat
# --------------------------------------------------------------------------- #


def ask(question: str, doc_id: str) -> None:
    """Answer one question from the document, streaming it into the chat."""
    # Earlier turns, as shown to the user (page references, not block numbers).
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        slot = st.empty()
        answer: Answer | None = None
        note: str | None = None
        error: str | None = None

        try:
            prepared = rag.prepare(question, doc_id, history=history, system_prompt=system_prompt)
            if not prepared.found:
                answer = rag.not_found_answer(prepared)
                note = (
                    f"Best match scored {prepared.best_similarity:.2f}, below "
                    f"MIN_SIMILARITY {settings.min_similarity:.2f}: the model was not called, $0."
                )
            else:
                # Driving the generator by hand rather than using st.write_stream,
                # because its return value is the Usage row we want to keep.
                stream = llm.stream_chat(
                    prepared.messages,
                    feature="chat",
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                pieces: list[str] = []
                usage: Usage | None = None
                while True:
                    try:
                        pieces.append(next(stream))
                        slot.markdown(rag.render_citations("".join(pieces), prepared.retrieved))
                    except StopIteration as stop:
                        usage = stop.value
                        break
                answer = rag.finalize("".join(pieces), prepared, usage)
                if prepared.history_dropped:
                    note = (
                        f"{prepared.history_dropped} older messages were left out to stay "
                        f"under HISTORY_TOKEN_BUDGET ({settings.history_token_budget} tokens)."
                    )
        except BudgetExceededError as exc:
            error = str(exc)
        except RuntimeError as exc:
            # Raised by get_client() when LLM_API_KEY is missing.
            error = str(exc)
        except Exception as exc:  # pragma: no cover - provider and network failures
            error = f"The model call failed: {type(exc).__name__}: {exc}"

        if error:
            slot.error(error)

    if error or answer is None:
        # Drop the question again so the next attempt starts from a clean turn.
        st.session_state.messages.pop()
        return
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer.display_text,
            "usage": answer.usage,
            "note": note,
            "answer": answer,
        }
    )
    # Rerun so the sidebar total includes the call that just happened. The
    # answer, its usage line and its sources survive because all three live
    # in history now.
    st.rerun()


st.title("📚 AI Study Assistant")
if doc_id is None:
    st.info("Upload a PDF, .txt or .md file, or add a YouTube video, in the sidebar to start.")
else:
    st.caption(
        f"Everything here comes only from **{documents[doc_id]}**, "
        "with the page or video timestamp each fact came from."
    )

chat_tab, summary_tab, cards_tab, quiz_tab = st.tabs(
    ["💬 Chat", "📝 Summary", "🃏 Flashcards", "❓ Quiz"]
)

with chat_tab:
    # Messages go in a container drawn above the input box, so a new answer
    # streams in above it rather than below it.
    conversation = st.container()
    with conversation:
        # History carries each answer's Usage and sources, so they stay
        # visible instead of disappearing on the next rerun.
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message.get("usage") is not None:
                    st.caption(usage_line(message["usage"]))
                if message.get("note"):
                    st.caption(message["note"])
                if message.get("answer") is not None:
                    show_sources(message["answer"])

    question = st.chat_input(
        "Ask about your material..." if doc_id else "Upload a document first",
        key="question",
        disabled=doc_id is None,
    )
    if question and doc_id:
        with conversation:
            ask(question, doc_id)


# --------------------------------------------------------------------------- #
# Summary, flashcards, quiz
# --------------------------------------------------------------------------- #

study = st.session_state.study.get(doc_id, {}) if doc_id else {}

with summary_tab:
    if doc_id is None:
        st.info("Upload a document first.")
    else:
        st.caption(
            "A short overview and a detailed study sheet with page references. Long "
            "documents are summarised part by part first, then combined (map-reduce)."
        )
        label = "Summarise again" if "summary" in study else "Summarise"
        if st.button(label, key="make_summary", type="primary"):
            run_generator(doc_id, "summary", "summary", lambda: summarize_once(doc_id))
        if "summary" in study:
            show_summary(*study["summary"])

with cards_tab:
    if doc_id is None:
        st.info("Upload a document first.")
    else:
        card_count = st.slider("Number of cards", 5, 20, 10, key="card_count")
        label = "New flashcards" if "flashcards" in study else "Make flashcards"
        if st.button(label, key="make_flashcards", type="primary"):
            run_generator(
                doc_id,
                "flashcards",
                "flashcards",
                lambda: generators.make_flashcards(doc_id, card_count),
            )
        if "flashcards" in study:
            show_flashcards(*study["flashcards"])

with quiz_tab:
    if doc_id is None:
        st.info("Upload a document first.")
    else:
        question_count = st.slider("Number of questions", 3, 10, 5, key="quiz_count")
        label = "New quiz" if "quiz" in study else "Make a quiz"
        if st.button(label, key="make_quiz", type="primary"):
            run_generator(
                doc_id, "quiz", "quiz", lambda: generators.make_quiz(doc_id, question_count)
            )
        if "quiz" in study:
            show_quiz(*study["quiz"])
