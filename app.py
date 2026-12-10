"""Streamlit UI and nothing else.

Every decision about prompts, retrieval, cost or retries lives in
study_assistant/. This file only draws widgets and passes their values along.
"""

from __future__ import annotations

import re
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
REPO_URL = "https://github.com/mrfurqan295/ai-study-assistant"

AVATARS = {"user": ":material/person:", "assistant": ":material/school:"}

# Shown to a first-time visitor before any document is loaded.
HOW_IT_WORKS = [
    (
        ":material/upload_file:",
        "Add your material",
        "A PDF, .txt or .md notes, or a YouTube link, in the sidebar.",
    ),
    (
        ":material/forum:",
        "Ask questions",
        "Every answer cites its page, like [p. 4]. Not in your notes? It says so.",
    ),
    (
        ":material/school:",
        "Study",
        "Turn the same material into a summary, flashcards and a quiz.",
    ),
]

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
# doc_id -> (pages, chunks, is_video), so the document card costs one lookup.
st.session_state.setdefault("doc_stats", {})


def request_sample() -> None:
    """The main-page sample button: ask the sidebar to load the sample notes.

    The sidebar selectbox is already drawn by the time the main page runs, and
    Streamlit forbids setting a drawn widget's value. A callback runs before
    the next rerun, so the sidebar handles the request on its way down.
    """
    st.session_state.sample_requested = True


def usage_line(usage: Usage) -> str:
    """One line of what a call cost, shown under every answer."""
    line = (
        f"{usage.prompt_tokens} in + {usage.completion_tokens} out tokens · "
        f"{usage.latency_ms} ms · ${usage.cost_usd:.5f}"
    )
    # Say so when the provider reported no usage and we had to guess.
    return (line + " · estimated") if usage.estimated else line


def plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def unwrap(text: str) -> str:
    """Join the line breaks PDF extraction leaves mid-sentence; keep blank-line breaks."""
    return re.sub(r"(?<!\n)\n(?!\n)", " ", text)


def demote_headings(markdown: str, levels: int = 3) -> str:
    """Push the model's headings down a few levels, under our own section title."""
    return re.sub(
        r"^(#{1,6})(?=\s)",
        lambda m: "#" * min(len(m.group(1)) + levels, 6),
        markdown,
        flags=re.MULTILINE,
    )


def show_sources(answer: Answer) -> None:
    """The cited passages, so the student can check the answer against the source."""
    if not answer.citations:
        return
    with st.expander(f"Sources ({len(answer.citations)})", icon=":material/menu_book:"):
        for citation in answer.citations:
            st.markdown(
                f"**[{citation.number}] {citation.chunk.location}** · "
                f"similarity {citation.similarity:.2f}"
            )
            st.text(unwrap(citation.chunk.text))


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


def document_stats(doc_id: str) -> tuple[int, int, bool]:
    """Pages (or one-minute windows), chunks, and whether it is a video."""
    stats = st.session_state.doc_stats
    if doc_id not in stats:
        chunks = vector_store.get_chunks(doc_id)
        is_video = any(c.start_time is not None for c in chunks)
        stats[doc_id] = (len({c.page for c in chunks}), len(chunks), is_video)
    return stats[doc_id]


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
    with st.container(border=True):
        st.markdown("#### :violet[:material/bolt:] In short")
        st.markdown(summary.short)
    st.markdown("#### :violet[:material/article:] Study sheet")
    # The model writes "## Topic" headings, which would outrank the title above.
    st.markdown(demote_headings(summary.detailed))
    st.caption(usage_line(usage))


def show_flashcards(cards: FlashcardSet, usage: Usage) -> None:
    st.caption(
        f"{len(cards.cards)} cards. Think of the answer first, then open it. · {usage_line(usage)}"
    )
    columns = st.columns(2)
    for number, card in enumerate(cards.cards, start=1):
        with columns[(number - 1) % 2].container(border=True):
            where = f" · {card.location}" if card.location else ""
            st.caption(f"Card {number}{where}")
            st.markdown(f"**{card.front}**")
            with st.expander("Show answer"):
                st.markdown(card.back)


def show_quiz(quiz: Quiz, usage: Usage) -> None:
    total = len(quiz.questions)
    st.caption(f"{total} questions · {usage_line(usage)}")
    # Filled in after the questions, once we know how many were answered.
    score_slot = st.empty()
    # A new quiz gets new widget keys, so old answers never stick to new questions.
    batch = int(usage.timestamp.timestamp() * 1000)
    answered = correct = 0
    for number, question in enumerate(quiz.questions, start=1):
        with st.container(border=True):
            st.caption(f"Question {number} of {total}")
            st.markdown(f"**{question.question}**")
            choice = st.radio(
                f"Answer to question {number}",
                question.options,
                index=None,
                key=f"quiz-{batch}-{number}",
                label_visibility="collapsed",
            )
            if choice is None:
                continue
            answered += 1
            where = f" ({question.location})" if question.location else ""
            if choice == question.answer:
                correct += 1
                st.success(f"Correct. {question.explanation}{where}", icon=":material/check:")
            else:
                st.error(
                    f"Not quite: it is **{question.answer}**. {question.explanation}{where}",
                    icon=":material/close:",
                )
    if answered == 0:
        status = "Pick an answer for each question; your score shows here."
    elif answered < total:
        status = f"Score: {correct} of {answered} so far · {total - answered} to go"
    else:
        status = f"Final score: {correct} of {total}"
    score_slot.progress(answered / total, text=status)


def show_usage_panel() -> None:
    """Spend this session and overall, by feature, and the latest calls."""
    st.subheader(":violet[:material/monitoring:] Usage", anchor=False)
    log = usage.load_usage()
    session = usage.totals([u for u in log if u.timestamp >= st.session_state.session_started])
    # The budget guard's own number, so the panel and the guard never disagree.
    spent = total_spend_usd()
    remaining = max(settings.budget_limit_usd - spent, 0.0)

    # Stacked, not side by side: the sidebar is too narrow for two dollar figures.
    st.metric(
        "This session",
        f"${session.cost_usd:.4f}",
        delta=plural(session.calls, "call"),
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    st.metric(
        "All time",
        f"${spent:.4f}",
        delta=f"${remaining:.4f} left",
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    used = min(spent / settings.budget_limit_usd, 1.0) if settings.budget_limit_usd else 0.0
    st.progress(used, text=f"{used:.0%} of the ${settings.budget_limit_usd:.2f} budget")
    st.caption(
        f"Warns at ${settings.budget_warn_usd:.2f}, refuses new calls at "
        f"${settings.budget_limit_usd:.2f}. Totals come from the usage log."
    )

    overall = usage.totals(log)
    if overall.unpriced_calls:
        # A free provider logs $0; this is what the same tokens cost on a paid model.
        st.caption(
            f"{plural(overall.unpriced_calls, 'call')} ran on a free or unpriced model. On "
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
    st.subheader(":violet[:material/folder_open:] Your material", anchor=False)
    sample_clicked = st.button(
        "Try the sample notes", key="sample", icon=":material/auto_stories:", width="stretch"
    )
    # Either this button or the one on the welcome screen (see request_sample).
    if sample_clicked or st.session_state.pop("sample_requested", False):
        add_document(
            "the sample notes", lambda: ingest.load_file(SAMPLE_PDF.name, SAMPLE_PDF.read_bytes())
        )
    uploaded = st.file_uploader("Upload a PDF or notes", type=["pdf", "txt", "md"], key="upload")
    if uploaded is not None and uploaded.file_id not in st.session_state.handled_uploads:
        # Streamlit reruns this script on every click; index each upload once.
        st.session_state.handled_uploads.add(uploaded.file_id)
        add_document(uploaded.name, lambda: ingest.load_file(uploaded.name, uploaded.getvalue()))

    with st.expander("Or a YouTube video", icon=":material/smart_display:"):
        video = st.text_input(
            "Video link", key="video_url", placeholder="https://www.youtube.com/watch?v=..."
        )
        if st.button(
            "Get transcript", key="fetch_video", icon=":material/download:", width="stretch"
        ):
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
        if st.button(
            "Use this transcript", key="use_transcript", icon=":material/subject:", width="stretch"
        ):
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
        if st.button(
            "Remove this document", key="remove_doc", icon=":material/delete:", width="stretch"
        ):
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
    # Collapsed by default: a visitor needs the material and the usage panel
    # first; the knobs are there for anyone who wants to experiment.
    with st.expander("Model settings", icon=":material/tune:"):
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

        # Expanders cannot nest, so the prompt sits at the bottom of this one.
        system_prompt = st.text_area(
            "Grounding prompt (advanced)",
            value=load_prompt("rag_system"),
            height=260,
            key="system_prompt",
            help="Edit to experiment. The default lives in study_assistant/prompts/.",
        )

    st.divider()
    show_usage_panel()

    st.divider()
    if st.button("Clear chat", key="clear_chat", icon=":material/delete_sweep:", width="stretch"):
        st.session_state.messages = []
        st.rerun()
    st.caption(f"Hand-built RAG: no LangChain, no LlamaIndex. [Source code on GitHub]({REPO_URL})")


# --------------------------------------------------------------------------- #
# Chat
# --------------------------------------------------------------------------- #


def ask(question: str, doc_id: str) -> None:
    """Answer one question from the document, streaming it into the chat."""
    # Earlier turns, as shown to the user (page references, not block numbers).
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(question)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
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


st.title(":violet[:material/school:] AI Study Assistant", anchor=False)
st.markdown(
    "Answers **only from your material**, citing the page or timestamp of every "
    "fact, plus a summary, flashcards and a quiz to revise with."
)
with st.container(horizontal=True):
    st.badge("Cited answers", icon=":material/format_quote:", color="violet")
    st.badge("Says when it doesn't know", icon=":material/block:", color="violet")
    st.badge("Cost of every call", icon=":material/payments:", color="violet")

if doc_id is None:
    for column, (icon, title, text) in zip(st.columns(3), HOW_IT_WORKS, strict=True):
        with column.container(border=True, height="stretch"):  # equal-height cards
            st.markdown(f"#### :violet[{icon}]")
            st.markdown(f"**{title}**")
            st.caption(text)
    st.button(
        "Try the sample notes",
        key="sample_main",
        type="primary",
        icon=":material/auto_stories:",
        on_click=request_sample,
        help="Six pages of notes on photosynthesis, included with the app.",
    )
else:
    pages, chunk_count, is_video = document_stats(doc_id)
    unit = "minutes" if is_video else ("page" if pages == 1 else "pages")
    with st.container(border=True):
        st.markdown(f":violet[:material/description:] **{documents[doc_id]}**")
        cited = "timestamp" if is_video else "page"
        st.caption(
            f"{pages} {unit} · {chunk_count} chunks · answers come only from this "
            f"document and cite their {cited}"
        )

chat_tab, summary_tab, cards_tab, quiz_tab = st.tabs(
    [
        ":material/forum: Chat",
        ":material/summarize: Summary",
        ":material/style: Flashcards",
        ":material/quiz: Quiz",
    ]
)

with chat_tab:
    if doc_id is not None and not st.session_state.messages:
        st.caption(
            ":material/lightbulb: Ask anything about this document. Open **Sources** "
            "under an answer to read the passages it came from."
        )
    # Messages go in a container drawn above the input box, so a new answer
    # streams in above it rather than below it.
    conversation = st.container()
    with conversation:
        # History carries each answer's Usage and sources, so they stay
        # visible instead of disappearing on the next rerun.
        for message in st.session_state.messages:
            with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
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
        if st.button(label, key="make_summary", type="primary", icon=":material/auto_awesome:"):
            run_generator(doc_id, "summary", "summary", lambda: summarize_once(doc_id))
        if "summary" in study:
            show_summary(*study["summary"])

with cards_tab:
    if doc_id is None:
        st.info("Upload a document first.")
    else:
        card_count = st.slider("Number of cards", 5, 20, 10, key="card_count")
        label = "New flashcards" if "flashcards" in study else "Make flashcards"
        if st.button(label, key="make_flashcards", type="primary", icon=":material/style:"):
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
        if st.button(label, key="make_quiz", type="primary", icon=":material/quiz:"):
            run_generator(
                doc_id, "quiz", "quiz", lambda: generators.make_quiz(doc_id, question_count)
            )
        if "quiz" in study:
            show_quiz(*study["quiz"])
