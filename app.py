"""Streamlit UI and nothing else.

Every decision about prompts, retrieval, cost or retries lives in
study_assistant/. This file only draws widgets and passes their values along.
"""

from __future__ import annotations

import streamlit as st

from study_assistant import ingest, llm, rag, vector_store
from study_assistant.config import get_settings
from study_assistant.llm import BudgetExceededError, is_reasoning_model, total_spend_usd
from study_assistant.prompts import load_prompt
from study_assistant.schemas import Answer, Usage

st.set_page_config(page_title="AI Study Assistant", page_icon="📚", layout="centered")

try:
    settings = get_settings()
except Exception as exc:  # pragma: no cover - a UI guard, not logic
    st.error(f"Could not load settings. Copy .env.example to .env and fill it in.\n\n{exc}")
    st.stop()

st.session_state.setdefault("messages", [])
st.session_state.setdefault("active_doc", None)
st.session_state.setdefault("handled_uploads", set())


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


def handle_upload(uploaded: st.runtime.uploaded_file_manager.UploadedFile) -> None:
    """Read, chunk, embed and store an uploaded file, then select it."""
    try:
        pages = ingest.load_file(uploaded.name, uploaded.getvalue())
        with st.spinner(
            f"Indexing {uploaded.name}... The first upload also loads the embedding model."
        ):
            info = rag.index_pages(pages)
    except ingest.IngestError as exc:
        st.error(str(exc))
        return
    except Exception as exc:  # pragma: no cover - model download or disk failures
        st.error(f"Could not index {uploaded.name}: {type(exc).__name__}: {exc}")
        return
    # Setting a widget's key before the widget is drawn selects that option.
    st.session_state.doc_select = info.doc_id
    if info.already_indexed:
        st.info(f"{info.source} was already indexed ({info.chunks} chunks).")
    else:
        st.success(f"Indexed {info.source}: {info.pages} pages, {info.chunks} chunks.")


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.subheader("Your material")
    uploaded = st.file_uploader("Upload a PDF or notes", type=["pdf", "txt", "md"], key="upload")
    if uploaded is not None and uploaded.file_id not in st.session_state.handled_uploads:
        # Streamlit reruns this script on every click; index each upload once.
        st.session_state.handled_uploads.add(uploaded.file_id)
        handle_upload(uploaded)

    documents = vector_store.list_documents()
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
if doc_id is None:
    st.info("Upload a PDF, .txt or .md file in the sidebar to start.")
else:
    st.caption(
        f"Answers come only from **{documents[doc_id]}**, with the page each fact came from."
    )

# History carries each answer's Usage and sources, so they stay visible
# instead of disappearing on the next rerun.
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
    else:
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
        # answer, its usage line and its sources survive because all three
        # live in history now.
        st.rerun()
