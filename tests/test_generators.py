"""Tests for summaries, flashcards and quizzes. Fake LLM, fake embedder, no network."""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime

import pytest

from study_assistant import generators, rag
from study_assistant.config import get_settings
from study_assistant.llm import StructuredOutputError
from study_assistant.schemas import Chunk, Page, QuizQuestion, Usage
from tests.conftest import FakeEmbeddingModel, LlmStub

PAGES = [
    Page(doc_id="doc1", source="bio.pdf", page=1, text="Photosynthesis makes glucose from light."),
    Page(doc_id="doc1", source="bio.pdf", page=2, text="Chlorophyll reflects green light."),
    Page(doc_id="doc1", source="bio.pdf", page=4, text="RuBisCO fixes carbon dioxide."),
]

SUMMARY_JSON = json.dumps({"short": "Plants make sugar.", "detailed": "## Light\n- Glucose (p. 1)"})


def _card(front: str, location: str | None = "p. 1") -> dict:
    return {"front": front, "back": "An answer.", "location": location}


def _question(text: str = "Which enzyme fixes CO2?", location: str | None = "p. 4") -> dict:
    return {
        "question": text,
        "options": ["RuBisCO", "Amylase", "Lipase", "Pepsin"],
        "answer_index": 0,
        "explanation": "The notes name RuBisCO as the CO2-fixing enzyme.",
        "location": location,
    }


def _chunk(index: int, text: str = "word " * 20, page: int = 1) -> Chunk:
    return Chunk(doc_id="d", source="s.pdf", page=page, chunk_index=index, text=text)


def _logged_features() -> list[str]:
    lines = get_settings().usage_log_path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["feature"] for line in lines]


@pytest.fixture
def indexed(fake_embedder: FakeEmbeddingModel) -> FakeEmbeddingModel:
    rag.index_pages(PAGES)
    return fake_embedder


# --- building the source text ----------------------------------------------- #


def test_chunks_are_labelled_with_their_page() -> None:
    text = generators.format_chunks([_chunk(0, "Alpha", page=3), _chunk(1, "Beta", page=5)])
    assert text == "[p. 3]\nAlpha\n\n[p. 5]\nBeta"


def test_a_short_document_is_sent_whole() -> None:
    chunks = [_chunk(i) for i in range(5)]
    assert generators.select_evenly(chunks, max_tokens=10_000) == chunks


def test_a_long_document_is_sampled_from_start_to_end() -> None:
    """Taking the first N chunks would quiz the student on chapter 1 only."""
    chunks = [_chunk(i, "x" * 400) for i in range(100)]  # 100 tokens each
    picked = generators.select_evenly(chunks, max_tokens=1000)

    assert len(picked) == 10
    assert sum(len(c.text) // 4 for c in picked) <= 1000
    indexes = [c.chunk_index for c in picked]
    assert indexes == sorted(indexes)
    assert indexes[0] < 10 and indexes[-1] >= 90


def test_groups_are_consecutive_and_stay_under_the_limit() -> None:
    chunks = [_chunk(i, "x" * 400) for i in range(7)]  # 100 tokens each
    groups = generators.group_by_tokens(chunks, max_tokens=250)

    assert [[c.chunk_index for c in g] for g in groups] == [[0, 1], [2, 3], [4, 5], [6]]


def test_one_oversized_chunk_still_forms_its_own_group() -> None:
    groups = generators.group_by_tokens([_chunk(0, "x" * 4000)], max_tokens=100)
    assert len(groups) == 1


def test_usages_add_up_under_the_name_of_the_final_call() -> None:
    def usage(feature: str, tokens: int, cost: float) -> Usage:
        return Usage(
            timestamp=datetime.now(UTC),
            feature=feature,
            model="gpt-4o-mini",
            prompt_tokens=tokens,
            completion_tokens=10,
            latency_ms=100,
            cost_usd=cost,
        )

    total = generators.total_usage(
        [usage("summary-map", 500, 0.001), usage("summary", 200, 0.0005)]
    )
    assert (total.feature, total.prompt_tokens, total.completion_tokens) == ("summary", 700, 20)
    assert total.latency_ms == 200
    assert total.cost_usd == pytest.approx(0.0015)


def test_a_missing_document_raises_a_clear_error(fake_embedder: FakeEmbeddingModel) -> None:
    with pytest.raises(generators.EmptyDocumentError, match="Upload it again"):
        generators.summarize("no-such-doc")


# --- summary --------------------------------------------------------------- #


def test_a_short_document_is_summarised_in_one_call(
    indexed: FakeEmbeddingModel, stub: LlmStub
) -> None:
    stub.queue(stub.reply(SUMMARY_JSON))

    summary, usages = generators.summarize("doc1")

    assert summary.short == "Plants make sugar."
    assert len(stub.calls) == 1 and len(usages) == 1
    call = stub.calls[0]
    assert call["max_tokens"] == 1200
    assert call["response_format"] == {"type": "json_object"}
    user = call["messages"][-1]["content"]
    assert "[p. 1]\nPhotosynthesis" in user and "[p. 4]\nRuBisCO" in user
    assert _logged_features() == ["summary"]


def test_a_long_document_is_summarised_with_map_reduce(
    indexed: FakeEmbeddingModel, stub: LlmStub, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Pretend the 3-chunk document is too long for one pass, and allow one
    # chunk per map group: 3 map calls, then 1 reduce call.
    monkeypatch.setattr(generators, "SINGLE_PASS_TOKENS", 5)
    monkeypatch.setattr(generators, "MAP_GROUP_TOKENS", 1)
    stub.queue(
        stub.reply("- Glucose from light (p. 1)"),
        stub.reply("- Chlorophyll reflects green (p. 2)"),
        stub.reply("- RuBisCO fixes CO2 (p. 4)"),
        stub.reply(SUMMARY_JSON),
    )

    summary, usages = generators.summarize("doc1")

    assert summary.detailed.startswith("## Light")
    assert len(usages) == 4
    assert _logged_features() == ["summary-map"] * 3 + ["summary"]
    # Each map call sees one part only, and is capped.
    assert all(c["max_tokens"] == 500 for c in stub.calls[:3])
    assert "RuBisCO" not in stub.calls[0]["messages"][-1]["content"]
    # The reduce call sees the notes, not the raw chunks, page references included.
    reduce_input = stub.calls[3]["messages"][-1]["content"]
    assert "(p. 1)" in reduce_input and "(p. 4)" in reduce_input
    assert "[p. 1]\nPhotosynthesis" not in reduce_input


def test_invalid_summary_json_is_retried_once_with_the_error(
    indexed: FakeEmbeddingModel, stub: LlmStub
) -> None:
    stub.queue(stub.reply('{"short": "only half"}'), stub.reply(SUMMARY_JSON))

    summary, _ = generators.summarize("doc1")

    assert summary.short == "Plants make sugar."
    retry_messages = stub.calls[1]["messages"]
    assert "did not validate" in retry_messages[-1]["content"]
    assert "detailed" in retry_messages[-1]["content"]


# --- flashcards ------------------------------------------------------------ #


def test_flashcards_ask_for_the_count_and_scale_the_output_cap(
    indexed: FakeEmbeddingModel, stub: LlmStub
) -> None:
    stub.queue(stub.reply(json.dumps({"cards": [_card("What is made?")]})))

    cards, usage = generators.make_flashcards("doc1", count=8)

    assert len(cards.cards) == 1
    call = stub.calls[0]
    assert "Write 8 flashcards" in call["messages"][0]["content"]
    assert call["max_tokens"] == 200 + 90 * 8
    assert call["temperature"] == 0.3
    assert usage.feature == "flashcards"


def test_extra_cards_are_dropped_and_invented_pages_cleared(
    indexed: FakeEmbeddingModel, stub: LlmStub
) -> None:
    cards = [_card("a", "p. 1"), _card("b", "p. 99"), _card("c", "[p.4]"), _card("d", "p. 2")]
    stub.queue(stub.reply(json.dumps({"cards": cards})))

    result, _ = generators.make_flashcards("doc1", count=3)

    assert [c.front for c in result.cards] == ["a", "b", "c"]
    # Page 99 does not exist in a 3-page document, so it is not shown at all;
    # a sloppy "[p.4]" is mapped back to the document's own label.
    assert [c.location for c in result.cards] == ["p. 1", None, "p. 4"]


def test_video_timestamps_are_valid_locations() -> None:
    chunks = [Chunk(doc_id="v", source="yt", page=2, start_time=725, chunk_index=0, text="t")]
    assert generators.known_location("12:05", chunks) == "12:05"
    assert generators.known_location("p. 2", chunks) is None
    assert generators.known_location(None, chunks) is None


def test_an_empty_card_list_is_sent_back_for_a_retry(
    indexed: FakeEmbeddingModel, stub: LlmStub
) -> None:
    stub.queue(
        stub.reply(json.dumps({"cards": []})),
        stub.reply(json.dumps({"cards": [_card("ok")]})),
    )
    cards, _ = generators.make_flashcards("doc1", count=1)
    assert cards.cards[0].front == "ok"
    assert len(stub.calls) == 2


# --- quiz ------------------------------------------------------------------ #


def test_quiz_shuffles_options_and_keeps_the_answer_right(
    indexed: FakeEmbeddingModel, stub: LlmStub
) -> None:
    questions = [_question(f"Q{i}") for i in range(6)]
    stub.queue(stub.reply(json.dumps({"questions": questions})))

    quiz, usage = generators.make_quiz("doc1", count=6, rng=random.Random(7))

    assert usage.feature == "quiz"
    assert stub.calls[0]["max_tokens"] == 200 + 200 * 6
    for question in quiz.questions:
        assert question.answer == "RuBisCO"
        assert sorted(question.options) == ["Amylase", "Lipase", "Pepsin", "RuBisCO"]
    # The model put every answer first; after shuffling they must not all be.
    assert {q.answer_index for q in quiz.questions} != {0}


def test_duplicate_options_are_sent_back_for_a_retry(
    indexed: FakeEmbeddingModel, stub: LlmStub
) -> None:
    bad = _question()
    bad["options"] = ["RuBisCO", "rubisco ", "Lipase", "Pepsin"]
    stub.queue(
        stub.reply(json.dumps({"questions": [bad]})),
        stub.reply(json.dumps({"questions": [_question()]})),
    )

    quiz, _ = generators.make_quiz("doc1", count=1)

    assert quiz.questions[0].answer == "RuBisCO"
    assert "must all be different" in stub.calls[1]["messages"][-1]["content"]


def test_two_bad_replies_raise_a_friendly_error(indexed: FakeEmbeddingModel, stub: LlmStub) -> None:
    out_of_range = _question()
    out_of_range["answer_index"] = 4
    stub.queue(
        stub.reply(json.dumps({"questions": [out_of_range]})),
        stub.reply("Sorry, here is your quiz: ..."),
    )
    with pytest.raises(StructuredOutputError, match="after 2 attempts"):
        generators.make_quiz("doc1", count=1)


def test_shuffling_moves_the_answer_index_with_the_answer() -> None:
    question = QuizQuestion(**_question())
    for seed in range(20):
        generators.shuffle_options(question, random.Random(seed))
        assert question.options[question.answer_index] == "RuBisCO"
