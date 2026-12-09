"""Tests for the eval runner. Fake LLM, fake embedder, a temp document."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals import run_eval
from evals.make_sample_pdf import OUT_PATH as SAMPLE_PDF
from evals.run_eval import EvalQuestion
from study_assistant import ingest
from study_assistant.config import get_settings
from study_assistant.rag import NOT_FOUND
from tests.conftest import FakeEmbeddingModel, LlmStub

NOTES = "RuBisCO is the enzyme that fixes carbon dioxide in the Calvin cycle."

QUESTIONS = [
    EvalQuestion(
        id="a1",
        doc="notes.txt",
        question="Which enzyme fixes carbon dioxide?",
        expected_answer="RuBisCO.",
        expected_pages=[1],
    ),
    EvalQuestion(
        id="a2",
        doc="notes.txt",
        question="Which enzyme fixes carbon dioxide in the cycle?",
        expected_answer="RuBisCO.",
        # The notes have one page, so this expected page can never be retrieved.
        expected_pages=[2],
    ),
    EvalQuestion(
        id="r1",
        doc="notes.txt",
        question="Which enzyme fixes carbon dioxide at night?",
        expected_answer=NOT_FOUND,
    ),
]


@pytest.fixture
def docs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_embedder: FakeEmbeddingModel
) -> Path:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "notes.txt").write_text(NOTES, encoding="utf-8")
    monkeypatch.setattr(run_eval, "DOCS_DIR", docs_dir)
    monkeypatch.setattr(run_eval, "RESULTS_DIR", tmp_path / "results")
    return docs_dir


def _features() -> list[str]:
    lines = get_settings().usage_log_path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["feature"] for line in lines]


# --- the real question set ---------------------------------------------------- #


def test_the_question_set_is_big_enough_and_points_at_real_pages() -> None:
    questions = run_eval.load_questions()
    pages = len(ingest.load_file(SAMPLE_PDF.name, SAMPLE_PDF.read_bytes()))

    assert len(questions) >= 20
    assert sum(not q.answerable for q in questions) >= 3
    for question in questions:
        assert (run_eval.DOCS_DIR / question.doc).is_file(), question.id
        assert all(1 <= p <= pages for p in question.expected_pages), question.id
        if not question.answerable:
            assert question.expected_answer == NOT_FOUND


def test_duplicate_ids_are_refused(tmp_path: Path) -> None:
    line = QUESTIONS[0].model_dump_json()
    path = tmp_path / "q.jsonl"
    path.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        run_eval.load_questions(path)


# --- a run ------------------------------------------------------------------ #


def test_a_run_measures_retrieval_answers_and_refusals(docs: Path, stub: LlmStub) -> None:
    stub.queue(
        stub.reply("RuBisCO fixes carbon dioxide [1]."),  # a1 answer
        stub.reply('{"correct": true, "reason": "Names RuBisCO."}'),  # a1 judge
        stub.reply(NOT_FOUND),  # a2: refused although answerable
        stub.reply(NOT_FOUND),  # r1: correctly refused
    )

    result = run_eval.run(QUESTIONS, model="gpt-4o-mini", judge_model="gpt-4o-mini")
    s = result.summary

    assert (s.answerable, s.refusal_questions) == (2, 1)
    assert s.retrieval_hits == 1  # a2's expected page 2 does not exist
    assert s.top1_hits == 1 and result.rows[0].hit_rank == 1
    assert result.rows[1].hit_rank is None
    assert s.correct_answers == 1 and s.false_refusals == 1
    assert s.correct_refusals == 1
    assert s.answer_cost_usd > 0 and s.judge_cost_usd > 0
    # Refusals are graded by code: only one judge call was made.
    assert _features() == ["eval-answer", "eval-judge", "eval-answer", "eval-answer"]
    assert result.config["chunk_size_tokens"] == 220


def test_the_judge_sees_question_reference_and_answer(docs: Path, stub: LlmStub) -> None:
    stub.queue(
        stub.reply("RuBisCO [1]."),
        stub.reply('{"correct": true, "reason": "ok"}'),
    )
    run_eval.run(QUESTIONS[:1], model="gpt-4o-mini", judge_model="judge-model")

    judge_call = stub.calls[1]
    assert judge_call["model"] == "judge-model"
    assert judge_call["temperature"] == 0.0
    assert judge_call["max_tokens"] == 150
    user = judge_call["messages"][-1]["content"]
    assert "Which enzyme fixes carbon dioxide?" in user
    assert "Reference answer: RuBisCO." in user
    assert "RuBisCO [p. 1]." in user  # the answer as the student sees it
    # The answer was generated at temperature 0, for repeatable scores.
    assert stub.calls[0]["temperature"] == 0.0


def test_answering_a_question_the_notes_cannot_answer_is_wrong(docs: Path, stub: LlmStub) -> None:
    stub.queue(stub.reply("Probably RuBisCO again [1]."))
    result = run_eval.run(QUESTIONS[2:], model="gpt-4o-mini", judge_model="gpt-4o-mini")
    assert result.summary.correct_refusals == 0
    assert result.rows[0].retrieval_hit is None


def test_results_are_saved_without_overwriting(docs: Path, stub: LlmStub) -> None:
    stub.queue(stub.reply(NOT_FOUND), stub.reply(NOT_FOUND))
    first = run_eval.run(QUESTIONS[2:], model="gpt-4o-mini", judge_model="gpt-4o-mini")
    second = run_eval.run(
        QUESTIONS[2:], model="gpt-4o-mini", judge_model="gpt-4o-mini", tag="trial"
    )

    path_1 = run_eval.save(first)
    path_2 = run_eval.save(first)
    path_3 = run_eval.save(second)

    assert path_1.name == f"{first.started:%Y-%m-%d}_gpt-4o-mini.json"
    assert path_2 != path_1 and path_2.exists()
    assert path_3.name.endswith("_trial.json")
    saved = run_eval.EvalRun.model_validate_json(path_1.read_text(encoding="utf-8"))
    assert saved.summary.correct_refusals == 1


def test_the_summary_lists_wrong_answers_and_warns_about_self_grading(
    docs: Path, stub: LlmStub
) -> None:
    stub.queue(stub.reply(NOT_FOUND))
    result = run_eval.run(QUESTIONS[1:2], model="gpt-4o-mini", judge_model="gpt-4o-mini")
    text = run_eval.format_summary(result)

    assert "Answer accuracy       0/1" in text
    assert "a2 [MISS]" in text and "Refused, but the answer is on p. 2." in text
    assert "grade itself kindly" in text


def test_the_estimate_counts_judge_calls_only_for_answerable_questions() -> None:
    estimate = run_eval.estimate_cost_usd(QUESTIONS, model="gpt-4o-mini", judge_model="gpt-4o-mini")
    answer = (2000 * 0.15 + 150 * 0.60) / 1_000_000
    judge = (450 * 0.15 + 40 * 0.60) / 1_000_000
    assert estimate == pytest.approx(3 * answer + 2 * judge)
