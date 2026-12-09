"""Run the eval set and write a report.

    python -m evals.run_eval                       # LLM_MODEL from .env
    python -m evals.run_eval --model gpt-5-nano    # same questions, another model
    python -m evals.run_eval --limit 3             # a cheap smoke run
    python -m evals.run_eval --tag chunks500       # label a run in its file name

Unit tests show the code does what it was written to do; this shows whether
the answers are any good. Four numbers per run:

- retrieval hit rate: a retrieved chunk came from an expected page (code, $0)
- answer accuracy: an LLM judge compares the answer with the reference answer
- refusals: questions the notes cannot answer must get "I couldn't find that"
  (code, $0)
- cost and latency per question
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from study_assistant import embeddings, ingest, llm, rag
from study_assistant.config import get_settings
from study_assistant.prompts import load_prompt, render_prompt
from study_assistant.schemas import Answer

logger = logging.getLogger(__name__)

EVALS_DIR = Path(__file__).parent
QUESTIONS_PATH = EVALS_DIR / "questions.jsonl"
DOCS_DIR = EVALS_DIR / "docs"
RESULTS_DIR = EVALS_DIR / "results"

# Rough tokens per question, for the estimate printed before a run.
_EST_ANSWER = (2000, 150)
_EST_JUDGE = (450, 40)
# Hidden thinking per call at low effort; billed as output.
_EST_REASONING = 400


class EvalQuestion(BaseModel):
    id: str
    doc: str
    question: str
    expected_answer: str
    # Empty for a question the document cannot answer.
    expected_pages: list[int] = []

    @property
    def answerable(self) -> bool:
        return bool(self.expected_pages)


class Judgement(BaseModel):
    correct: bool = Field(
        description="True when the answer states the reference's key facts and contradicts none."
    )
    reason: str = Field(description="One sentence naming the key fact present, missing or wrong.")


class EvalRow(BaseModel):
    id: str
    question: str
    answerable: bool
    expected_answer: str
    expected_pages: list[int]
    answer: str
    refused: bool
    retrieved_pages: list[int]
    best_similarity: float
    # None for refusal questions: there is no right page to find.
    retrieval_hit: bool | None
    # 1-based rank of the first chunk from an expected page; None if none.
    hit_rank: int | None = None
    correct: bool
    reason: str
    latency_ms: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    judge_cost_usd: float


class EvalSummary(BaseModel):
    questions: int
    answerable: int
    refusal_questions: int
    retrieval_hits: int
    # The best-ranked chunk came from an expected page. With few chunks per
    # document, top-k retrieval nearly always hits somewhere; rank 1 does not.
    top1_hits: int = 0
    correct_answers: int
    correct_refusals: int
    # Answerable questions the app refused: grounding too strict or retrieval missed.
    false_refusals: int
    avg_latency_ms: int
    avg_prompt_tokens: int
    avg_completion_tokens: int
    answer_cost_usd: float
    judge_cost_usd: float

    @property
    def retrieval_hit_rate(self) -> float:
        return self.retrieval_hits / self.answerable if self.answerable else 0.0

    @property
    def top1_hit_rate(self) -> float:
        return self.top1_hits / self.answerable if self.answerable else 0.0

    @property
    def answer_accuracy(self) -> float:
        return self.correct_answers / self.answerable if self.answerable else 0.0

    @property
    def refusal_accuracy(self) -> float:
        return self.correct_refusals / self.refusal_questions if self.refusal_questions else 0.0


class EvalRun(BaseModel):
    started: datetime
    model: str
    judge_model: str
    tag: str = ""
    # The settings that decide the result, so two runs can be compared.
    config: dict[str, str | int | float]
    summary: EvalSummary
    rows: list[EvalRow]


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


def load_questions(path: Path = QUESTIONS_PATH) -> list[EvalQuestion]:
    lines = path.read_text(encoding="utf-8").splitlines()
    questions = [EvalQuestion.model_validate_json(line) for line in lines if line.strip()]
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate question ids in {path}")
    return questions


def index_docs(questions: Sequence[EvalQuestion], docs_dir: Path | None = None) -> dict[str, str]:
    """Index every document the questions use. Returns file name -> doc_id."""
    docs_dir = docs_dir or DOCS_DIR
    doc_ids = {}
    for name in sorted({q.doc for q in questions}):
        path = docs_dir / name
        info = rag.index_pages(ingest.load_file(name, path.read_bytes()))
        doc_ids[name] = info.doc_id
    return doc_ids


# --------------------------------------------------------------------------- #
# Running and grading
# --------------------------------------------------------------------------- #


def grade(question: EvalQuestion, answer: Answer, *, judge_model: str) -> tuple[Judgement, float]:
    """Judgement and what the judging cost. Only a real answer needs the LLM judge."""
    if not question.answerable:
        if answer.found:
            return Judgement(
                correct=False, reason="Answered a question the notes cannot answer."
            ), 0.0
        return Judgement(correct=True, reason="Correctly refused."), 0.0
    if not answer.found:
        pages = ", ".join(str(p) for p in question.expected_pages)
        return Judgement(correct=False, reason=f"Refused, but the answer is on p. {pages}."), 0.0

    judgement, usage = llm.generate_structured(
        Judgement,
        feature="eval-judge",
        system=load_prompt("eval_judge"),
        user=render_prompt(
            "eval_judge_user",
            question=question.question,
            reference=question.expected_answer,
            answer=answer.display_text,
        ),
        model=judge_model,
        # The grade should depend on the answer, not on sampling luck.
        temperature=0.0,
        max_tokens=150,
    )
    return judgement, usage.cost_usd


def run_question(question: EvalQuestion, doc_id: str, *, model: str, judge_model: str) -> EvalRow:
    started = time.perf_counter()
    # Temperature 0 so that a change in score comes from a change in the
    # system, not from a different roll of the dice.
    answer = rag.answer(
        question.question, doc_id, feature="eval-answer", model=model, temperature=0.0
    )
    latency_ms = int((time.perf_counter() - started) * 1000)
    judgement, judge_cost = grade(question, answer, judge_model=judge_model)

    retrieved_pages = [hit.chunk.page for hit in answer.retrieved]
    hit_rank = next(
        (rank for rank, page in enumerate(retrieved_pages, 1) if page in question.expected_pages),
        None,
    )
    usage = answer.usage
    return EvalRow(
        id=question.id,
        question=question.question,
        answerable=question.answerable,
        expected_answer=question.expected_answer,
        expected_pages=question.expected_pages,
        answer=answer.display_text,
        refused=not answer.found,
        retrieved_pages=retrieved_pages,
        best_similarity=round(answer.retrieved[0].similarity, 3) if answer.retrieved else 0.0,
        retrieval_hit=(
            bool(set(retrieved_pages) & set(question.expected_pages))
            if question.answerable
            else None
        ),
        hit_rank=hit_rank,
        correct=judgement.correct,
        reason=judgement.reason,
        latency_ms=latency_ms,
        prompt_tokens=usage.prompt_tokens if usage else 0,
        completion_tokens=usage.completion_tokens if usage else 0,
        cost_usd=usage.cost_usd if usage else 0.0,
        judge_cost_usd=judge_cost,
    )


def summarize(rows: Sequence[EvalRow]) -> EvalSummary:
    answerable = [r for r in rows if r.answerable]
    refusals = [r for r in rows if not r.answerable]
    count = max(len(rows), 1)
    return EvalSummary(
        questions=len(rows),
        answerable=len(answerable),
        refusal_questions=len(refusals),
        retrieval_hits=sum(bool(r.retrieval_hit) for r in answerable),
        top1_hits=sum(r.hit_rank == 1 for r in answerable),
        correct_answers=sum(r.correct for r in answerable),
        correct_refusals=sum(r.correct for r in refusals),
        false_refusals=sum(r.refused for r in answerable),
        avg_latency_ms=sum(r.latency_ms for r in rows) // count,
        avg_prompt_tokens=sum(r.prompt_tokens for r in rows) // count,
        avg_completion_tokens=sum(r.completion_tokens for r in rows) // count,
        answer_cost_usd=sum(r.cost_usd for r in rows),
        judge_cost_usd=sum(r.judge_cost_usd for r in rows),
    )


def run(
    questions: Sequence[EvalQuestion], *, model: str, judge_model: str, tag: str = ""
) -> EvalRun:
    started = datetime.now(UTC)
    doc_ids = index_docs(questions)
    # Load the embedding model before the clock starts: otherwise the first
    # question's latency includes a one-time load of 20 s or more.
    embeddings.embed_query("warm-up")
    rows = []
    for number, question in enumerate(questions, start=1):
        logger.info("[%d/%d] %s", number, len(questions), question.id)
        rows.append(
            run_question(question, doc_ids[question.doc], model=model, judge_model=judge_model)
        )
    settings = get_settings()
    return EvalRun(
        started=started,
        model=model,
        judge_model=judge_model,
        tag=tag,
        config={
            "embedding_model": settings.embedding_model,
            "chunk_size_tokens": settings.chunk_size_tokens,
            "chunk_overlap_tokens": settings.chunk_overlap_tokens,
            "top_k": settings.top_k,
            "min_similarity": settings.min_similarity,
        },
        summary=summarize(rows),
        rows=rows,
    )


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #


def estimate_cost_usd(questions: Sequence[EvalQuestion], *, model: str, judge_model: str) -> float:
    """Upper-end guess: every question reaches the model and every answer is judged."""

    def per_call(name: str, tokens_in: int, tokens_out: int) -> float:
        thinking = _EST_REASONING if llm.is_reasoning_model(name) else 0
        return llm.cost_usd(name, tokens_in, tokens_out + thinking)

    answers = len(questions) * per_call(model, *_EST_ANSWER)
    judged = sum(q.answerable for q in questions) * per_call(judge_model, *_EST_JUDGE)
    return answers + judged


def save(result: EvalRun, results_dir: Path | None = None) -> Path:
    """evals/results/<date>_<model>[_<tag>].json, never overwriting an earlier run."""
    results_dir = results_dir or RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{result.started:%Y-%m-%d}_{result.model.replace('/', '-')}"
    if result.tag:
        stem += f"_{result.tag}"
    path = results_dir / f"{stem}.json"
    if path.exists():
        path = results_dir / f"{stem}_{result.started:%H%M%S}.json"
    path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return path


def format_summary(result: EvalRun) -> str:
    s = result.summary
    c = result.config
    total = s.answer_cost_usd + s.judge_cost_usd
    lines = [
        f"Model {result.model}, judge {result.judge_model}, "
        f"chunks {c['chunk_size_tokens']}/{c['chunk_overlap_tokens']}, top_k {c['top_k']}",
        f"Retrieval hit rate  {s.retrieval_hits:>3}/{s.answerable:<3} {s.retrieval_hit_rate:>5.0%}",
        f"Top-1 hit rate      {s.top1_hits:>3}/{s.answerable:<3} {s.top1_hit_rate:>5.0%}",
        f"Answer accuracy     {s.correct_answers:>3}/{s.answerable:<3} {s.answer_accuracy:>5.0%}",
        f"Correct refusals    {s.correct_refusals:>3}/{s.refusal_questions:<3} "
        f"{s.refusal_accuracy:>5.0%}",
        f"False refusals      {s.false_refusals:>3}",
        f"Avg latency         {s.avg_latency_ms:,} ms",
        f"Avg tokens          {s.avg_prompt_tokens:,} in / {s.avg_completion_tokens:,} out",
        f"Cost                ${total:.4f} (answers ${s.answer_cost_usd:.4f}, "
        f"judge ${s.judge_cost_usd:.4f}), ${total / max(s.questions, 1):.5f} per question",
    ]
    if result.judge_model == result.model:
        lines.append("Note: the judge is the answering model, which tends to grade itself kindly.")
    failures = [r for r in result.rows if not r.correct]
    if failures:
        lines.append("")
        lines.append("Wrong:")
        for row in failures:
            hit = {True: "hit", False: "MISS", None: "-"}[row.retrieval_hit]
            lines.append(f"  {row.id} [{hit}] {row.question}")
            lines.append(f"      {row.reason}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the eval set.")
    parser.add_argument("--model", help="chat model to evaluate (default: LLM_MODEL)")
    parser.add_argument("--judge-model", help="grading model (default: JUDGE_MODEL or LLM_MODEL)")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--tag", default="", help="label added to the result file name")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings = get_settings()
    model = args.model or settings.llm_model
    judge_model = args.judge_model or settings.judge_model_name
    questions = load_questions()[: args.limit] if args.limit else load_questions()

    estimate = estimate_cost_usd(questions, model=model, judge_model=judge_model)
    logger.info(
        "%d questions on %s, judged by %s. Estimated cost at most $%.4f; spent so far $%.4f.",
        len(questions),
        model,
        judge_model,
        estimate,
        llm.total_spend_usd(),
    )
    result = run(questions, model=model, judge_model=judge_model, tag=args.tag)
    path = save(result)
    print(format_summary(result))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
