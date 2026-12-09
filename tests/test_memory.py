"""Tests for trimming chat history to a token budget."""

from __future__ import annotations

from study_assistant.memory import trim_history


def _turn(question: str, answer: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]


# Each message is 40 characters, so about 10 tokens.
Q1, A1 = "q" * 40, "a" * 40
Q2, A2 = "r" * 40, "b" * 40
Q3, A3 = "s" * 40, "c" * 40
HISTORY = _turn(Q1, A1) + _turn(Q2, A2) + _turn(Q3, A3)


def test_history_under_the_budget_is_kept_whole() -> None:
    assert trim_history(HISTORY, budget_tokens=1000) == HISTORY


def test_the_oldest_turns_are_dropped_first() -> None:
    kept = trim_history(HISTORY, budget_tokens=40)
    assert [m["content"] for m in kept] == [Q2, A2, Q3, A3]


def test_a_reply_whose_question_was_dropped_is_dropped_too() -> None:
    # 30 tokens fit A2, Q3, A3, but A2 would open the history without its question.
    kept = trim_history(HISTORY, budget_tokens=30)
    assert [m["content"] for m in kept] == [Q3, A3]


def test_messages_are_never_cut_in_half() -> None:
    kept = trim_history(HISTORY, budget_tokens=15)
    assert all(len(m["content"]) == 40 for m in kept)


def test_one_message_bigger_than_the_budget_leaves_no_history() -> None:
    long_turn = _turn("x" * 4000, "y" * 40)
    assert trim_history(long_turn, budget_tokens=100) == []


def test_an_empty_history_stays_empty() -> None:
    assert trim_history([], budget_tokens=100) == []


def test_the_input_is_not_modified() -> None:
    history = list(HISTORY)
    trim_history(history, budget_tokens=20)
    assert history == HISTORY
