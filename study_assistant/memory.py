"""Chat memory: which earlier turns are sent along with a new question.

The model remembers nothing between calls; the "memory" is the conversation
being sent again every time. Without a limit each turn makes every later
prompt longer, so cost climbs turn after turn and a long chat eventually
overflows the context window. Keeping only the newest turns that fit a token
budget bounds both.
"""

from __future__ import annotations

from collections.abc import Sequence

from study_assistant.llm import Message, estimate_tokens


def trim_history(history: Sequence[Message], budget_tokens: int) -> list[Message]:
    """The newest messages whose total fits in budget_tokens, oldest dropped first.

    Tokens are estimated as len(text) / 4, an approximation rather than the
    model's real tokenizer. Messages are kept or dropped whole: half a message
    reads as a different message. The result never starts with an assistant
    reply, because an answer without its question is confusing context.
    """
    kept: list[Message] = []
    used = 0
    for message in reversed(history):
        tokens = estimate_tokens(message["content"])
        if used + tokens > budget_tokens:
            break
        kept.append(message)
        used += tokens
    kept.reverse()
    while kept and kept[0]["role"] == "assistant":
        kept.pop(0)
    return kept
