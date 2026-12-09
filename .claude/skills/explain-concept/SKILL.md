---
name: explain-concept
description: Use when the user asks "what is", "why" or "how does it work" about an AI-engineering idea (embeddings, chunking, RAG, top-k, structured output, map-reduce, temperature, tokens, evals), or before writing code for a concept the user has not met yet in this project.
---

# Explain a concept

The user is learning AI engineering by building this project. An explanation
is a short lesson tied to their own code, not a textbook entry.

## The answer has exactly these five parts, in this order

1. **What it is.** Two or three plain sentences. Define any term you need.
2. **Why we need it here.** The concrete problem it solves in this project.
3. **Example from this codebase.** A clickable `file:line` link and at most
   ~10 lines of the real code, or a measured number from the CLAUDE.md
   Decisions log **[project]** (for example "220-token chunks because the
   embedder reads 256").
4. **Common mistake.** One mistake people make with it, and the symptom it causes.
5. **Check question.** One question that tests understanding, not recall.
   Stop after it and wait for the answer.

## Rules
- Around 250 words unless the user asks to go deeper.
- When the user only asked to explain, change no code.
- Before quoting code, open the file: line numbers move.
- If the check answer is wrong, explain only the gap, then ask a new question.
- If the concept is not in the codebase yet, say so and use a tiny made-up
  example, clearly labelled as one.

## Done when
- [ ] All five parts present, in order
- [ ] Part 3 points at a real file and line in this project (or says the concept is not built yet)
- [ ] The answer ends with the check question
