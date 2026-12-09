---
name: add-llm-feature
description: Checklist for adding any feature that sends a prompt to an LLM (a generator, judge, new chat mode or prompt change). Use before writing its code, so the prompt file, schema, cost tracking, output cap and fake-LLM tests are never skipped.
---

# Add an LLM feature

Lines marked **[project]** name files in the AI Study Assistant; swap in the
equivalent paths when reusing this in another project.

## 1. Explain before coding
In 2-3 plain sentences: what the feature does, which AI-engineering idea it
uses, and why it is needed. Name any real trade-off and let the user choose.

## 2. Prompt in a file
- Write `study_assistant/prompts/<feature>.txt` **[project]**. Never a long prompt string in Python.
- Placeholders look like `{name}` and are filled with `render_prompt("<feature>", name=...)`.
- Say what the model must do when the input does not contain the answer.

## 3. Decide the output shape
- Free text: `llm.chat()`, or `llm.stream_chat()` for chat.
- Data: a Pydantic model in `schemas.py` **[project]**, requested with
  `llm.generate_structured(Model, ...)`.
  - The top level must be an object. Wrap lists: `class Quiz(BaseModel): questions: list[QuizQuestion]`.
  - Add validators for rules a model can break (counts, an index inside the options).
    A validation error is sent back to the model for one retry.

## 4. Call through the one door
- Every call goes through `llm.py` **[project]**. Never build an OpenAI client anywhere else:
  the usage log and the budget guard live there.
- Give it its own `feature="<name>"` so its cost shows up separately.
- Always pass `max_tokens`, as small as the output allows (about 1.4 tokens per word).
- Temperature 0-0.3 for factual or structured output.

## 5. Estimate cost before the first real run
- `(input_tokens * input_price + output_tokens * output_price) / 1_000_000`;
  prices in `config.py` **[project]**.
- For long inputs, cap or sample what is sent. Test on a 2-3 page document first.

## 6. Unit tests, no network
- Use the `stub` (fake LLM) and `fake_embedder` fixtures from `tests/conftest.py` **[project]**.
- Cover: the happy path; invalid JSON followed by a successful retry; the prompt
  contains what it must; `max_tokens` is sent; the `feature` name is logged.

```powershell
pytest tests/test_<feature>.py
```

## 7. UI
- `app.py` **[project]** only draws widgets and calls the package.
- Show the usage line (tokens, latency, cost) under the result.
- Catch `BudgetExceededError` and `StructuredOutputError` and show a friendly message.

## 8. Evals
If the feature changes what answers look like, add a question to
`evals/questions.jsonl` **[project]**.

## 9. Verify and record
```powershell
ruff check . ; ruff format --check . ; pytest
```
- Make one real call on a small input and note its tokens and cost.
- A decision worth remembering goes in the CLAUDE.md Decisions log, with a number.
- Commit and push.

## Done when
- [ ] The prompt lives in `prompts/`; no prompt text in Python
- [ ] The call goes through `llm.py` with `feature=` and `max_tokens`
- [ ] Structured output is validated by a Pydantic model
- [ ] Fake-client unit tests pass, ruff is clean
- [ ] One small real call made, cost noted
- [ ] The usage line is visible in the UI
