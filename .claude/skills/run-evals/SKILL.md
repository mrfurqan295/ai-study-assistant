---
name: run-evals
description: Use after changing a prompt, chunking, retrieval settings, the embedding model or the chat model, or when the user asks how good the answers are or wants two setups compared.
---

# Run evals

Lines marked **[project]** name files in the AI Study Assistant; swap in the
equivalent paths when reusing this in another project.

## 1. Before running
- Unit tests first: `ruff check .` and `pytest`. An eval on broken code wastes money.
- Estimate the cost with the `cost-check` skill (here: ~$0.013 per full run **[project]**).
- Smoke run on the real API: `python -m evals.run_eval --limit 3 --tag smoke` **[project]**,
  then delete the smoke file from `evals/results/`.

## 2. Run
```powershell
python -m evals.run_eval                                  # settings from .env  [project]
python -m evals.run_eval --tag <what-changed>             # label the run
python -m evals.run_eval --model gpt-5-nano --tag nano    # same questions, another model
```
To try a setting without editing `.env`, set it for one run only:
```powershell
$env:CHUNK_SIZE_TOKENS=500; python -m evals.run_eval --tag chunks500; Remove-Item Env:CHUNK_SIZE_TOKENS
```
Compare setups by changing **one** thing per run, with everything else equal.

## 3. Compare with the last run
Open the newest two files in `evals/results/` **[project]** and compare their `summary`:
top-1 hit rate, answer accuracy, correct refusals, false refusals, tokens and cost per question.
- Flag any drop. On ~25 questions one question is ~4 points and the judge
  varies by about one question, so a 1-question change is noise until it repeats.
- For every wrong row read `reason` and `retrieved_pages`:
  - `MISS`: retrieval (chunking, embedder, top-k).
  - hit but refused: the similarity threshold or the grounding prompt.
  - hit but wrong: the prompt, the model, or an over-specified reference answer.
- Fix a reference answer only if it asks for more than its question does, and
  say so. Never edit references to raise a score after seeing it.

## 4. Record
- README results table **[project]**: update the "Current" row, or add a row for a comparison.
- CLAUDE.md Decisions log **[project]**: one line with the date, what changed, the before/after numbers.
- Commit the new result file with the code change that caused it.

## Done when
- [ ] Unit tests passed before the run
- [ ] The run's file is in `evals/results/` and the smoke file is deleted
- [ ] Every wrong answer has a stated cause (retrieval, threshold, prompt, model or reference)
- [ ] README table and Decisions log show the new numbers
