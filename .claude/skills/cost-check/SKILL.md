---
name: cost-check
description: Use when the user asks what the project has spent on LLM calls, how much API budget is left, or which feature or model costs the most; and before any run that makes many LLM calls (an eval, a batch of documents, a model comparison).
---

# Cost check

Lines marked **[project]** name files in the AI Study Assistant; swap in the
equivalent paths when reusing this in another project.

## 1. Read the log
The usage log is the only source of truth: one JSON line per LLM call with
`timestamp, feature, model, prompt_tokens, completion_tokens, latency_ms, cost_usd, estimated`.

```powershell
python -m study_assistant.usage        # [project] prints totals, by feature, by model
```

No usage module yet (new project)? Read the JSONL directly. The single-quoted
here-string stops PowerShell from expanding `$` and `{...}` inside the Python:

```powershell
@'
import json, collections
rows = [json.loads(l) for l in open("data/usage_log.jsonl", encoding="utf-8") if l.strip()]
by_feature = collections.Counter()
for r in rows:
    by_feature[r["feature"]] += r["cost_usd"]
print(len(rows), "calls, $%.5f total" % sum(by_feature.values()))
for name, cost in by_feature.most_common():
    print(f"{name:<14} ${cost:.5f}")
'@ | python -
```

Budget limits come from `BUDGET_WARN_USD` / `BUDGET_LIMIT_USD` in `.env.example`
(the user's values may differ; the report prints the ones in use). Never open `.env`.

## 2. Before a big run, estimate it
```
cost = calls x (avg_in x input_price + avg_out x output_price) / 1,000,000
```
- Take `avg_in` / `avg_out` for that feature from the report; prices from `config.py` **[project]**.
- An eval with an LLM judge makes 2 calls per question (answer + judge).
- If the estimate is more than 10% of the budget left, show the number and ask before running.

## 3. Report
Four to six lines, in this order:
1. Spent so far and budget left (`$X of $LIMIT`, percent used).
2. The most expensive feature and model.
3. Anything odd: calls with estimated tokens, unpriced models (logged as $0;
   the report shows their paid-model price), a feature whose average tokens jumped.
4. For a planned run: its estimate and whether it fits.

## Done when
- [ ] Numbers come from the log, not from memory or the conversation
- [ ] Budget left is stated against the limit in use
- [ ] A planned big run has a cost estimate, and the user approved it if it exceeds 10% of what is left
