# CLAUDE.md — AI Study Assistant

Project 1 of 3 in my AI engineering learning path (beginner level).
Read this whole file before writing or changing code.

## What this project is

A web app where a student uploads study material (PDF, `.txt`/`.md` notes, or a YouTube link) and gets:

1. **Chat with the material.** Answers come only from the document and cite the page (or video timestamp) they came from.
2. **Summary.** A short version and a detailed version.
3. **Flashcards.** Front/back pairs, returned as validated JSON.
4. **Quiz.** Multiple-choice questions with the correct answer and an explanation, returned as validated JSON.
5. **Usage panel.** Tokens, latency and estimated cost for every LLM call.

The goal is to learn AI engineering fundamentals by building them by hand, then show the result on GitHub and LinkedIn.

## Who you are working with (learning mode)

I am new to AI engineering. Act as a senior AI engineer who is also my mentor.

- **Fast pace: the whole project must be finished in 2–3 days** (see Milestones). Keep moving. Don't over-engineer, and don't build the stretch goals until the core is shipped.
- Before writing code for a new concept (embeddings, chunking, RAG, structured output, etc.), explain it in 2–3 plain sentences and say why we need it. Go deeper only if I ask.
- Work in small steps: one feature at a time, and make sure it works before starting the next. Tell me what you will change before any big edit.
- After each step, tell me how to run or test it myself and what I should see.
- Prefer simple, readable code over clever code. Add short comments where the AI engineering idea matters (for example, why chunks overlap).
- If I ask "explain" or "why", explain. Don't write code unless I ask for it.
- When there is a real trade-off (chunk size, top-k, which model), show me the options and let me decide.
- If I am doing something wrong or outdated, tell me directly.

## Hard rules

- **No AI frameworks.** Do not use LangChain, LlamaIndex, Haystack, CrewAI or similar. Use the `openai` SDK directly. Learning what those frameworks hide is the point of this project.
- **Provider-agnostic.** Only use the OpenAI-compatible Chat Completions API through `openai.OpenAI(base_url=..., api_key=...)`. No provider-specific SDKs. Switching provider must need only `.env` changes.
- **Secrets.** Never hardcode, print or log API keys. Read them from `.env`. `.env` is gitignored; keep `.env.example` up to date with placeholder values.
- **Every LLM call goes through `llm.py`**, so usage and cost tracking is never skipped.
- **Prompts live in `study_assistant/prompts/`** as text files, not as long strings inside Python code.
- **No network calls in tests.** Mock the LLM and embedding clients.
- **Protect the API budget** (see "API budget and keys"). Never switch to an expensive model on your own.
- Ask me before adding a new dependency, and warn me before anything downloads more than 500 MB.

## API budget and keys

- **Main provider: OpenAI, with only $2.20 of prepaid credit.** Every choice must keep costs low.
- **Default chat model: `gpt-4o-mini`** ($0.15 input / $0.60 output per 1M tokens). It supports temperature, streaming and JSON output, which this project needs.
- **Cheaper option: `gpt-5-nano`** ($0.05 / $0.40). It is a reasoning model: its hidden "thinking" tokens are billed as output, and it may reject the `temperature` parameter. Only use it after we test it.
- **Never use flagship or "pro" models** (gpt-5.5, gpt-6 family, etc.) without my explicit OK.
- **Embeddings stay local** (`sentence-transformers`), so they cost nothing. `text-embedding-3-small` ($0.02 per 1M) is only for a later comparison experiment.
- **Rough cost:** one RAG question ≈ 2,000 input + 300 output tokens ≈ $0.0005 on `gpt-4o-mini`. So $2.20 is roughly 4,000 questions. One 20-question eval run with an LLM judge ≈ $0.02.
- **Budget guard:** `llm.py` adds up the estimated spend from `data/usage_log.jsonl`. Above `BUDGET_WARN_USD` it shows a warning; above `BUDGET_LIMIT_USD` it refuses new calls and suggests switching to a free provider (Gemini, Groq, OpenRouter or Ollama) in `.env`.
- **While developing:** test new code with small inputs (a 2–3 page PDF, `max_tokens` limits) before running on big documents. Run full evals only when something changed.
- Prices change. Check https://openai.com/api/pricing before changing the price table in `config.py`.
- **The API key:** I keep my OpenAI key privately, outside this project. Never open, search for, read or copy any file that might contain it. I paste the key into `.env` myself. Never put a key in code, logs, commits, README or this file.

## Tech stack

| Purpose | Choice |
|---|---|
| Language | Python 3.12 (3.14 breaks PyTorch / ChromaDB wheels) |
| LLM API | `openai` SDK → OpenAI `gpt-4o-mini` by default; Gemini, Groq, OpenRouter (free) or local Ollama as backups |
| Embeddings | `sentence-transformers`, runs locally and free (default `all-MiniLM-L6-v2`) |
| Vector DB | ChromaDB (`PersistentClient`, stored in `data/chroma/`) |
| Validation & config | Pydantic v2, `pydantic-settings` |
| PDF parsing | `pypdf` |
| YouTube | `youtube-transcript-api` |
| UI | Streamlit |
| Tests / lint | `pytest`, `ruff` |
| Deploy | Streamlit Community Cloud, free, built from GitHub (API key stored as an app secret); `Dockerfile` kept for other hosts |

## Project structure

Target layout. Create files as features are built, not all at once.

```
.claude/skills/            # project skills Claude builds during this project (see "Skills to build")
app.py                     # Streamlit UI only (entry point)
study_assistant/
  __init__.py
  config.py                # Settings loaded from .env + model price table
  schemas.py               # Pydantic models: Page, Chunk, Citation, Answer, Flashcard, QuizQuestion, Usage
  llm.py                   # chat(), stream_chat(), generate_structured(); retries, usage + cost logging
  ingest.py                # PDF / text / YouTube -> list of pages with metadata
  chunking.py              # split pages into overlapping chunks, keep metadata
  embeddings.py            # embed_texts(), embed_query()
  vector_store.py          # ChromaDB wrapper: add_chunks(), search(), delete_document()
  rag.py                   # retrieve -> build prompt -> answer with citations
  generators.py            # summary, flashcards, quiz
  memory.py                # chat history + trimming to a token budget
  prompts/                 # *.txt prompt templates
evals/
  docs/                    # sample documents the test questions refer to (own notes or public domain)
  questions.jsonl          # hand-written test set (at least 20 questions)
  run_eval.py              # runs the test set and writes a report
  results/                 # one result file per eval run
tests/                     # pytest unit tests
data/                      # uploads, chroma db, usage log (gitignored)
.env.example
requirements.txt
README.md
CLAUDE.md
```

## How it works

**Ingest:** file or URL → `ingest.py` extracts text per page (PDF) or per time window (YouTube) → `chunking.py` splits it into overlapping chunks → `embeddings.py` embeds each chunk → `vector_store.py` stores the vectors with metadata (`doc_id`, `source`, `page` or `start_time`, `chunk_index`).

**Ask:** question → embed the query → top-k search in Chroma, filtered by `doc_id` → `rag.py` builds a prompt with numbered context blocks like `[1] (p. 4) ...` → the LLM answers only from that context and cites block numbers → the UI turns the numbers into page references and shows the source text in an expander.

**Generate:** summary, flashcards and quiz read the document's chunks. For long documents use map-reduce: summarize groups of chunks, then combine the partial summaries. Flashcards and quiz come back as structured output validated with Pydantic.

## Key implementation decisions

- **Chunking:** about 220 tokens per chunk with about 15% overlap (35). The cap comes from the embedding model, not from taste: `all-MiniLM-L6-v2` reads at most 256 tokens and silently truncates the rest, so a 500-token chunk would leave half of itself out of its own vector while the full text still reached the LLM - a retrieval failure with no error message. 220 rather than 250 leaves headroom, because chunking estimates tokens as `len(text)/4` while the model counts WordPiece tokens. A chunk never spans two pages, so every chunk has exactly one page number for citations. Chunk size and overlap come from config; trying different values and measuring them in evals is part of the learning.
- **Retrieval:** cosine similarity, `TOP_K=6` by default (raised from 4 because chunks are smaller, to keep roughly the same amount of context per answer). If the best match is below a similarity threshold, answer "I couldn't find that in your material" instead of guessing.
- **Grounding prompt:** the system prompt says to answer only from the context, cite blocks as `[n]`, and say "I couldn't find that in your material" when the context doesn't contain the answer.
- **Structured output (works across providers):**
  1. Put the JSON schema from `Model.model_json_schema()` in the prompt.
  2. Request `response_format={"type": "json_object"}` when the provider supports it.
  3. Parse with `Model.model_validate_json()`.
  4. On `ValidationError`, retry once and send the validation error back to the model.
  5. After 2 failures, show a friendly error in the UI.
- **Streaming:** chat answers stream token by token (`stream=True`). Structured outputs don't stream.
- **Temperature:** some models (for example, reasoning models like `gpt-5-nano`) reject `temperature`. `llm.py` keeps a small list of such models and leaves the parameter out for them. The UI slider is disabled for those models.
- **Output limits:** always set `max_tokens` (or `max_completion_tokens` for reasoning models) to protect the budget.
- **Chat memory:** keep the conversation in `st.session_state`. Before each call, drop the oldest turns to stay under `HISTORY_TOKEN_BUDGET`. Estimate tokens as `len(text) / 4` and say in a comment that this is an approximation. For now, retrieval uses only the latest question (rewriting follow-up questions is a stretch goal).
- **Usage and cost:** read `response.usage` for prompt and completion tokens. When streaming, request `stream_options={"include_usage": True}`; if the provider doesn't return usage, estimate it and mark it as estimated. Cost uses a price table in `config.py` (USD per 1M input/output tokens, per model). Free tiers cost $0, but also show what the same call would cost on a paid model. Log each call (timestamp, feature, model, tokens in/out, latency in ms, estimated cost) to `data/usage_log.jsonl` and show totals in the sidebar.
- **Embedding truncation guard:** `embeddings.py` compares each text against the model's `max_seq_length` and logs a warning when it is longer. Silent truncation is the hardest kind of bug to find, so the code is made to speak up.
- **Errors:** retry rate-limit (429) and timeout errors with exponential backoff, at most 3 tries. Show clear UI messages for unsupported files, PDFs with no text (scanned images), and YouTube videos without transcripts.
- **YouTube:** transcript requests are often blocked from cloud servers such as Streamlit Community Cloud. If fetching fails, let the user paste the transcript text instead.

## Configuration (.env)

```
# Chat model: OpenAI by default (any OpenAI-compatible provider works)
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=your-key-here           # I paste my real key here myself
LLM_MODEL=gpt-4o-mini

# Budget guard (USD, based on the usage log)
BUDGET_WARN_USD=1.50
BUDGET_LIMIT_USD=2.00

# Free backup providers (model names change often; copy one from the provider's model list):
# Gemini:     LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
# Groq:       LLM_BASE_URL=https://api.groq.com/openai/v1
# OpenRouter: LLM_BASE_URL=https://openrouter.ai/api/v1
# Ollama:     LLM_BASE_URL=http://localhost:11434/v1   (LLM_API_KEY=ollama)

JUDGE_MODEL=gpt-5-mini      # grades evals; a different, stronger model than LLM_MODEL

EMBEDDING_MODEL=all-MiniLM-L6-v2
CHROMA_PATH=data/chroma
CHUNK_SIZE_TOKENS=220            # all-MiniLM-L6-v2 reads only 256 tokens; see Decisions log
CHUNK_OVERLAP_TOKENS=35
TOP_K=6
MIN_SIMILARITY=0.05             # a cost filter, not a relevance filter; see Decisions log
HISTORY_TOKEN_BUDGET=3000
```

## Commands (Windows PowerShell)

```powershell
uv venv --python 3.12               # no uv? -> py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
uv pip install -r requirements.txt  # pins CPU-only torch: ~250 MB, not ~2.4 GB (no uv? -> pip install -r ...)
Copy-Item .env.example .env         # then add your API key to .env (never to .env.example)
git config core.hooksPath .githooks # enable the pre-commit secret guard
streamlit run app.py
pytest
ruff check . --fix
ruff format .
python -m evals.run_eval                    # uses LLM_MODEL from .env
python -m evals.run_eval --model <name>     # run the same test set on another model
```

Before saying a task is done, run `ruff check .` and `pytest`, and tell me what you ran and the result.

## Evaluation

`evals/questions.jsonl` has one JSON object per line:

```json
{"id": "q01", "doc": "sample.pdf", "question": "...", "expected_answer": "...", "expected_pages": [4]}
```

`run_eval.py` reports:

- **Retrieval hit rate:** did at least one retrieved chunk come from an expected page?
- **Answer accuracy:** an LLM judge compares the answer with `expected_answer` and returns `{"correct": bool, "reason": str}`, using `generate_structured()`. A model grading its own answers is biased, so use a stronger `JUDGE_MODEL` when possible.
- **Refusal check:** include at least 3 questions whose answer is not in the document. The correct behaviour is "I couldn't find that in your material".
- **Cost and speed:** average latency, tokens and estimated cost per question.

Save each run to `evals/results/<date>_<model>.json` and print a summary table. The README shows the latest numbers plus at least one comparison (two models, or two chunk sizes).

## Coding conventions

- Type hints everywhere. Use Pydantic models for data that moves between modules.
- Small functions with one job. Logic lives in `study_assistant/`; `app.py` only handles the UI.
- Short docstrings. Comments explain *why*, not *what*.
- Use `logging`, not `print`, inside the package.
- Unit tests for chunking, citation mapping, history trimming, and JSON validation with retry (using a fake LLM client).

## Milestones (2–3 days)

Tick the boxes as work is finished. About 6–8 focused hours per day.

**Day 1: LLM basics + RAG**
- [x] Setup: venv, `requirements.txt`, `.env.example`, `.gitignore`, ruff, pytest, Git repo pushed to GitHub
- [x] `config.py` + `llm.py`: chat call, streaming, retries, usage and cost logging, budget guard (unit tested against a fake client, then verified on the real API)
- [x] Minimal Streamlit chat with a system prompt and a temperature slider
- [x] PDF and text ingestion with page numbers
- [x] Chunking with overlap, plus tests
- [x] Embeddings, ChromaDB storage and search
- [x] Answers with citations, and the "not found" behaviour
- [x] Skill created: `add-llm-feature`

**Day 2: Generation + memory**
- [x] Summary (map-reduce for long documents)
- [x] Flashcards and quiz with structured output, plus retry on invalid JSON
- [x] Chat history with token-budget trimming
- [x] YouTube transcript ingestion, with the paste-transcript fallback
- [x] Usage panel in the sidebar
- [x] Skills created: `cost-check`, `explain-concept`

**Day 3: Evaluate + ship**
- [x] Eval set of 20+ questions and `run_eval.py`
- [x] Compare 2 models or 2 chunk sizes and record the results
- [x] Deploy to Streamlit Community Cloud (moved from Hugging Face Spaces: Docker Spaces are paid now). Live: https://ai-study-assistant-00.streamlit.app/
- [ ] README: problem, demo GIF, live link, architecture diagram (Mermaid), eval results table, tech stack, how to run, lessons learned
- [ ] LinkedIn post with a short demo video
- [x] Skills created: `run-evals`, `ship-project`, `linkedin-post`

**Stretch goals (only after Day 3 is done)**
- [ ] Read photos of handwritten notes with a vision model
- [ ] Local Ollama model vs. cloud model on the eval set
- [ ] Rewrite follow-up questions into standalone questions before retrieval
- [ ] Interactive quiz mode with a score

## Skills to build

As part of this project, Claude creates reusable **Claude Code skills** in `.claude/skills/`. A skill is a folder with a `SKILL.md` file that teaches Claude a repeatable procedure, so the same job is done the same way every time. These skills are part of the portfolio, and I will reuse them in Projects 2 and 3.

**Format:** `.claude/skills/<skill-name>/SKILL.md`, with YAML frontmatter at the top:

```markdown
---
name: run-evals
description: Run the eval suite, compare with the previous run, and update the README results table. Use after changing prompts, chunking, retrieval or the model.
---

# Run evals
1. ...
```

**Rules for skills**
- Create a skill when a multi-step procedure has been done once and will clearly be repeated. Don't create skills for one-off tasks.
- The `description` says *when* to use the skill. Be specific, because Claude uses it to decide when the skill applies.
- Keep each `SKILL.md` short (under ~100 lines): numbered steps, the exact commands, and a "done when" check.
- Write general steps that also work in Projects 2 and 3. Put project-specific details (file names, paths) in clearly marked lines.
- No secrets, keys or private file paths in skills.
- Tell me when you create or change a skill and explain what it does in one sentence. Commit skills to Git like code.

**Planned skills**

| Skill | What it does | When |
|---|---|---|
| `add-llm-feature` | Checklist for any new LLM feature: prompt file in `prompts/`, Pydantic schema, call through `llm.py`, `max_tokens` set, unit test with a fake LLM, eval question added | Day 1 |
| `cost-check` | Reads `data/usage_log.jsonl` and reports total spend, spend by feature and model, and budget left vs. `BUDGET_LIMIT_USD` | Day 2 |
| `explain-concept` | Teaching format: what it is, why we need it, a tiny example from this codebase, a common mistake, one question to check my understanding | Day 2 |
| `run-evals` | Runs `python -m evals.run_eval`, compares with the last file in `evals/results/`, flags any drop, updates the README table and the decisions log | Day 3 |
| `ship-project` | Pre-release checklist: ruff + pytest pass, no secrets in Git, `.env.example` up to date, README complete, deploy to Streamlit Community Cloud, smoke-test the live link | Day 3 |
| `linkedin-post` | Drafts a build-in-public LinkedIn post from the decisions log and eval numbers: hook, what I built, one lesson with a number, demo link | Day 3 |
| `start-ai-project` | Kickoff for Projects 2 and 3: spec sections, copying the reusable kit (`llm.py`, fake LLM, key guard), setup order, build loop, known traps, pause and resume | After Day 3 |

Suggest a new skill if you notice a procedure we keep repeating that isn't on this list.

## Environment notes

- OS: Windows. Give PowerShell commands.
- **Location:** the project must live in a plain local folder on C: (for example `C:\Projects\ai-study-assistant`), **not** inside Google Drive or OneDrive (including `C:\Users\<me>\OneDrive\Documents`). Cloud sync of `.venv/` (thousands of files) and `data/chroma/` (a SQLite database) is very slow and can lock or corrupt files.
- **Backups:** GitHub is the main backup (push after every working step). To copy the project to Google Drive later, copy everything **except** `.venv/`, `data/`, `__pycache__/` and `.env`. They can all be recreated, and `.env` holds the secret key.

## Storage (C: drive)

About 15 GB is free on C:. Nothing is skipped; the full stack is installed.

| What | Location | Approx. size |
|---|---|---|
| Python 3.12 (if not installed yet) | `C:\Users\<me>\AppData\Local\Programs\Python` | ~150 MB |
| `.venv` (all packages, incl. CPU-only PyTorch) | project folder | 1.32 GB (measured) |
| pip download cache | `C:\Users\<me>\AppData\Local\pip\Cache` | 0.5–1 GB (`pip cache purge` clears it) |
| Embedding model (all-MiniLM-L6-v2) | `C:\Users\<me>\.cache\huggingface` | ~90 MB |
| ChromaDB data, uploads, usage log | project `data\` folder | a few MB to ~100 MB |
| Code + Git history | project folder | under 20 MB |
| Git + VS Code (if not installed yet) | Program Files | 0.5–1 GB |
| **Stretch:** Ollama + one small model | `C:\Users\<me>\.ollama` | 3–5 GB (use a ~3B model, ~2 GB; avoid 8B+ models) |

Expected total: about 3–4 GB, or 7–9 GB with Ollama. That leaves at least 6 GB free.

- Run `pip cache purge` after installing packages.
- Never download extra models without asking me first, and state their size.
- Check the size of `.venv` with:
  `"{0:N2} GB" -f ((Get-ChildItem .venv -Recurse -File | Measure-Object Length -Sum).Sum / 1GB)`

## Current status

**Day 1 complete (8/8). Day 2 complete (6/6). Day 3: 4 of 6 done (app is live); README and the LinkedIn post are written and wait only on my demo GIF/video and on posting.**

**Done**

- Day 1: ingestion with page numbers, chunking (220/35), local MiniLM embeddings + ChromaDB, `rag.py` with `[p. N]` citations and not-found, cited chat, skill `add-llm-feature`.
- Day 2: `generators.py` (summary with map-reduce, flashcards, quiz with shuffled options) and Summary / Flashcards / Quiz tabs in `app.py`. Verified on the real API with the sample PDF: about $0.001 per click each. `memory.py` trims chat history to `HISTORY_TOKEN_BUDGET` and the UI says when older turns were left out. YouTube links become 60-second time windows cited as `[12:05]`, with a paste-the-transcript fallback (verified with a real fetch). Sidebar usage panel: this session vs all time, spend by feature, latest calls, paid-model price for free calls; `python -m study_assistant.usage` prints the same as text. Skills `cost-check` and `explain-concept`.
- Sample document: `evals/docs/photosynthesis_notes.pdf` (6 pages of original notes), rebuilt with `python -m evals.make_sample_pdf`.
- Day 3: `evals/questions.jsonl` (24 answerable + 4 refusals over the 6 sample pages) and `evals/run_eval.py` (retrieval hit rate, top-1 hit rate, judged accuracy, refusals, latency, cost). Latest (gpt-4o-mini, judge gpt-5-mini, 220/35/top 6, MIN_SIMILARITY 0.05): top-1 hit 24/24, accuracy 23/24 (96%), refusals 4/4, 0 false refusals, 1.8 s and $0.00048 per question. Comparison with 500/75/top 4 in the Decisions log. Results in `evals/results/`.
- Ship prep: README rewritten (problem, Mermaid diagram, results table, lessons, deploy), `PUBLIC_DEMO=true` shows each visitor only their own documents, **Try the sample notes** button, LinkedIn draft in `docs/linkedin_post.md`, skills `run-evals`, `ship-project`, `linkedin-post`.
- Deploy target moved to Streamlit Community Cloud (2026-12-10): `requirements.txt` pins CPU-only torch (verified to resolve on Linux with both uv and pip, no CUDA packages), `app.py` copies boolean secrets into the environment, README and `ship-project` describe the Cloud steps. `Dockerfile` kept for other hosts (never built: no Docker on this laptop).
- UI polish (2026-12-10): indigo theme and Inter font in `.streamlit/config.toml`, Material icons on tabs and buttons, a welcome screen with how-it-works cards and a main **Try the sample notes** button, a document card (pages, chunks), flashcards as a two-column card grid, quiz questions as cards with a live score bar, stacked usage metrics, model settings folded into one expander, GitHub link in the sidebar.
- Checks: ruff clean, 206 tests pass. Spent so far: about $0.047 against the $2.00 limit.

**Start here next session**

Done by me on 2026-12-10: `MIN_SIMILARITY=0.05` in my `.env` (checked: settings read 0.05), a separate OpenAI key with its own spending limit, and the app created at share.streamlit.io (Python 3.12, secrets `LLM_API_KEY`, `PUBLIC_DEMO = true`, `BUDGET_WARN_USD = 0.40`, `BUDGET_LIMIT_USD = 0.50`).

The app is live at https://ai-study-assistant-00.streamlit.app/ (first build succeeded; the health endpoint answered `ok`). The link is in README and `docs/linkedin_post.md`.

1. Me: run the `ship-project` smoke test in a browser (Claude's browser tool was not connected): sample notes index, one cited answer with a usage line, one summary or quiz, and a second browser does not see the first one's uploads.
2. Me: record the demo GIF/video and save the GIF as `docs/demo.gif`; Claude: put it in README.
3. Me: post on LinkedIn from `docs/linkedin_post.md` with the video. Then tick the README and LinkedIn boxes.

**Still to do**

- Smoke test, demo GIF/video, then publish the post.

**Open problems**

- A public app spends my OpenAI credit, and `data/usage_log.jsonl` (the budget guard's count) resets whenever the app restarts, because Streamlit Cloud's disk is temporary. Decided: a separate OpenAI key with its own spending limit as the app secret, plus a low `BUDGET_LIMIT_USD`.
- Claude: keep this section short and current (what's done, what's next, open problems).

## Decisions log

Record important choices with a one-line reason and, when possible, a number. These become the "lessons learned" in the README and LinkedIn posts.

- 2026-12-08: chunk size 500 → 220 tokens, overlap 75 → 35, TOP_K 4 → 6. `all-MiniLM-L6-v2` reads only 256 tokens, so 500-token chunks had roughly half their text excluded from their own embedding - invisible, because the full chunk still reached the LLM. Rejected alternative: keep 500 and switch to `bge-small-en-v1.5` (512 tokens, ~130 MB, better MTEB retrieval), held back as the Day 3 comparison experiment because it needs query prefixes that are easy to forget. Smaller chunks also sharpen citations and dilute each vector less.
- 2026-12-08: Python 3.12 instead of the installed 3.14: PyTorch and ChromaDB wheels are unreliable on 3.14.
- 2026-12-08: CPU-only PyTorch from the PyTorch CPU index. PyPI's default Windows wheel is the CUDA build, ~2.4 GB vs ~250 MB, and the embedding model runs on CPU anyway.
- 2026-12-09: pinned every requirement to the version actually installed, with a major-version cap. Loose `>=` bounds had resolved far ahead of what the plan assumed (openai 1.40 -> 3.66, chromadb 0.5 -> 1.5), so a fresh clone could have got an untested set.
- 2026-12-09: added `.githooks/pre-commit`, which blocks a commit whose staged content matches an API-key shape. A real OpenAI key did reach `.env.example`, where `.gitignore` is powerless because that file is meant to be committed. Caught before any commit, so history stayed clean and nothing was ever pushed; the key was still treated as leaked and rotated.
- 2026-12-09: each answer's `Usage` is stored in chat history instead of being drawn once. The per-call token and cost line was wiped by the `st.rerun()` that refreshes the sidebar total, so the project's headline feature silently did not work. Unit tests could not see it; driving the UI with Streamlit's `AppTest` found it in one run, and 9 of the 44 tests now cover it.
- 2026-12-09: `llm.py` drops optional parameters a provider refuses (`response_format`, `stream_options`) and remembers the refusal, instead of failing the call. Keeps "provider-agnostic" true for providers with partial OpenAI compatibility.
- 2026-12-09: measured the 220-token chunk choice with the model's own tokenizer: on the sample PDF the longest chunk is 225 WordPiece tokens against the 256 limit, while the `len/4` estimate said 219. The estimate ran ~3% low, so the headroom was needed and is enough.
- 2026-12-09: below `MIN_SIMILARITY` the app answers "I couldn't find that" without calling the LLM, so an off-topic question costs $0 (World Cup: best match 0.11). Above it the grounding prompt still has to hold: "steps of glycolysis" scored 0.46, reached gpt-4o-mini, and was correctly refused although the model knows the answer.
- 2026-12-09: the model cites context block numbers `[n]`, never page numbers; code maps numbers to pages. A model asked for pages can invent one; a number outside 1..TOP_K is simply dropped. Citation numbers are 1-2 digits so a year like `[2024]` is not taken for one.
- 2026-12-09: the Chroma collection is named after the embedding model and chunk settings (`chunks-all-minilm-l6-v2-220-35`). Vectors from two models compared with each other raise no error, they return nonsense; with this naming, changing `.env` starts a fresh index instead.
- 2026-12-09: `.gitattributes` marks `*.pdf` binary. The sample PDF is pure ASCII, so with `core.autocrlf=true` Git treated it as text and would have rewritten LF as CRLF on checkout, shifting the byte offsets every PDF depends on. Git's warning on commit was the only sign.
- 2026-12-09: the sample document is 6 pages of original notes written for this project, one topic per page, generated by a 150-line stdlib script (`evals/make_sample_pdf.py`). No copyright question for a public repo, and every eval question has exactly one right page.
- 2026-12-09: the fixture that skips retry backoff now patches `llm.time`, not `sleep` on the time module. `monkeypatch.setattr(llm.time, "sleep", ...)` reaches the one shared `time` module, so nothing in the whole process slept - including Streamlit's `AppTest`, which uses `time.sleep` to hand the GIL to the thread running the app script. The main thread spun instead, starved that thread, and the first UI test failed with a 30 s timeout that accused `app.py`, where nothing was wrong. Scoping the patch to llm's own namespace fixed it and cut the suite from 35 s to 18 s.
- 2026-12-09: flashcards and quiz questions cite a `location` label (`p. 3` or `12:05`) that code checks against the document's own labels, instead of a page number. A page number has no meaning for a video, and a label the document does not have is dropped rather than shown: a wrong page reference sends the student looking for something that is not there.
- 2026-12-09: quiz options are shuffled in code after validation, and the prompt forbids "option B"-style explanations. Models tend to put the right answer in the same slot, which teaches the student the pattern instead of the material; a fixed letter in the explanation would point at the wrong option after the shuffle.
- 2026-12-09: first real run of the generators on the 6-page sample: summary 3,259 in / 923 out tokens in 14.6 s ($0.00104, one call because the document is under the 6,000-token map-reduce threshold); 10 flashcards $0.00099; 5 quiz questions $0.00092. Structured output does not stream, so 10-15 s behind a spinner is the price of validated JSON.
- 2026-12-09: chat history is trimmed newest-first to `HISTORY_TOKEN_BUDGET` (3,000 tokens), whole messages only, and never opens with an answer whose question was dropped. History holds the student's plain questions and the cited answers, not the old context blocks: those are retrieved fresh for each question, so carrying them would add ~1,300 stale tokens per turn.
- 2026-12-09: a YouTube transcript is cut into 60-second windows that act as pages, so chunking, retrieval and citations needed no change: a citation simply reads `[12:05]`. A minute of speech is ~150 words, about one 220-token chunk; 30 s windows would make half-size chunks (a chunk never crosses a page), 120 s windows would blur the timestamp. English transcripts only, because the MiniLM embedder is English-trained.
- 2026-12-09: the paste fallback reads YouTube's "Show transcript" panel as copied, including the screen-reader lines it adds ("1 minute, 5 seconds"), so timestamps survive even when YouTube blocks the server. Text without timestamps falls back to page-sized pieces like a notes file.
- 2026-12-09: the embedding model now loads with `local_files_only=True` and downloads only when it is not cached. By default sentence-transformers asks the Hugging Face Hub about every file on each load; on a slow connection the first question of an eval took 131 s, of which 2.6 s was the LLM call. Load time: 129 s -> 35 s (24 s with the hub fully offline, the rest is importing PyTorch). The eval also loads the model before its clock starts, so latency measures questions, not start-up.
- 2026-12-09: the eval reports top-1 hit rate next to top-k hit rate. The sample has 16 chunks and TOP_K=6 retrieves over a third of the document, so "some retrieved chunk is from the right page" is near 100% whatever the settings; "the best-ranked chunk is" is not, which is what makes a chunk-size or embedder comparison show a difference.
- 2026-12-09: evals are graded by gpt-5-mini ($0.25 / $2.00 per 1M, checked on OpenAI's pricing page), not by the model being graded. The same q03 answer passed when gpt-4o-mini graded itself and failed under gpt-5-mini. A stricter judge also exposed over-specified reference answers, so the judge prompt now defines a key fact as one the question asks for; references were fixed only before the baseline, never after seeing its scores. Judging costs ~$0.0003 per answer.
- 2026-12-09: reasoning models get 1,000 tokens of output headroom and `reasoning_effort="low"`. Their hidden thinking comes out of the same cap as the reply, so the judge's 150-token cap could be spent on thinking alone and return nothing. Measured: the judge used 63-299 output tokens per grade.
- 2026-12-09: chunk-size comparison on the 24 answerable questions, gpt-4o-mini, judge gpt-5-mini. 220/35/top 6: top-1 hit 100%, accuracy 88%, 1 false refusal, 1,181 input tokens and $0.00044 per question. 500/75/top 4 (the original plan): top-1 hit 96%, accuracy 83%, 2 false refusals, 1,672 tokens (+42%) and $0.00053 (+20%). The new miss is exactly the predicted one: Engelmann's experiment sits at the end of page 2, past the 256 tokens MiniLM reads, so it was in no vector at all. Smaller chunks were better on every number and cheaper. Small set: one question is 4 points.
- 2026-12-09: a similarity threshold is a cost filter, not a relevance filter. "What are grana?" (a real question; a rare word and three words long) scored 0.067 while "Who won the 2018 FIFA World Cup?" scored 0.124, and the right chunk still ranked first. Ranking works when absolute scores do not; the grounding prompt, not the threshold, is what keeps answers on the material.
- 2026-12-09: MIN_SIMILARITY 0.3 -> 0.05. Same set, same models: accuracy 21/24 -> 23/24, false refusals 1 -> 0 ("What are grana?" answered), refusals still 4/4 because the off-topic question now reaches the LLM and the grounding prompt refuses it, for ~$0.0002. Cost per question $0.00044 -> $0.00048. q23 also flipped to correct although nothing that affects it changed: the judge is a reasoning model run without temperature, so on 24 questions treat +-1 question (4 points) as noise.
- 2026-12-09: `PUBLIC_DEMO=true` on the Space shows each visitor only the documents they added, and "Remove" only hides a document for that visitor. A deployed app has one shared Chroma index, so without it visitor B would see visitor A's uploaded notes in the document list.
- 2026-12-10: deploy on Streamlit Community Cloud instead of Hugging Face Spaces. Docker Spaces need a paid plan now; Streamlit Cloud is free, builds straight from the GitHub repo, and needs no Dockerfile. The `Dockerfile` stays for any other container host. Costs of the switch: the disk is temporary (uploads, index and usage log reset on restart), and the first visitor waits for the 90 MB embedding model instead of it being baked into an image.
- 2026-12-10: CPU-only torch is pinned in `requirements.txt` (`torch==2.15.0+cpu` with `--find-links https://download.pytorch.org/whl/cpu/torch/`). Without it, a Linux install resolves PyPI's torch plus 19 CUDA packages (nvidia-*, cuda-*, triton). `--extra-index-url` was tried first and failed outright: uv, which Streamlit Cloud installs with, takes each package from the first index that has it, and PyTorch's index holds an old `idna` that conflicts with `openai`. The find-links page lists torch wheels only, so everything else still comes from PyPI. Checked with `uv pip compile` and a pip dry run for Linux: 123 packages, no CUDA.
- 2026-12-10: `app.py` copies top-level secrets into the environment before the first `get_settings()`. Streamlit exports secrets as environment variables only when they are text or numbers, so the TOML boolean `PUBLIC_DEMO = true` would silently never arrive and every visitor would see everyone's uploads. Found by reading Streamlit's `secrets.py`, not by a failure; a test now loads a real secrets file through Streamlit's loader, and another fails if the copy is removed.
- 2026-12-10: the UI is styled only through Streamlit's own theme file and element options (icons, bordered containers, badges, metric borders), with no custom CSS. CSS would target Streamlit's internal class names, which change between releases, so a routine upgrade could silently break the look. Checked by eye, not just by tests: headless Edge driven over the DevTools protocol took screenshots of every tab against a canned OpenAI-compatible server, so the check cost $0 and touched neither the real key nor the usage log. That caught three things AppTest cannot: usage metrics cut off in the narrow sidebar ("$0..."), the summary's own `##` headings outranking its section title, and PDF line breaks making the sources hard to read.
