# AI Study Assistant

Upload a PDF, your own notes, or a YouTube link and get a study partner that
answers **only from your material**, citing the page (`[p. 4]`) or timestamp
(`[12:05]`) of every fact, plus summaries, flashcards, a quiz and a live
token / latency / cost panel.

Built **without AI frameworks**: no LangChain, no LlamaIndex. Chunking,
embeddings, retrieval, prompting, structured output, evals and cost tracking
are written by hand against the plain OpenAI-compatible Chat Completions API,
because learning what those frameworks hide is the point of the project.

**Live demo:** [ai-study-assistant-00.streamlit.app](https://ai-study-assistant-00.streamlit.app/) (click **Try the sample notes**) · **Demo:** _GIF added after recording_

<!-- Demo GIF goes here: ![demo](docs/demo.gif) -->

## The problem

General chatbots answer study questions from their own memory: fluent,
uncheckable, and sometimes wrong. A student revising for an exam needs answers
from *their* course material, with a page to check, and an honest
"I couldn't find that" when the notes don't cover it.

## What it does

- **Chat with your material.** Grounded answers with page or timestamp
  citations, streamed token by token, and a refusal instead of a guess.
- **Summary.** A short overview and a detailed study sheet with page
  references. Long documents are summarised part by part, then combined (map-reduce).
- **Flashcards and quiz.** Generated as JSON, validated with Pydantic, and sent
  back to the model once with the error if they don't validate. Quiz options
  are shuffled in code so the right answer is not always in the same slot.
- **YouTube.** A link becomes one-minute transcript windows. If YouTube blocks
  the request (common on cloud servers), paste the transcript instead.
- **Usage panel.** Tokens, latency and cost of every call, by feature, for this
  session and all time, against a hard budget limit.

## How it works

```mermaid
flowchart LR
    subgraph Ingest
        A["PDF, notes or<br/>YouTube link"] --> B["ingest.py<br/>pages or 60 s windows"]
        B --> C["chunking.py<br/>220 tokens, 35 overlap"]
        C --> D["embeddings.py<br/>MiniLM, runs locally"]
        D --> E[("ChromaDB")]
    end
    subgraph Ask
        Q["Question"] --> S["Top-6 search<br/>in this document"]
        E --> S
        S --> P["rag.py<br/>numbered context blocks"]
        P --> L["llm.py<br/>gpt-4o-mini"]
        L --> R["Answer with<br/>page citations"]
    end
    E --> G["generators.py<br/>summary, flashcards, quiz"]
    G --> L
    L --> U[("usage_log.jsonl<br/>tokens, latency, cost")]
```

- The model is shown only the few chunks that match the question, numbered
  `[1]..[6]`, and must cite those numbers. Code turns `[2]` into `[p. 4]`, so a
  page reference can never be invented.
- **Every** LLM call goes through `llm.py`: retries with backoff, usage and cost
  logging, the budget guard, and fallbacks for providers that refuse an
  optional parameter. Switching to Groq, Gemini, OpenRouter or Ollama is an
  `.env` change.

## Results

28 hand-written questions on a 6-page sample document
([`evals/questions.jsonl`](evals/questions.jsonl)): 24 answerable, 4 the notes
cannot answer. Answers by `gpt-4o-mini`, graded by `gpt-5-mini` (a different,
stronger model, so nothing grades itself). Retrieval and refusals are checked by
code. Full results are in [`evals/results/`](evals/results/).

| Setup | Top-1 hit | Accuracy | Correct refusals | False refusals | Input tokens / q | Cost / q |
|---|---|---|---|---|---|---|
| **Current**: 220-token chunks, top 6, min similarity 0.05 | 24/24 | **23/24 (96%)** | 4/4 | 0 | 1,275 | $0.00048 |
| Same, min similarity 0.3 | 24/24 | 21/24 (88%) | 4/4 | 1 | 1,181 | $0.00044 |
| Original plan: 500-token chunks, top 4, min similarity 0.3 | 23/24 | 20/24 (83%) | 4/4 | 2 | 1,672 | $0.00053 |

A full eval run costs about $0.013 and takes under a minute. With 24 questions,
one question is 4 points, and the judge varies by about one question between
runs, so read small differences with care.

## Lessons learned

1. **The embedding model sets the chunk size, silently.** `all-MiniLM-L6-v2`
   reads 256 tokens and drops the rest without an error. With 500-token chunks
   the one new miss was a fact at the end of a page, which was in no vector at
   all. Smaller chunks were better on every number and used 42% fewer tokens.
2. **A similarity threshold is a cost filter, not a relevance filter.**
   "What are grana?" matched its correct chunk at 0.067, *lower* than
   "Who won the 2018 World Cup?" at 0.124. Lowering the threshold to 0.05 took
   accuracy from 88% to 96%; the grounding prompt still refused all 4
   unanswerable questions.
3. **Don't let a model grade itself.** The same answer passed when gpt-4o-mini
   graded its own work and failed under gpt-5-mini.
4. **Reasoning models think inside your output cap.** Their hidden tokens come
   out of `max_completion_tokens`; a 150-token cap can be spent on thinking and
   return nothing. They get 1,000 tokens of headroom and `reasoning_effort="low"`.
5. **UI tests catch what unit tests can't.** The per-answer cost line vanished
   on the rerun that refreshed the sidebar. Every unit test passed;
   Streamlit's `AppTest` found it in one run.
6. **Measure before believing a number.** The first eval question took 131 s,
   of which 2.6 s was the LLM: the rest was the embedding library checking the
   network for a model already on disk. Loading from the local cache first
   cut it to 35 s.
7. **Check how settings reach the deployed app.** Streamlit Cloud turns secrets
   into environment variables, but skips booleans: `PUBLIC_DEMO = true` would
   never have arrived, and every visitor would have seen everyone's uploads.
   A test now loads a real secrets file through Streamlit's own loader.

Building and evaluating the whole project cost about **$0.05** of API credit.

## Run it locally (Windows PowerShell)

```powershell
uv venv --python 3.12                 # no uv?  ->  py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1            # blocked? -> Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
uv pip install -r requirements.txt    # no uv?  ->  pip install -r requirements.txt

Copy-Item .env.example .env           # then paste your API key into .env
streamlit run app.py
```

Python 3.12 is required: PyTorch and ChromaDB do not reliably support 3.14 yet.
`requirements.txt` pins the CPU-only PyTorch wheel (~250 MB instead of the
~2.4 GB CUDA build), on Windows and Linux alike.
No document at hand? Click **Try the sample notes** in the sidebar.

### Enable the secret guard (once per clone)

```powershell
git config core.hooksPath .githooks
```

This refuses any commit whose staged content looks like an API key. `.gitignore`
protects `.env`, but it cannot protect a file that is *meant* to be committed,
such as `.env.example`.

## Checks, costs and evals

```powershell
ruff check .
pytest                                # 200+ tests, no network: the LLM and embedder are faked
python -m study_assistant.usage       # what the LLM calls have cost so far
python -m evals.run_eval              # the eval set, ~$0.013 per run
python -m evals.run_eval --model gpt-5-nano --tag nano   # same questions, another model
```

## Deploy (Streamlit Community Cloud)

Free, straight from this GitHub repo, no Docker:

1. At [share.streamlit.io](https://share.streamlit.io), **Create app**: this
   repo, branch `main`, main file `app.py`.
2. Under **Advanced settings**, choose Python **3.12** and paste the secrets:

   ```toml
   LLM_API_KEY = "your-key-here"   # a separate key with its own spending limit
   PUBLIC_DEMO = true              # each visitor sees only the documents they added
   BUDGET_WARN_USD = 0.40
   BUDGET_LIMIT_USD = 0.50
   ```

3. Deploy. The first build takes a few minutes, and the first document also
   downloads the 90 MB embedding model once.

Secrets reach the app as environment variables, so the code reads them exactly
as it reads `.env`; `app.py` adds the booleans that Streamlit leaves out. After
changing a secret, **Reboot** the app, because settings are read once per process.

The app's disk is temporary: uploads, the index, and the usage log that the
budget guard counts all reset when the app restarts. The spending limit on the
key itself is the guard that survives. A [`Dockerfile`](Dockerfile) is included
for hosts that run containers.

## Tech stack

| Purpose | Choice |
|---|---|
| LLM | `openai` SDK → `gpt-4o-mini` (any OpenAI-compatible provider via `.env`) |
| Eval judge | `gpt-5-mini` |
| Embeddings | `sentence-transformers` / `all-MiniLM-L6-v2`, local and free |
| Vector store | ChromaDB (`PersistentClient`) |
| Validation | Pydantic v2 + `pydantic-settings` |
| Ingestion | `pypdf`, `youtube-transcript-api` |
| UI | Streamlit |
| Tests / lint | pytest (with Streamlit `AppTest`), ruff |
| Deploy | Streamlit Community Cloud (a `Dockerfile` for other hosts) |

## License

MIT
