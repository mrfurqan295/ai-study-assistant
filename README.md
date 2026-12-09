# AI Study Assistant

Upload a PDF, your own notes, or a YouTube link and get a study partner that
answers **only from your material** — with page citations — plus summaries,
flashcards, a quiz, and a live token/latency/cost panel.

Built **without AI frameworks**: no LangChain, no LlamaIndex. The chunking,
embedding, retrieval, prompting, structured output and cost tracking are all
hand-rolled against the plain OpenAI-compatible Chat Completions API, because
learning what those frameworks hide is the point of the project.

> 🚧 Work in progress — Day 2 of 3 done. Demo GIF, live link and eval results land on Day 3.

## What it does

- **Chat with your material.** Answers come only from the document, cite the page
  (`[p. 4]`) or video timestamp (`[12:05]`) they came from, and say
  *"I couldn't find that in your material"* instead of guessing.
- **Summary.** A short overview and a detailed study sheet with page references.
  Long documents are summarised part by part, then combined (map-reduce).
- **Flashcards and quiz.** Generated as JSON, validated with Pydantic, and sent
  back to the model once with the error if they don't validate. Quiz options are
  shuffled in code so the right answer is not always in the same slot.
- **YouTube.** Paste a link; the transcript is cut into one-minute windows. If
  YouTube blocks the request (common on cloud servers), paste the transcript instead.
- **Usage panel.** Tokens, latency and cost for every call, by feature, for this
  session and all time, against a hard budget limit.

## Run it locally (Windows PowerShell)

```powershell
uv venv --python 3.12                 # no uv?  ->  py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1            # blocked? -> Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# CPU-only PyTorch first: ~250 MB instead of the ~2.4 GB CUDA build from PyPI
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

Copy-Item .env.example .env           # then paste your API key into .env
streamlit run app.py
```

Python 3.12 is required: PyTorch and ChromaDB do not reliably support 3.14 yet.

### Enable the secret guard (once per clone)

```powershell
git config core.hooksPath .githooks
```

This refuses any commit whose staged content looks like an API key. `.gitignore`
protects `.env`, but it cannot protect a file that is *meant* to be committed:
`.env.example` is tracked, and only its value can be wrong.

## Checks

```powershell
ruff check .
pytest
python -m study_assistant.usage       # what the LLM calls have cost so far
```

## Tech stack

| Purpose | Choice |
|---|---|
| LLM | `openai` SDK → `gpt-4o-mini` (any OpenAI-compatible provider via `.env`) |
| Embeddings | `sentence-transformers` / `all-MiniLM-L6-v2` — local, free |
| Vector store | ChromaDB (`PersistentClient`) |
| Validation | Pydantic v2 + `pydantic-settings` |
| UI | Streamlit |
| Tests / lint | pytest, ruff |

## Cost

Embeddings run locally and cost nothing. One RAG question is roughly
2,000 input + 300 output tokens ≈ **$0.0005** on `gpt-4o-mini`. A budget guard
in `llm.py` tracks estimated spend in `data/usage_log.jsonl` and refuses new
calls past the configured limit.

## License

MIT
