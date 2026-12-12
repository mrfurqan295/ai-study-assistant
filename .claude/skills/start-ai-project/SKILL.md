---
name: start-ai-project
description: Use when starting a new AI or LLM app from an idea or an empty folder, when writing its CLAUDE.md spec or setting up its repo, and when pausing or resuming a multi-day build between sessions.
---

# Start an AI project

The bugs that cost the most time raise no error. Each step here makes one kind
of silent failure visible before anything is built on top of it.

Lines marked **[project]** name files in the AI Study Assistant; swap in the
equivalent paths when reusing this in another project.

## 1. Spec before code
Write `CLAUDE.md` with these sections, in this order:
1. **What it is:** who uses it, the features, the goal.
2. **Working mode:** pace, how much to explain, language for chat and for repo files.
   Ask if unknown: Claude's memory of these stays with the old folder.
3. **Hard rules:** frameworks, secrets, what needs asking first.
4. **Budget:** limit in USD, default model, cost of one typical action.
5. **Stack, file layout, `.env` settings.**
6. **Milestones:** checkboxes grouped by day, each one testable.
7. **Current status**, then **Decisions log** (date, choice, reason, a number).

Then check three things against their official pages:
- **Sizes fit their readers:** chunk size vs the embedder's max tokens, prompt vs context window.
- **The host is free for this kind of app** today, and what it resets on restart.
- **Model prices**, for the price table.

Ask about open choices in one message: 2-3 options each, your recommendation first.

## 2. Copy the kit
Cost tracking, budget guard, retries, structured output, fake LLM and key guard
already work. Run inside the new folder:
```powershell
$old = "C:\path\to\last-project"; $oldPkg = "study_assistant"; $pkg = "my_app"   # [project]
git init --initial-branch=main
New-Item -ItemType Directory -Force "$pkg\prompts", tests, .claude | Out-Null
Copy-Item "$old\.githooks", "$old\.gitignore", "$old\.gitattributes", "$old\pyproject.toml", "$old\requirements.txt", "$old\.env.example" . -Recurse -Force
Copy-Item "$old\.claude\skills" .claude -Recurse -Force
"__init__", "config", "schemas", "llm", "usage", "embeddings" | ForEach-Object { Copy-Item "$old\$oldPkg\$_.py" $pkg }
Copy-Item "$old\$oldPkg\prompts\__init__.py", "$old\$oldPkg\prompts\json_*.txt" "$pkg\prompts"
"__init__", "conftest", "test_config", "test_llm", "test_usage", "test_embeddings" | ForEach-Object { Copy-Item "$old\tests\$_.py" tests }
Get-ChildItem $pkg, tests -Recurse -Filter *.py | ForEach-Object {
    [IO.File]::WriteAllText($_.FullName, [IO.File]::ReadAllText($_.FullName).Replace($oldPkg, $pkg)) }
```
Get the copied tests green (step 3) before trimming. Then fit it to the new project:
the name in `pyproject.toml`, packages in `requirements.txt`, settings in `config.py`
and `.env.example`, the paths in the copied skills. No retrieval? Remove `embeddings.py`,
its test and its fixture in `conftest.py` together.

## 3. Set up, in this order
1. **Key guard, before the first commit.** Prove that it blocks:
   ```powershell
   git config core.hooksPath .githooks
   git add .githooks; git update-index --chmod=+x .githooks/pre-commit
   "KEY=sk-" + ("a" * 30) | Out-File -Encoding ascii fake.txt
   git add fake.txt; git commit -m "must be blocked"; $LASTEXITCODE    # must print 1
   git rm -q --cached -f fake.txt; Remove-Item fake.txt
   ```
2. **Python:** `uv venv --python 3.12`, activate, `uv pip install -r requirements.txt`. Say the
   download size first if it is over 500 MB. Check the installed versions (`uv pip list`; a uv
   venv has no pip) and their real signatures, then pin to them with a major-version cap.
3. **`.env`:** Claude creates it, so the key has only one place to go. The user pastes the key
   into `.env`, never `.env.example`. Claude does not open `.env` after that.
   ```powershell
   if (-not (Test-Path .env)) { Copy-Item .env.example .env }
   ```
4. **Checks, then GitHub:** `ruff check . ; ruff format --check . ; pytest`. The user runs
   `gh auth login`, then `gh auth setup-git`. Ask public or private, scan, create the repo,
   push. Scan with commands that print names, never the key itself:
   ```powershell
   git grep -lE "sk-[A-Za-z0-9_-]{20,}"; git log --all --oneline -G"sk-[A-Za-z0-9_-]{20,}"
   ```

## 4. Build loop, one feature at a time
1. New concept: use `explain-concept`. Feature calls an LLM: use `add-llm-feature`.
2. Write the code and its tests with the LLM faked.
3. Undo the fix on purpose: the new test must fail. Put the fix back.
4. Make one small real call; note its tokens and cost.
5. Use the app as a user would: Streamlit's `AppTest` for behaviour, a screenshot per screen for layout.
6. Run the checks, log the decision with its number, commit, push.

Tick a milestone only when the feature is tested, wired into the app and pushed.
Later: `cost-check` before any big run, `run-evals` once answers work, then `ship-project` and `linkedin-post`.

## 5. Known traps
| Symptom | Cause | Fix |
|---|---|---|
| Search misses text that is in the document | Chunk longer than the embedder reads | Keep chunks ~15% under its limit; log a warning |
| A real question gets "not found" | Short questions with rare words score low | Low threshold (0.05 for MiniLM); let the prompt refuse |
| First question takes minutes | Library checks the model hub online | `local_files_only=True` first, download only if missing |
| A result vanishes after it is shown | `st.rerun()` wipes what was drawn once | Store it in `st.session_state`, draw from there |
| UI tests time out at random | A test patched `time.sleep` for the whole process | Patch the name inside your own module only |
| Test passes alone, fails in the suite | A setting leaked between tests | Set every setting and data path in one autouse fixture |
| `UnicodeEncodeError: 'charmap'` | Windows console is not UTF-8 | `$env:PYTHONIOENCODING = "utf-8"` |
| `\n` or `\t` became real characters in code | Edited through a generated script | Use the Edit tool |
| A failed command looks fine | `cmd \| tail` returns tail's exit code | Read the exit code without a pipe |
| Screenshot shows only a loading skeleton | Taken before the app connected | Wait for known text; use a fake LLM server ($0) |

## 6. Pause and resume
**Pausing** (also when battery, internet or context is running out): commit and push tested work.
Push untested work to a `wip-<feature>` branch. In Current status write **Start here next session**:
numbered steps, each marked "Me" or "Claude".

**Resuming:** read CLAUDE.md, then check it against `git status`, `git log --oneline -5`, the tests
and the real files. Report any difference before building.

## Done when
- [ ] CLAUDE.md has all seven sections and no open choice blocks the first feature
- [ ] The kit's tests pass under the new package name
- [ ] A fake key was blocked; `.env` exists and is ignored by Git
- [ ] The first checkpoint is pushed, and Current status says where the next session starts
