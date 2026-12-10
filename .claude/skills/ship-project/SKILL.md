---
name: ship-project
description: Use when a project is ready to release or deploy, before making a repo public, or when the user asks to put the app online (for example on Streamlit Community Cloud).
---

# Ship a project

Lines marked **[project]** name files in the AI Study Assistant; swap in the
equivalent paths when reusing this in another project.

## 1. Code is clean
```powershell
ruff check . ; ruff format --check . ; pytest
```
All three pass, or stop here.

## 2. No secrets anywhere
```powershell
git ls-files | Select-String -Pattern '^\.env$'                       # must print nothing
git log -p --all | Select-String -Pattern 'sk-[A-Za-z0-9_-]{20,}' | Select-Object -First 3   # must print nothing
```
- `.env` is in `.gitignore` and `.dockerignore`.
- `.env.example` lists every setting the code reads, with placeholder values only.
- Never open `.env` to check it; check the code and the example file instead.
- A key found in history counts as leaked: rotate it first, then clean up.

## 3. Docs are complete
README has: the problem, what it does, live link, demo GIF, architecture diagram,
eval results table, how to run, lessons learned with numbers, tech stack.
Placeholders left for the live link or GIF are listed for the user.

## 4. Deploy to Streamlit Community Cloud
Free, built straight from the GitHub repo, no Docker. The user does the steps
that need their account; Claude prepares the rest.
1. Claude: check that `requirements.txt` resolves on Linux with CPU-only torch:
   ```powershell
   uv pip compile requirements.txt --python-platform linux --python-version 3.12 -q -o "$env:TEMP\linux.txt"
   Select-String -Path "$env:TEMP\linux.txt" -Pattern '^(torch|nvidia|triton)'   # only torch==...+cpu
   ```
   Get PyTorch's CPU wheels with `--find-links`, never `--extra-index-url`: the
   Cloud installs with uv, which takes each package from the first index that
   has it, and PyTorch's index holds stale copies of common packages.
2. Claude: check that every setting reaches the code. Top-level secrets become
   environment variables if they are text or numbers; booleans do not, so the
   app copies them itself **[project: `export_secrets_to_env()` in `app.py`]**.
3. User: at share.streamlit.io, **Create app**: repo, branch `main`, main file `app.py` **[project]**.
4. User: **Advanced settings**: Python **3.12**, then paste the secrets as TOML **[project]**:
   ```toml
   LLM_API_KEY = "..."       # a separate key with its own spending limit
   PUBLIC_DEMO = true
   BUDGET_WARN_USD = 0.40
   BUDGET_LIMIT_USD = 0.50
   ```
   A public app spends the owner's credit, and its disk (so any local usage
   log) resets on restart: the key's own spending limit is the real guard.
5. Watch the build log (**Manage app**, bottom right); the first build takes
   several minutes. After changing a secret, **Reboot** the app.

Other hosts: the `Dockerfile` runs anywhere containers do **[project]**.

## 5. Smoke-test the live link
- The page loads; **Try the sample notes** (or any small file) indexes.
- One question returns a cited answer with a usage line.
- One summary or quiz works; the sidebar spend moves.
- A second browser does not see the first browser's uploads (public mode).

## Done when
- [ ] Checks pass and no secret is in Git
- [ ] The live link works through the smoke test
- [ ] README has the live link and the user knows what is still a placeholder
