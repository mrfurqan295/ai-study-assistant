---
name: ship-project
description: Use when a project is ready to release or deploy, before making a repo public, or when the user asks to put the app online (for example on Hugging Face Spaces).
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

## 4. Deploy to Hugging Face Spaces (Docker)
The user does the steps that need their account; Claude prepares the rest.
1. `README.md` starts with Space front matter (`sdk: docker`, `app_port: 7860`) and a `Dockerfile` exists **[project]**.
2. User: create a Space at huggingface.co/new-space, SDK **Docker**, blank template.
3. User: in the Space's Settings add the API key as a **secret** (`LLM_API_KEY`) and
   the public-mode settings as **variables** (`PUBLIC_DEMO=true`, a low `BUDGET_LIMIT_USD`) **[project]**.
   A public app spends the owner's credit: use a separate key with its own spending limit.
4. User: create a Hugging Face access token with **write** scope, then push:
   ```powershell
   git remote add space https://huggingface.co/spaces/<user>/<space>
   git push space main          # username + the token as password
   ```
5. Watch the build log in the Space's **Logs** tab; the first build takes several minutes.

## 5. Smoke-test the live link
- The page loads; **Try the sample notes** (or any small file) indexes.
- One question returns a cited answer with a usage line.
- One summary or quiz works; the sidebar spend moves.
- A second browser does not see the first browser's uploads (public mode).

## Done when
- [ ] Checks pass and no secret is in Git
- [ ] The live link works through the smoke test
- [ ] README has the live link and the user knows what is still a placeholder
