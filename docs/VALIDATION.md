# Validation Run Log & Test Tracking

This document logs all verification checks, commands executed, and empirical test results throughout the project.

## 2026-12-31 | Security hardening, validation, UI fixes, and Phase 9 sign-off

Linux (Ubuntu 24.04), Python 3.12.16, Node 22.23.5, commit `3726111` (merge of `fix/security-validation-and-ui-hardening` `24ed574`). Procedural checks assisted by automated test runners and SAST/dependency scanners. **All Phases 0–9 approved complete by the Project Lead on 2026-12-31.**

- [x] **Model handoff:** `.venv/bin/python scripts/verify_handoff.py` exited `0` (all required artifacts present, mock inference finite: `16.35% → 17.01%`).
- [x] **Backend & ML tests:** `.venv/bin/python -m pytest tests -v` — **`97 passed` in `15.42s`** (includes 13 new security/hardening regression tests in `tests/test_security_hardening.py`).
- [x] **Security & dependency scans:**
  - `uvx bandit -r backend/ src/ scripts/ -ll -q -f txt` — **0 Medium / 0 High** (all 4 `torch.load` calls in training/verification scripts updated to `weights_only=True`).
  - `npm audit` — **0 vulnerabilities** (prod + dev).
  - `uvx pip-audit --path .venv/lib/python3.12/site-packages` — **0 known vulnerabilities** (`torch==2.16.0+cpu` skipped because `+cpu` local tag is not on PyPI).
  - Tracked secret scan (`git grep` + `test_no_hardcoded_secrets`) — **PASS**.
- [x] **Live API & header verification:** FastAPI (`:8000`) verified across all 19 routes (`server` header removed; security headers present; HSTS HTTPS-only; body-size cap `413` and rate limit `429` verified in pytest; `Temp_5cm=1000`, `Precipitation=1e30`, mixed TZ offsets, oversized `config_id`, forged/unbounded rolling history, and static `404`s all verified). Next.js (`:3000`) verified (`X-Powered-By` removed; security headers present).
- [x] **Frontend checks & Playwright E2E:** `npm run lint && npm run typecheck && npm run build && npm test` — **0 warnings, 0 TS errors, production build succeeded, `5 passed` in `35.1s`** on Chromium (`:3137` / `:8137`).
- [x] **Live browser QA (`1280×712`):** `Model Comparison` tables fit cleanly with `Onset Recall (N=11,152)` visible and 4-decimal formatting, `+48h` chart label unclipped, `"24h scalar forecast:"` clarified, `HIST-004-WETTING` preview preserved across profile switches, `"Simulation Blocked"` placeholder verified, and 0 console errors.
- [ ] **Raw dataset check (`scripts/verify_observed.py --raw-dir data/raw`):** **BLOCKED** in this clone because `data/raw/` contains only `.gitkeep` (annual CSVs are git-ignored; last verified locally on Windows on 2026-12-28 below).
- [ ] **Postman / Newman CLI:** **NOT RUN** (CLI not installed in this VM; API collection checks executed via Python HTTP probe and `curl`).

---

## 2026-12-28 | Local audit and verification

Windows, Python 3.13.11 and Node 22.16.0. These are procedural self-reviews. The Phase 6 gate remains open pending Project Lead review.

- [x] Code and test review. The handoff check passed and all 84 Python tests passed, including 19 new regression tests.
- [x] Data and ML review. Checked the source archive, sampling intervals, missing readings, split boundaries and training-only scaling. Evaluated unchanged checkpoints on 51,573 complete test windows. See [measured results](observed_metrics.json). Earlier evaluations used different window selection.
- [x] Backend and security review. Checked malformed inputs, allowed origins, safe checkpoint loading and startup failures. Installed backend and root requirements and checked dependency compatibility. The audited Windows lock excludes optional plotting due to the [Pillow advisory](https://advisories.gitlab.com/pypi/pillow/CVE-2026-137940/).
- [x] Frontend and integration review. Lint, TypeScript and production build passed. Five Chromium tests passed with isolated development servers on ports 3137 and 8137. Tests cover predictions, stale responses, errors, recovery and mobile interaction.
- [x] Documentation review. Updated setup, API behavior and evaluation notes. Historical entries below retain their original results.

### Repeat from the repository root

Use the virtual environment from the README. For the observed-data check, provide all ten annual source files in the raw directory.

```powershell
.\.venv\Scripts\python.exe scripts/verify_handoff.py
.\.venv\Scripts\python.exe -m pytest tests
.\.venv\Scripts\python.exe scripts/verify_observed.py --raw-dir data/raw
Set-Location frontend
npm ci
npm run lint
npm run typecheck
npm run build
npx playwright install chromium
npm test
```

---

## Phase 0 Validation Log
- **Date:** 2026-10-17
- **Reviewer:** Orchestrator & Test Validator (Procedural Execution)
- **Status:** PASSED

### 1. Environment & Tool Verification Commands

| Component | Command Executed | Exit Code | Verified Output Summary |
| :--- | :--- | :--- | :--- |
| **Git Version Control** | `where git` | 0 | `C:\Program Files\Git\cmd\git.exe` |
| **Git Initialization** | `git init` | 0 | `Initialized empty Git repository in C:/Users/raksh/ANN/.git/` |
| **Node.js Runtime** | `where node` | 0 | `C:\nvm4w\nodejs\node.exe` |
| **npm Package Manager** | `where npm` | 0 | `C:\nvm4w\nodejs\npm.cmd` |
| **Python Runtime** | `cmd /c "%LOCALAPPDATA%\Programs\Python\Python313\python.exe --version"` | 0 | `Python 3.13.3` |

### 2. Instruction Discovery & File System Audit
- Verified presence and schema of all 11 specialist agent instruction files in `.agent/agents/`.
- Verified presence of all role governance files in `.agent/roles/`.
- Verified discovery entry points `AGENTS.md` and `GEMINI.md`.
- Verified `.gitignore` blocks `.agent/ACTIVE_ROLE.local`, Python virtual environments, Node modules, and raw datasets.
- Confirmed that raw dataset (`data/raw/`) is not present yet (deferred to Phase 1).
- Confirmed zero implementation code exists in `frontend/`, `backend/`, or preprocessing scripts during Phase 0.
