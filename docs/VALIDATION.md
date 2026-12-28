# Validation Run Log & Test Tracking

This document logs all verification checks, commands executed, and empirical test results throughout the project.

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
