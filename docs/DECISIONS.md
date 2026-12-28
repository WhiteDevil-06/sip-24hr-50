# Architecture Decision Records (ADRs)

This document tracks significant design choices, architectural decisions, and governance policies adopted throughout the project lifecycle.

---

## ADR-0001: Phase 0 Project Initialization & Governance System
- **Date:** 2026-10-17
- **Status:** APPROVED
- **Context:**
  The project requires a multi-role team (Project Lead, Ram Charan for Frontend, Rahul for Backend) operating in an academic research context with rigorous engineering standards. A shared repository must enforce role boundaries, phase gates, and mandatory validation to ensure reproducibility and prevent unverified bulk code generation.
- **Decision:**
  Establish a version-controlled `.agent/` directory with:
  1. Immutable Global Rules (A through M).
  2. 10 gated phases with explicit acceptance criteria.
  3. Strict role definition files for Project Lead, Website Developer, and Backend Developer.
  4. 11 specialist review checklists.
  5. Discovery entry points (`AGENTS.md` and `GEMINI.md`).
- **Consequences:**
  - Standardizes development practices across all team members.
  - Enforces explicit procedural reviews before phase transitions.
  - Prevents premature code generation for downstream phases.

---

## ADR-0002: Local Role Override via `.agent/ACTIVE_ROLE.local`
- **Date:** 2026-10-17
- **Status:** APPROVED
- **Context:**
  Team members clone the repository and need to work under their specific role (`project-lead`, `website-developer`, `ai-backend-developer`) without repeatedly creating git conflicts or overwriting each other's tracked active role file.
- **Decision:**
  Implement a two-tier role detection mechanism:
  1. `.agent/ACTIVE_ROLE.local` is added to `.gitignore`. When present on a developer's machine, it takes highest precedence.
  2. `.agent/ACTIVE_ROLE` is tracked in git and acts as the shared default (`project-lead`).
- **Consequences:**
  - Eliminates merge conflicts related to role selection.
  - Allows each developer's coding assistant to cleanly adopt their specific role persona automatically.

---

## ADR-0003: Adoption of `uv` for High-Speed Python Package Management
- **Date:** 2026-10-17
- **Status:** APPROVED
- **Context:**
  Standard `pip` encounters severe network buffering and progress-bar stalling on Windows when downloading large scientific wheels (such as NumPy, Pandas, and Matplotlib).
- **Decision:**
  Adopt Astral's `uv` (`.venv\Scripts\uv.exe`) as the project's primary package management and virtual environment resolution tool.
- **Consequences:**
  - 10-100x faster package resolution and parallel wheel installation.
  - Clean non-blocking terminal execution on Windows.
  - Consistent dependency locking and virtual environment reproducibility across development sessions.

## December 2026 audit remediation

Reject incomplete histories, cadence gaps and missing consumed labels. Filling interval rainfall fabricated 42 mm in one gap. Requiring observed future rainfall only for the conditional experiment prevents weather-dependent selection for ordinary forecasts. Cache keys include data, scaler and preprocessing code. Existing checkpoints and historical results remain available. Future training scripts set seed 42. No training or phase approval occurred in this change.

Keep the 35% upper threshold from the frozen API. Display scalar and trajectory endpoints separately and commit a complete prediction only for the current request. Use JSON scaling, weights-only model loading and per-capability startup checks.
