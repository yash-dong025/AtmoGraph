# AtmoGraph Repository Cleanup & Hygiene Report

**Date:** 2026-11-30  
**Branch:** `integration`  
**Auditor:** Team Integration Lead / Repository Maintainer  

---

## 1. Executive Summary

This cleanup phase prepared the AtmoGraph multi-branch codebase for unified integration across all 4 group members:
- **Member 1 (Aiman):** Backend REST API (FastAPI) & Neo4j graph database.
- **Member 2 (Vidhi):** NLP news intelligence & entity extraction.
- **Member 3 (Yash):** ML/GNN GraphSAGE link prediction & dataset pipelines.
- **Member 4 (Supraja):** Frontend React/TypeScript application.

All temporary, generated, OS-specific, and private files have been safely isolated and untracked without destructive loss of local user work.

---

## 2. Ignored and Excluded Files

The following categories of files were added to the comprehensive root `.gitignore`:

| Pattern / Category | Justification |
|---|---|
| `**/.DS_Store`, `._*` | macOS metadata files; clutter Git history and cause cross-platform noise. |
| `*.pdf` | Local assignment briefs, project requirement PDFs, and personal documents (`Yash Donga-OfferLetter.pdf`, `PROJECT_INSTRUCTIONS.pdf`, etc.). Preserved locally, excluded from version control. |
| `datasets/raw/` | Heavy raw source datasets (millions of rows); reproducible via download/ingestion scripts. |
| `*.pt`, `*.pth`, `*.ckpt` | Large PyTorch binary checkpoint weights. Kept out of GitHub to prevent repository bloat; reproducible via training scripts. |
| `**/.venv/`, `**/__pycache__/`, `*.pyc` | Python virtual environments and bytecode caches. |
| `**/.pytest_cache/`, `.coverage` | Test runner artifacts and coverage reports. |
| `**/.env`, `**/.env.*.local` | Local environment variables containing credentials. |
| `**/*.log`, `pipeline.log` | Execution runtime logs. |
| `**/node_modules/`, `dist/`, `build/` | Node dependencies and build artifacts. |

---

## 3. Security & Secrets Verification

A strict scan was performed across all tracked files on the `integration` branch:
- **Neo4j Credentials:** Confirmed that neither passwords nor tokens are hardcoded in `backend/app/config.py` or `database/`. Credentials are read dynamically from environment variables (`NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`) with safe local defaults (`bolt://localhost:7687`, user `neo4j`).
- **NLP API Keys:** No external live secret keys hardcoded; GDELT feeds and RSS endpoints are public.
- **`.env` Exclusion:** Verified that `.env` files are tracked neither in root nor in subdirectories. `.env.example` provides clean templates.

---

## 4. Duplicate Code & Structural Organization

1. **Root `README.md` Consolidation:**
   - Previous state: Divergent README files on `Aiman` (focusing only on Member 1 Neo4j/PowerShell) and `Yash` (focusing only on ML/GraphSAGE).
   - Resolved: Synthesized a unified top-level `README.md` documenting end-to-end architecture, all 4 team members' modules, directory layout, installation steps, and test execution.

2. **NLP Module Organization:**
   - The NLP codebase was integrated under `atmograph-nlp/`. To support standard imports while preserving Vidhi's internal paths, an `nlp/` adapter/facade package is created linking to `atmograph-nlp/`.

3. **Database Schema Centralization:**
   - Database scripts and queries scattered in `backend/scripts/` are also documented and indexed under `database/neo4j/` for clear visibility across all team members.

4. **Frontend Scaffolding:**
   - Prepared `frontend/` directory structure with React + TypeScript configuration and API service client contracts ready for Member 4 (Supraja).

---

## 5. Next Steps

- Maintain clean commits strictly on `integration`.
- Validate all unit and integration test suites before preparing final instructions for teammates.

