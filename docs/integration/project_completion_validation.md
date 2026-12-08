# Final local research workflow validation — 7 December 2026

> Subsequent live-news correction: see [RSS workflow](live_news.md) and [live-news validation](live_news_validation.md). The results below describe the earlier complete-workflow validation.
## Supported scope and outcome

The integrated local research application connects RSS ingestion, the existing spaCy extractor, canonical article storage, graph entity matching, Neo4j, downstream traversal, the preserved GraphSAGE checkpoint, and the React dashboard. These paths were tested through actual services and a real Chromium browser. The supported local workflow passes its acceptance checks after the fixes below.

This is not a validated company disruption-risk or delivery-delay prediction system. Link scores remain experimental, uncalibrated and symmetric. Keyword signals remain unverified evidence. No model was retrained, no checkpoint or graph data was changed, and no public deployment or merge into `main` is included.

Branch validated: `integration`, starting from `23b1225`. Earlier uncommitted backend/NLP and UI work was preserved and included in the review. Source and dependency changes are intended for the integration branch; runtime credentials, datasets/checkpoints obtained outside Git, browser scratch and screenshots remain excluded.

## Completed fixes

### Backend and NLP

- Resolve duplicate identity to the actual persisted canonical article before extraction; never annotate a rejected incoming ID.
- Reject changed-content ID/URL collisions, cross-origin duplicates and ambiguous identity keys with explicit conflicts.
- Reject raw RSS provenance claims. Bodyless stored-ID analysis loads the server's original article and rejects overrides.
- Validate safe IDs, submitted/returned content association, hashes, timestamps, annotation counts and exact source spans before graph matching/writes.
- Coordinate local JSON stores across objects, threads and processes using shared path and POSIX locks.
- Commit article metadata, current signals and mentions in one managed Neo4j transaction. Reconcile stale and empty results; roll back failed replacements.
- Distinguish confirmed NLP persistence from an uncommitted graph write and retain canonical retry identity. Never fabricate a score or conceal a failed write.

### UI and browser repairs

- Deliver three focused views: Network overview, News & signals, and Link explorer, retaining existing integrations and draft state.
- Provide explicit stored-original/manual-copy flows, pair-bound inference results, busy/duplicate guards and clear empty/error/partial-service states.
- Publish initial resources independently and prevent stale article responses from replacing newer RSS results.
- Replace the thin, unreadable graph fit with a viewport-aware deterministic layout. All 160 nodes remain visible; base dots are approximately 9 screen pixels with fixed-size labels/hit areas. Desktop fit improved from about 23% to about 78% in the measured browser canvas.
- Preserve fit/zoom/pan, normal page scrolling, keyboard selection and emulated touch scrolling. Keep mobile keyboard targets above fixed navigation with scroll clearance.

### Installation and tooling

- Correct startup commands, root `.env` lookup, Node/Python/Java requirements, POSIX support and artifact acquisition documentation.
- Add read-only `run_local.py --check`: validate real app imports, configured spaCy model, Java/Node, frontend dependency tree and trusted artifacts before provisioning.
- Bind isolated serving to the checkpoint that preflight verified; reject a nondefault `ML_LINK_CHECKPOINT`. Use a same-origin local browser API path. Custom developer startup remains separate.
- Use reviewed `npm ci` rather than mutable lockfile-bypassing installation.
- Include backend tests in root collection; isolate NLP with its own pytest configuration. The unified runner includes every root test, frontend tests/lint/build and dependency consistency, with explicit live/audit flags.
- Patch pytest/filelock constraints and frontend tooling. Remove unused, vulnerable Transformers from the required NLP installation; the active spaCy pipeline never imported it, and its optional classifier remains disabled/unimplemented.
- Preserve the seven tested inference package pins and all existing license notices. Correct the stale documentation claiming tracked Parquet embeddings were absent from Git.

## Automated verification

With the isolated local stack running, from the repository root:

```bash
.venv/bin/python scripts/run_all_tests.py --live --audit
.venv/bin/python scripts/run_local.py --check
.venv/bin/python -m ml.inference.artifacts verify
.venv/bin/python -m ml.inference.artifacts smoke
```

The final unified run covers backend, standalone NLP, ML and every root integration/launcher test in separate processes, then frontend component tests, lint, production build, `pip check` and npm audit. Actual counts and exit status are recorded in the final evidence section below. Live opt-ins use actual HTTP services, spaCy, Neo4j and the preserved checkpoint; boundary/component tests use explicitly mocked transport where appropriate.

Additional independently observed checks:

- Dataset validation: **40/40 checks passed**; original generated report bytes restored.
- Artifact verification: **21 files passed**; recorded training fingerprints matched. Existing limitations for historical embedding/split provenance remain unchanged.
- Real inference smoke: one unsaturated saved pair from each of three graph sources matched within the recorded tolerance; unknown IDs failed without a score.
- Compilation and diff whitespace checks passed.

## Fresh installation proof

A temporary frontend copy completed `npm ci`, component tests, lint and production build. No workspace `node_modules` replacement was required.

A separate empty Python environment installed the exact documented combination:

```bash
python -m pip install \
  -r backend/requirements.txt \
  -r ml/requirements-test.txt \
  -r atmograph-nlp/requirements.txt \
  -r ml/requirements-inference-tested.txt
```

The official existing `en_core_web_sm` 3.8.0 model was installed separately. The corrected declaration resolved and installed 97 candidates while retaining all seven inference pins. Dependency consistency and security checks passed; artifact verification, real three-source smoke, 425 then-current Python tests and launcher preflight passed. Six additional final launcher cases subsequently passed in the project environment and are included in the final unified run. Temporary environments were removed.

This proves the supported prepared-artifact installation on the tested macOS arm64/Python 3.13 environment. It does not supply rights to redistribute the combined graph or checkpoint, or prove portability to every OS. Required trusted local data/checkpoint were reused without upload or retraining.

## Real browser verification

Independent testing used **Chromium 158.0.8127.108** through the user-authorized Playwright connector.

| Area | Actual observations |
|---|---|
| Responsive layout | Network/news/links at **1440×1000**, **768×1024**, **390×844**: correct headings/navigation, no horizontal overflow. |
| Graph | **160 nodes / 319 relationships** rendered; no dots outside the fitted canvas. Fit, zoom buttons, Ctrl-wheel zoom, mouse pan, arrow-key browsing and Enter selection passed. Normal wheel scroll did not zoom. |
| Mobile touch | Separate mobile/touch context: swipe scrolled the page without changing graph transform; tap zoom/fit worked. |
| Keyboard and navigation | Skip link focused the heading; hash/back navigation and draft retention passed. Source/URL/analyze and link selectors/actions stayed above fixed mobile navigation after focus clearance. |
| RSS | Actual fetch returned 200: **137 fetched, 107 saved, 9 successful feeds, 0 failed**. Stored RSS analysis used a bodyless canonical-ID request, preserved source/provenance, returned mentions and committed graph status. |
| Manual article | Clearly synthetic Apple/fire input returned 200, matched the existing AAPL ID and committed an unverified signal. Manual copy cleared the original canonical ID/URL and preserved the stored original. |
| Downstream | Apple traversal returned and displayed **26 paths** with valid source/end IDs. |
| ML | Actual Apple/Tesla inference returned 200 with an experimental, uncalibrated score. Same-ID pairs were excluded in the form and rejected by the API with 422. |
| Native forms and busy state | Blank headline disabled analysis; invalid URL produced native validation and **zero POSTs**. Length bounds checked. Delayed inference plus duplicate submit attempts produced one request; relevant mutators remained disabled across navigation. |
| Failure recovery | Explicitly mocked 503/409/network failures displayed readable errors. Confirmed NLP persistence retried the canonical stored ID successfully. Failed inference displayed no fake score. All interception routes were removed afterward. |

Only expected errors from deliberate negative/fault tests were observed; no unexpected page error was found. Fault injection is labeled mocked and is not a claim that real services were stopped during browser testing. Separate actual Neo4j tests verified rollback, concurrency and stale/empty snapshot reconciliation.

Screenshots remain ignored local evidence under `.runtime/browser-clean-{1440,768,390}-{network,news,links}.png`, with additional gesture/focus screenshots. They are not committed article data or public deployment artifacts.

## Dependency and security verification

- Final npm audit, including development dependencies: **0 known vulnerabilities**.
- Pinned ephemeral `pip-audit` 2.9.0: **0 known vulnerabilities** in audited distributions after pytest/filelock repairs. The official spaCy model is explicitly skipped because it is not on PyPI; its separate installation is not represented as a successful vulnerability audit.
- Clean documented installation initially exposed vulnerable unused Transformers selected by the old `<5` requirement. That unused dependency was removed rather than ignored; the corrected fresh environment passed the audit.
- `pip check`: no broken requirements.
- Independent scoped security review found no unresolved critical/high defect. Targeted pending-file credential scans found no matches; runtime secrets were excluded.

The pytest repair follows [the official 9.0.3 security release](https://github.com/pytest-dev/pytest/releases/tag/9.0.3). The locking dependency follows [filelock 4.3.0](https://github.com/tox-dev/filelock/releases/tag/4.3.0). Audit results cover known advisories at test time and are not proof of complete security. Dedicated Gitleaks/Semgrep/Trivy scans were unavailable; targeted source review is not those tools.

## Remaining limits

- Tested browser is Chromium, including emulated mobile/touch. Firefox, WebKit, physical mobile hardware, full screen-reader review and axe were not run. No complete accessibility certification or zero-bug claim is made.
- The app is a local, unauthenticated research environment. Public production deployment is outside this delivery.
- Native Windows storage is unsupported; POSIX locks do not promise distributed/NFS behavior.
- Source truth, publisher verification, keyword/negation quality, complete company coverage and current supplier contracts are not established by integration tests.
- Risk/delay prediction requires separately validated labels and models. The current GNN remains the preserved experimental link model.

## Run the validated app

When the stack is stopped:

```bash
.venv/bin/python scripts/run_local.py --check
.venv/bin/python scripts/run_local.py
```

Open [the dashboard](http://localhost:3000) or [backend documentation](http://127.0.0.1:8010/docs). The launcher rejects occupied ports instead of killing another service. See [setup instructions](../setup/local_setup.md) and [artifact requirements](../../ml/artifacts/README.md).

## Final evidence after controlled restart

The previous project-owned services were identified by exact executable, repository path and port, then stopped gracefully. The updated unified launcher restarted all four services. Before and after restart, counts matched: **160 graph entities, 319 relationships, 420 stored articles and 3 signals**. Other services and local databases were not reset or stopped.

The final `.venv/bin/python scripts/run_all_tests.py --live --audit` completed with exit **0**:

| Group | Actual final result |
|---|---|
| Backend/API, including real ML smoke | **123 passed**, no skips, 6.46 seconds |
| Standalone NLP | **127 passed**, no skips, 2.46 seconds |
| ML | **132 passed**, no skips, 3.96 seconds |
| Root integration/launcher/live Neo4j/HTTP | **49 passed**, no skips, 6.65 seconds |
| Python total | **431 passed** |
| Frontend component interaction tests | **29 passed**, no skips |
| Frontend lint | Exit **0**, no errors/warnings |
| TypeScript/production build | Exit **0**, 1558 modules |
| `pip check` | Exit **0**, no broken requirements |
| npm audit | Exit **0**, **0 vulnerabilities** |

All nine requested command groups passed. Third-party deprecation warnings were emitted by existing PyTorch/PyG/FastAPI dependencies; they were not suppressed to obtain a pass. Final assets: CSS **33.41 kB** (gzip 7.88 kB), JavaScript **323.23 kB** (gzip 105.34 kB).

The final trusted manifest verification again passed **21 files**. `git diff` showed no changes to ML inference/model/preprocessing/training code or datasets. Only ML dependency requirements and artifact acquisition documentation changed. Local full-run output remains in ignored `.runtime/final-suite.log`; the controlled launcher is running with ignored `.runtime/launcher.log`.
