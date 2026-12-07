# AtmoGraph local setup and developer guide

The supported integrated local workflow uses macOS/Linux POSIX storage, Python 3.12+, Java 21 and compatible Node.js. Node 20.19+ (20.x), 22.13+ (22.x), or 24+ satisfies the current toolchain; validation used Python 3.13 and Node 26.7.0. Native Windows storage is not currently supported because JSON updates require POSIX file locks. WSL/Linux needs its own platform verification.

## Install the integration branch

```bash
git clone https://github.com/yash-dong025/AtmoGraph.git
cd AtmoGraph
git checkout integration
python3 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements.txt -r ml/requirements-test.txt -r atmograph-nlp/requirements.txt -r ml/requirements-inference-tested.txt
.venv/bin/python -m spacy download en_core_web_sm
npm --prefix frontend ci
```

Obtain the existing trusted checkpoint and any missing graph files through the project's permitted acquisition process. See [the artifact handoff](../../ml/artifacts/README.md) and its manifest. Do not rebuild the manifest to conceal missing or altered files. No command here retrains the GNN.

```bash
.venv/bin/python scripts/run_local.py --check
.venv/bin/python scripts/run_local.py
```

Preflight validates dependencies, versions and artifact integrity before database provisioning. First startup may download the official checksum-verified Neo4j archive. The launcher installs frontend dependencies with the reviewed lockfile when needed. It never kills an occupied service.

Open [the dashboard](http://localhost:3000), [backend API docs](http://127.0.0.1:8010/docs), or [NLP health](http://127.0.0.1:8011/api/nlp/health). Leave the launcher running. Ctrl+C stops only processes it launched. Database state, generated credentials and JSON news stores remain in ignored `.runtime/`; do not commit or distribute this directory.

The launcher creates isolated Neo4j on Bolt 17687/HTTP 17474, NLP on 8011, backend on 8010 and frontend on 3000. All bind locally. No `.env`, paid account, Docker daemon or teammate password is required for this path.

## Use the workspace

- **Network overview:** select a company, search the graph and trace downstream paths. Reachability does not confirm disruption impact.
- **News & signals:** fetch public RSS, select a stored original and analyze it. Use Write article for manual text. Edit as manual copy preserves the original, changes origin and clears its canonical ID/URL. Signals remain unverified keyword evidence.
- **Link explorer:** choose two known graph companies and run the existing model. The score is experimental, uncalibrated and symmetric; it is not risk or delay prediction.

Raw submissions cannot claim RSS origin. Rejected identity conflicts preserve stored records. When NLP saves but the graph fails, the frontend retains the canonical ID for an explicit retry. See [consistency and error semantics](../integration/news_consistency.md).

## Run checks

```bash
.venv/bin/python scripts/run_all_tests.py
# Start the stack before enabling actual services/model tests
.venv/bin/python scripts/run_all_tests.py --live --audit
.venv/bin/python -m ml.inference.artifacts smoke
```

The runner isolates backend and NLP namespaces, includes all root integration tests, and runs frontend component tests, lint and build. Live tests are opt-in and use the isolated local database. Component tests with mocked HTTP are not browser E2E proof. Browser validation and exact observations are documented in the completion reports.

## Optional developer startup against an existing database

This path uses your own local Neo4j instance, not the launcher's isolated database. Copy `.env.example` to repository-root `.env` and supply the actual local URI/user/password; never commit it. Set `NLP_BASE_URL=http://127.0.0.1:8011` as needed. From the repository root:

```bash
PYTHONPATH=backend:. .venv/bin/python backend/scripts/init_db.py
# Optional original demo seed, separate from the named research graph
PYTHONPATH=backend:. .venv/bin/python backend/scripts/seed_graph.py
.venv/bin/python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8010
```

In a second terminal, from the repository root, run the existing NLP package:

```bash
.venv/bin/python -m uvicorn app.main:app --app-dir atmograph-nlp --host 127.0.0.1 --port 8011
```

In a third terminal:

```bash
npm --prefix frontend ci
npm --prefix frontend run dev -- --host 127.0.0.1 --port 3000 --strictPort
```

Backend/NLP both have a package named `app`; keep them in separate processes. The optional seed contains demo IDs that are not silently mapped to ML entities. For connected named research data, prefer the integrated launcher/import workflow.

The separate ML experiment dashboard remains available with `.venv/bin/python ml/reports/serve_dashboard.py`; it does not start these services or train a model.

The isolated launcher serves the manifest-verified default checkpoint and uses same-origin requests to its local backend. Unset a nondefault `ML_LINK_CHECKPOINT` before using it. Custom checkpoints or external browser API origins belong to the separately configured developer startup path. The launcher validates the configured spaCy model and binds the serving checkpoint to the verified absolute path.
