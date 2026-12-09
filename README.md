# AtmoGraph — Supply Chain Ripple Effect Predictor

**AtmoGraph** is a multi-tier supply-chain graph intelligence and machine-learning research platform. It connects external news signals, graph database modeling, and graph neural network (GNN) link prediction to model supplier-customer dependencies and analyze disruption propagation.

## Run the integrated local demo

```bash
.venv/bin/python scripts/run_local.py
```

Open **http://localhost:3000**. This starts the existing NLP, backend, React dashboard, and an isolated local Neo4j database. The dashboard displays 160 named research entities, real relationships, RSS/manual article analysis, unverified news signals, downstream paths, and real experimental link inference. No Docker account or teammate credential is required locally. Java 21, Python 3.12+, installed project dependencies, datasets, and the existing checkpoint are required.

See [final validation evidence](docs/integration/project_completion_validation.md) and [local demo setup and limitations](docs/integration/local_demo.md) for first-time setup, ports, artifact requirements, verification, and shutdown. The existing risk/delay storage APIs remain separate; no validated risk or delay model is claimed. The latest-news overview now defaults to real RSS headlines and refreshes on opening and every five visible minutes; manual/test records stay separate. See [live news and provenance](docs/integration/live_news.md).

The next phase starts with [source-backed relationship evidence and risk feasibility](docs/integration/live_relationships_and_risk.md). Its offline preview checks dated real disclosures and proposes entity matches; live supplier monitoring and validated company-risk forecasting remain unfinished. The existing checkpoint is preserved.

[SEC filing integration](docs/integration/sec_relationships.md) adds on-demand filing discovery and an explicit Neo4j review workflow under `/api/v1/supplier-evidence`. Configure a real local `SEC_CONTACT_EMAIL` before source requests. Approved disclosures have a separate evidence graph API; the React research view and ML graph context remain unchanged.

[9 December validation](docs/integration/sec_relationships_validation.md) records actual SEC retrieval, two source-backed agent reviews, and the full test run. Announced/planned supply is retained separately from ongoing disclosures; no company-risk forecast is claimed.

The integrated launcher now enables [continuous backend source monitoring](docs/integration/continuous_live_data.md): RSS every five minutes and SEC every fifteen minutes while the backend runs, even with the browser closed. Open [Live supplier evidence](http://localhost:3000/#evidence) for reviewed SEC relationships, source dates, watchlist checks and review gaps. Browser polling reads stored data; automatic collection never approves supplier claims or retrains the model.

[Reviewed supplier expansion](docs/integration/supplier_expansion.md) adds NVIDIA/AMD source coverage and six pinned SEC-backed assertions. A separate [readiness audit](docs/integration/prediction_data_readiness.md) documents why proper risk/delay forecasts still need verified outcomes; no fabricated scores or unnecessary training are used.

---

## 1. System Architecture

```text
  +-------------------------------------------------------------------------+
  |                                NEWS / RSS                               |
  +-------------------------------------------------------------------------+
                                       |
                                       v
  +-------------------------------------------------------------------------+
  |              NLP Service (Vidhi - atmograph-nlp / nlp)                  |
  |  - News ingestion & feed parsing (public RSS)                          |
  |  - Entity extraction (spaCy NER + domain patterns)          |
  |  - Article and annotation storage with provenance                             |
  +-------------------------------------------------------------------------+
                                       |
                                       v  HTTP /api/nlp/analyze[/{article_id}] (backend calls NLP)
  +-------------------------------------------------------------------------+
  |              Backend REST API (Aiman - FastAPI & Neo4j)                 |
  |  - REST endpoints for graph exploration, disruptions & predictions       |
  |  - ML link-prediction adapter (no risk/delay derivation)                 |
  |  - Graph database interface (Neo4j Bolt driver)                         |
  |  - Downstream ripple effect traversal queries                           |
  +-------------------------------------------------------------------------+
                     |                                   ^
                     v Cypher                            | HTTP POST /api/v1/link-predictions
  +------------------------------------+  +---------------------------------+
  |      Neo4j Graph Database          |  |   ML / GNN (Yash - ml/)         |
  |  - Entities (Supplier, Customer)   |  |   - GraphSAGE link prediction   |
  |  - Edges (SHIPS_TO, SUPPLIES)      |  |   - PyTorch Geometric pipelines |
  |  - Disruption annotations          |  |   - LinkPredictionRecord contract|
  +------------------------------------+  +---------------------------------+
                                       ^
                                       | HTTP GET /api/v1/graph
  +-------------------------------------------------------------------------+
  |                 Frontend Dashboard (Supraja - frontend/)                |
  |  - React + TypeScript + D3.js / Cytoscape graph visualization           |
  |  - Disruption impact monitoring & ripple effect exploration             |
  +-------------------------------------------------------------------------+
```

---

## 2. Team Member Ownership & Modules

| Member | Domain | Module Path | Responsibilities |
|---|---|---|---|
| **Member 1 (Aiman)** | Backend & Graph DB | `backend/`, `database/` | FastAPI REST API, Neo4j schema, Cypher traversal queries, health checks, disruption endpoints. |
| **Member 2 (Vidhi)** | NLP & News Feed | `atmograph-nlp/`, `nlp/` | News ingestion, RSS parsing, spaCy NER, fuzzy entity matching against Neo4j entity dictionary. |
| **Member 3 (Yash)** | ML & Graph Neural Nets | `ml/`, `datasets/` | PyG GraphSAGE link prediction, feature engineering, structural baselines, ablation studies, experiment reports. |
| **Member 4 (Supraja)** | Frontend & UI | `frontend/` | React + TypeScript web application, interactive D3/graph visualization, supply-chain disruption dashboard. |

---

## 3. Directory Structure

```text
AtmoGraph/
├── backend/                # FastAPI application, repositories, database connection & tests
│   ├── app/                # API routes, models, services, repositories, database
│   ├── data/               # Seed CSV data (entities, relationships)
│   ├── scripts/            # CLI database initialization and CSV seeding scripts
│   └── tests/              # Isolated backend unit and API tests
├── atmograph-nlp/          # NLP news intelligence service (Vidhi)
│   ├── app/                # Ingestion, NER extraction, entity matching, sentiment
│   ├── config/             # NLP configuration
│   └── tests/              # Isolated NLP unit and mock-service tests
├── ml/                     # Machine learning & GNN link prediction (Yash)
│   ├── experiments/        # Checkpoint configs, metrics, predictions, run manifests
│   ├── inference/          # Link-prediction contract and checkpoint-backed scorer
│   ├── models/             # PyG GraphSAGE, GCN, GAT, and tabular baselines
│   ├── preprocessing/      # Feature engineering, graph builder, dataset analysis
│   ├── reports/            # Research reports, diagnostic audits, local dashboard
│   ├── tests/              # Synthetic ML contract & integrity test suite
│   └── training/           # GraphSAGE training, evaluation, and Phase 2 ablation suite
├── frontend/               # React + TypeScript dashboard (Supraja)
│   ├── src/                # UI components, graph visualization, API services
│   └── package.json        # Frontend dependencies & scripts
├── database/               # Shared Neo4j schema definitions, migrations, and Cypher queries
│   └── neo4j/              # Schema setup, constraints, indexes, sample queries
├── datasets/               # Supply-chain datasets (processed, training, metadata)
├── docs/                   # Architecture, API contracts, local setup, and branch audits
│   ├── api/                # API specifications (`api_contract.md`)
│   ├── architecture/       # System diagrams and data flow
│   ├── integration/        # Branch audit and repository cleanup reports
│   └── setup/              # Team onboarding and local environment setup guide
├── scripts/                # Shared utilities and dataset build tools
├── .env.example            # Master environment variable configuration template
├── .gitignore              # Repository-wide Git ignore rules
└── pytest.ini              # Unified Python test runner configuration
```

---

## 4. Setup & Quick Start

### 4.1 Prerequisites

- macOS or Linux with POSIX file locking. Native Windows storage is not supported by the current JSON locks; WSL/Linux may be used after independent platform verification.
- Python 3.12+; Python 3.13 is the tested environment.
- Java 21 for the isolated Neo4j instance.
- Node.js 20.19+ in the 20.x line, 22.13+ in the 22.x line, or 24+. Validation used Node 26.7.0.
- The existing trusted GraphSAGE checkpoint and required graph context. See [artifact acquisition and licenses](ml/artifacts/README.md). Missing artifacts are not fabricated or retrained.

### 4.2 Install and validate prerequisites

From the repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements.txt -r ml/requirements-test.txt -r atmograph-nlp/requirements.txt -r ml/requirements-inference-tested.txt
.venv/bin/python -m spacy download en_core_web_sm
npm --prefix frontend ci
.venv/bin/python scripts/run_local.py --check
```

The preflight checks the installed runtime and trusted inference artifacts without starting services or provisioning a database. A clean checkout may need the original permitted checkpoint/data supplied locally; source availability is not redistribution permission.

### 4.3 Start the integrated workspace

```bash
.venv/bin/python scripts/run_local.py
```

Open [http://localhost:3000](http://localhost:3000). Backend docs: [http://127.0.0.1:8010/docs](http://127.0.0.1:8010/docs). Leave the launcher running; Ctrl+C stops only its own processes. Occupied ports cause a clear error rather than killing other services. Generated local credentials and database files remain in ignored `.runtime/`.

The isolated launcher needs no `.env` credentials or external Neo4j account. Manual developer startup against an existing database is a separate path; see [the detailed setup guide](docs/setup/local_setup.md). The old 17-node sample seed uses demo IDs and is not the named research view used by ML inference.

### 4.4 Optional ML research dashboard

```bash
.venv/bin/python ml/reports/serve_dashboard.py
```

The research dashboard is separate from the integrated React workspace. It does not start the backend or train a model.

---

## 5. Testing the Project

```bash
# All isolated Python modules plus frontend tests, lint and build
.venv/bin/python scripts/run_all_tests.py

# Also run real HTTP/Neo4j/checkpoint tests and npm audit; start the stack first
.venv/bin/python scripts/run_all_tests.py --live --audit
```

Backend and NLP both use an `app` package and must run in separate test processes. Root `pytest` covers backend, ML and root integration tests; it does not include the standalone NLP suite or frontend checks. For NLP alone:

```bash
PYTHONPATH=atmograph-nlp .venv/bin/python -m pytest -c atmograph-nlp/pytest.ini atmograph-nlp/tests
```

Mocked boundary tests prove error handling; live opt-in tests exercise actual spaCy, Neo4j, public RSS records and the preserved GraphSAGE checkpoint. Neither substitutes for browser UI validation. Validation reports record exact results and remaining limits under [docs/integration](docs/integration/).

---

## 6. Important Project Contracts & Scientific Notes

1. **ML Scope:** The GNN model evaluates **link prediction** (predicting whether a directed supplier-customer relationship exists). The research datasets do **not** contain verified company-level disruption labels; link scores are uncalibrated model scores and must **not** be presented as real-world disruption probabilities.
2. **Backend API Contract:** The backend exposes ML inference at `POST /api/v1/link-predictions` using namespaced ML node IDs (`sampoq:*`, `icsplc:*`, `anonnet:*`). Backend demo IDs (`supplier_india`, `mumbai_port`) are not mapped to ML IDs and are rejected with `404` and no score. The backend also stores caller-supplied predictions (`POST /api/v1/predictions`) and disruption events (`POST /api/v1/disruptions`), and serves downstream impact traversals (`GET /api/v1/graph/downstream/{entity_id}`). Link scores are never converted into risk scores or delay forecasts. The current dot-product decoder is symmetric and cannot distinguish pair direction. See [the API contract](docs/api/api_contract.md#43-backend-inference-adapter) for runtime requirements and errors.
3. **Branching Model:**
   - Active development takes place on member branches (`Aiman`, `Vidhi`, `Yash`, `Supraja`).
   - Changes are merged into `integration` for testing and coordination.
   - Pushes to `main` are restricted and performed only after joint team verification.
