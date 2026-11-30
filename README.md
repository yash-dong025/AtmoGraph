# AtmoGraph — Supply Chain Ripple Effect Predictor

**AtmoGraph** is a multi-tier supply-chain graph intelligence and machine-learning research platform. It connects external news signals, graph database modeling, and graph neural network (GNN) link prediction to model supplier-customer dependencies and analyze disruption propagation.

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
  |  - News ingestion & feed parsing (GDELT / RSS)                          |
  |  - Entity extraction (spaCy NER) & entity matching (RapidFuzz)          |
  |  - Event categorization & sentiment scoring                             |
  +-------------------------------------------------------------------------+
                                       |
                                       v  HTTP POST /api/v1/disruptions
  +-------------------------------------------------------------------------+
  |              Backend REST API (Aiman - FastAPI & Neo4j)                 |
  |  - REST endpoints for graph exploration, disruptions & predictions       |
  |  - Graph database interface (Neo4j Bolt driver)                         |
  |  - Downstream ripple effect traversal queries                           |
  +-------------------------------------------------------------------------+
                     |                                   ^
                     v Cypher                            | HTTP POST /api/v1/predictions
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
│   ├── inference/          # Link-prediction inference contract (`predict.py`)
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
- Python 3.10+ (Python 3.11 recommended)
- Node.js 18+ (for frontend)
- Neo4j Desktop or Neo4j Community Server 5.x+ (Bolt port 7687)

### 4.2 Environment Configuration
Copy the sample environment file to `.env`:
```bash
cp .env.example .env
```
Ensure your Neo4j credentials (`NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`) are correctly set in `.env` or `backend/.env`.

### 4.3 Virtual Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows PowerShell: .\.venv\Scripts\Activate.ps1

# Install backend dependencies
pip install -r backend/requirements.txt

# Install NLP dependencies
pip install -r atmograph-nlp/requirements.txt

# Install ML dependencies
pip install -r ml/requirements-ml.txt -r ml/requirements-test.txt
```

### 4.4 Running Backend & Database
From the repository root or `backend/` directory:
```bash
# Initialize schema and seed sample supply-chain graph
python -m backend.scripts.init_db
python -m backend.scripts.seed_graph

# Start FastAPI server
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```
Interactive API docs: [http://localhost:8000/docs](http://localhost:8000/docs)

### 4.5 Running NLP Pipeline
```bash
# Run NLP news ingestion & entity extraction
python -m atmograph_nlp.app.main
```

### 4.6 Running ML Link Prediction & Research Dashboard
```bash
# Launch research dashboard and experiment catalog
python ml/reports/serve_dashboard.py
```

---

## 5. Testing the Project

Run tests across each individual module or across the unified project:

```bash
# Backend tests (isolated, no running Neo4j required)
PYTHONPATH=backend:backend/app:. pytest backend/tests

# NLP tests (isolated, with mock HTTP fixtures)
PYTHONPATH=atmograph-nlp:. pytest atmograph-nlp/tests

# ML tests (synthetic fixtures, fast)
pytest ml/tests

# Run all tests
pytest
```

---

## 6. Important Project Contracts & Scientific Notes

1. **ML Scope:** The GNN model evaluates **link prediction** (predicting whether a directed supplier-customer relationship exists). The research datasets do **not** contain verified company-level disruption labels; link scores are uncalibrated model scores and must **not** be presented as real-world disruption probabilities.
2. **Backend API Contract:** The backend provides storage for model predictions (`POST /api/v1/predictions`) and disruption events (`POST /api/v1/disruptions`), serving downstream impact traversals (`GET /api/v1/graph/downstream/{entity_id}`).
3. **Branching Model:**
   - Active development takes place on member branches (`Aiman`, `Vidhi`, `Yash`, `Supraja`).
   - Changes are merged into `integration` for testing and coordination.
   - Pushes to `main` are restricted and performed only after joint team verification.
