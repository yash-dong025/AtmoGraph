# AtmoGraph Local Setup & Developer Guide

This guide walks every team member through setting up and running the unified AtmoGraph project locally on macOS, Linux, or Windows (PowerShell).

---

## 1. Prerequisites

- **Python:** 3.10 or 3.11 (3.11 recommended)
- **Node.js:** v18+ and `npm` v9+
- **Neo4j Desktop** or **Neo4j Community Server** 5.x+
- **Git:** Standard git client

---

## 2. Step-by-Step Setup

### Step 1: Clone and Checkout the Integration Branch
```bash
git clone https://github.com/yash-dong025/AtmoGraph.git
cd AtmoGraph
git checkout integration
```

### Step 2: Configure Environment
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Ensure your local Neo4j password in `.env` matches what you set in Neo4j Desktop:
```env
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_actual_neo4j_password
```

### Step 3: Python Virtual Environment & Dependencies
Create and activate a virtual environment at the repository root:

**On macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**On Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies for all modules:
```bash
# Core backend
pip install -r backend/requirements.txt

# NLP & news intelligence
pip install -r atmograph-nlp/requirements.txt
python -m spacy download en_core_web_sm

# Machine learning & tests
pip install -r ml/requirements-ml.txt -r ml/requirements-test.txt
```

---

## 3. Running the Services

### 3.1 Initialize and Start Neo4j & Backend API (Member 1)
Make sure your Neo4j DBMS is running in Neo4j Desktop, then execute:

```bash
# Initialize constraints and indexes
python -m backend.scripts.init_db

# Seed sample supply-chain entities and relationships (17 nodes, 16 edges)
python -m backend.scripts.seed_graph

# Start FastAPI server
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```
Interactive API docs are available at: [http://localhost:8000/docs](http://localhost:8000/docs).

### 3.2 Run the NLP Service (Member 2)
In a separate terminal:
```bash
python -m atmograph_nlp.app.main
```

### 3.3 Run the ML Research Dashboard (Member 3)
In a separate terminal:
```bash
python ml/reports/serve_dashboard.py
```
Open [http://localhost:8050](http://localhost:8050) to explore the GNN experiment catalog and feature audits.

### 3.4 Run the Frontend UI (Member 4)
In a separate terminal:
```bash
cd frontend
npm install
npm run dev
```
Open [http://localhost:3000](http://localhost:3000) to access the interactive supply chain dashboard.

---

## 4. Running Tests

```bash
# 1. Run Backend unit and API tests (isolated, no live Neo4j needed):
PYTHONPATH=backend:backend/app:. pytest backend/tests

# 2. Run NLP tests:
PYTHONPATH=atmograph-nlp:. pytest atmograph-nlp/tests

# 3. Run ML synthetic tests:
pytest ml/tests
```

