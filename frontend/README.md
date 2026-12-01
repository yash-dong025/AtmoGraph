# AtmoGraph Frontend — Supply Chain Ripple Effect Dashboard

**Owner:** Member 4 (Supraja)  
**Technology Stack:** React 18, TypeScript, Vite, Axios, D3.js / SVG / Lucide Icons  

---

## 1. Overview

The React dashboard now connects to the existing backend for an interactive D3 supply-chain graph, exact research entity selection, downstream paths, live RSS ingestion, article entity extraction, graph matching, persisted unverified news signals, and real GraphSAGE link inference. Link scores remain uncalibrated model scores, not validated disruption-risk scores or delay forecasts. Stored caller-supplied risk/delay records remain a separate API concept.

---

## 2. Quick Start

### 2.1 Install Dependencies
From the `frontend/` directory:
```bash
npm install
```

### 2.2 Development Server
```bash
npm run dev
```
The application will launch at [http://localhost:3000](http://localhost:3000). Requests to `/api` and `/health` are automatically proxied to the backend at `http://127.0.0.1:8010`. Set `ATMOGRAPH_BACKEND_URL` for another backend. The recommended full-stack command, from the repository root, is `.venv/bin/python scripts/run_local.py`; see [local demo instructions](../docs/integration/local_demo.md).

### 2.3 Production Build
```bash
npm run build
```

---

## 3. Directory Layout

```text
frontend/
├── src/
│   ├── types/
│   │   └── api.ts          # Strongly-typed models matching backend Pydantic schemas
│   ├── services/
│   │   └── api.ts          # Axios client for graph, downstream, disruption, and predictions
│   ├── App.tsx             # Main dashboard shell & ripple effect explorer
│   └── main.tsx            # React application entry point
├── package.json            # Node dependencies and build scripts
├── tsconfig.json           # TypeScript configuration
├── vite.config.ts          # Vite build and proxy configuration
└── index.html              # HTML shell
```

---

## 4. API Endpoints Consumed

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | `GET` | Verifies backend and Neo4j connectivity. |
| `/api/v1/graph?limit=500` | `GET` | Fetches supply chain nodes and directed edges for graph visualization. |
| `/api/v1/graph/downstream/{entity_id}?max_hops=3` | `GET` | Computes downstream ripple propagation from a disrupted entity. |
| `/api/v1/predictions/{entity_id}` | `GET` | Retrieves caller-supplied risk/delay records; separate from link inference. |
| `/api/v1/link-predictions` | `POST` | Requests experimental link inference with ML graph IDs; rendered in the inference panel with experimental status and calibration warnings. |
| `/api/v1/news` | `GET` | Lists stored RSS and submitted articles. |
| `/api/v1/news/ingest` | `POST` | Fetches public RSS feeds using the existing NLP ingestor. |
| `/api/v1/news/analyze` | `POST` | Extracts entities and saves provenance and unverified signals in Neo4j. |
| `/api/v1/news/signals` | `GET` | Loads persisted unverified signals. |
| `/api/v1/disruptions` | `POST` | Allows manual disruption testing and simulation. |

