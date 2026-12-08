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
npm ci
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

## 3. Workspace design

The dashboard uses a light layout with three focused views: `#network`, `#news`, and `#links`. Legacy `#overview` and `#inference` links still work. Hash navigation preserves article drafts and current results. On small screens, navigation moves to a labeled bottom bar.

- **Network overview:** searchable companies, a light relationship map, fit/zoom controls, company details, and downstream paths. Normal scrolling passes through the graph; Ctrl/⌘ + scroll or the buttons zoom. Touch users scroll the page and use zoom buttons.
- **News & signals:** searchable stored articles, an immutable original preview, an explicit manual-copy action, extraction results, and unverified evidence. Manual copies clear the original URL and canonical ID; the original remains stored.
- **Link explorer:** two company selectors and a result associated with the exact pair. Scores remain experimental and uncalibrated. Invalid output produces an error, never a fallback score.

Loading, partial service outages, empty results, committed analysis with failed refresh, and retryable graph failures have explicit states. Only one write/inference action can run at a time. No model or backend contracts were changed for the redesign.

### Validation

```bash
npm test
npm run lint
npm run build
npm audit
```

Component tests execute the real React application, API client, and graph rendering with only HTTP transport mocked. They do not validate browser layout, focus, SVG gestures, or responsive behavior. See [test scope](tests/README.md) and [redesign validation](../docs/integration/ui_redesign_validation.md).

## 4. Directory Layout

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

## 5. API Endpoints Consumed

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | `GET` | Verifies backend and Neo4j connectivity. |
| `/api/v1/graph?limit=500` | `GET` | Fetches supply chain nodes and directed edges for graph visualization. |
| `/api/v1/graph/downstream/{entity_id}?max_hops=3` | `GET` | Computes downstream ripple propagation from a disrupted entity. |
| `/api/v1/predictions/{entity_id}` | `GET` | Retrieves caller-supplied risk/delay records; separate from link inference. |
| `/api/v1/link-predictions` | `POST` | Requests experimental link inference with ML graph IDs; rendered in the inference panel with experimental status and calibration warnings. |
| `/api/v1/news` | `GET` | Lists stored RSS and submitted articles. |
| `/api/v1/news/ingest` | `POST` | Fetches public RSS feeds using the existing NLP ingestor. |
| `/api/v1/news/analyze` | `POST` | Submits manual/mock text and saves provenance and unverified signals in Neo4j. |
| `/api/v1/news/analyze/{article_id}` | `POST` | Analyzes the canonical stored article without a body; used for untouched RSS selections and retries after confirmed NLP persistence. |
| `/api/v1/news/signals` | `GET` | Loads persisted unverified signals. |
| `/api/v1/disruptions` | `POST` | Allows manual disruption testing and simulation. |


Selecting a stored article preserves its canonical ID. Editing content or source clears that ID and marks the submission manual. Raw submissions cannot claim RSS provenance. Identity conflicts display the backend error; graph-save failures retain a confirmed stored ID for explicit retry. See [consistency and retry semantics](../docs/integration/news_consistency.md).

## Live RSS default

The overview shows actual RSS headlines with publisher, source links and original local publication date/time. Opening the workspace starts a publisher refresh, then polling repeats every five visible minutes. Headlines appear before the bounded background analysis finishes. Status distinguishes cached data, an active fetch, successful feed checks, partial failures and reused analysis. Manual/test records never enter the default RSS lists, counts, signal panels or map highlights; explicit manual analysis remains available separately. See [the live-news contract](../docs/integration/live_news.md).
