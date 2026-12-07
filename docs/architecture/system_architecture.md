# AtmoGraph local research architecture

The integrated demo runs the existing modules as separate processes. The backend and NLP both use an `app` package, so they run in separate processes and communicate over HTTP. No duplicate NLP implementation or second frontend was created.

```mermaid
flowchart TD
    RSS[Public RSS feeds] --> NLP[Existing NLP service: ingestion, spaCy, domain patterns]
    Input[Submitted article text] --> UI[Existing React dashboard with D3]
    UI -->|News requests| API[Backend FastAPI]
    API -->|Article extraction over HTTP| NLP
    NLP -->|Annotations with provenance| API
    API --> Match[Unique exact graph names and explicit aliases]
    Match --> Signals[Unverified keyword signals]
    Signals --> DB[(Neo4j: Entity, NewsArticle, NewsSignal)]
    Research[Existing processed SAMPOQ graph] --> Import[Bounded connected view, unchanged IDs]
    Import --> DB
    DB -->|Graph and downstream paths| API
    API --> UI
    UI -->|Pair IDs| Adapter[Backend link-inference adapter]
    Adapter --> Predictor[Existing ML predictor]
    Context[Original graph features and train edges] --> Predictor
    Checkpoint[Preserved GraphSAGE checkpoint] --> Predictor
    Predictor -->|Experimental link score| Adapter
    Adapter --> UI
```

## Runtime ownership

- **NLP (`atmograph-nlp/`, Vidhi):** Existing RSS ingestion, article schema, JSON stores, spaCy extraction, and domain rules. `POST /api/nlp/analyze` reuses this service for manual/mock submissions. Bodyless `/api/nlp/analyze/{article_id}` reads canonical stored RSS or submitted articles. JSON stores coordinate local workers with shared path and POSIX locks. `nlp/` remains a facade.
- **Backend (`backend/`, Aiman):** Existing graph CRUD and traversal, exact/fuzzy-review matching, HTTP bridge to NLP, unverified keyword evidence, atomic article/signal/mention persistence with explicit partial-save retries, and the ML inference adapter. Original disruption/risk storage remains separate.
- **ML (`ml/`, Yash):** Existing preprocessing, original graph context, checkpoint compatibility checks, real link scoring, and research evaluation. No model was trained for integration.
- **Frontend (`frontend/`, Supraja):** Existing React application extended with a D3 graph, company selection, downstream paths, RSS/article controls, matching results, stored news signals, and real link inference. No competing application was created.

## Shared IDs and evidence boundaries

The isolated Neo4j view imports 160 named SAMPOQ entities with their exact ML IDs, including `sampoq:ticker:AAPL`. Original backend demo entities use separate IDs and are not silently mapped into ML. Anonymized entities are never assigned real company names. Original graph source/license notices remain intact.

Keyword signals remain unverified and preserve article provenance. Graph traversal computes reachability, not a measured disruption effect. GraphSAGE scores are experimental and uncalibrated; the existing decoder is symmetric. There is no validated company risk or delivery-delay model.

## Local services and lifecycle

`scripts/run_local.py` starts isolated Neo4j on Bolt `17687` / HTTP `17474`, the existing NLP service on `8011`, backend on `8010`, and Vite on `3000`. All bind locally. Credentials, database files, logs, and NLP runtime stores remain in ignored `.runtime/`. Ctrl+C stops only owned child processes and preserves data. Existing services and databases are not reset.

The launcher uses the official pinned database distribution with a verified checksum. It does not require Docker, another team member, or a paid service. Fresh machines still need Java 21, Python 3.12+, Node.js, project dependencies, permitted graph files, and the existing checkpoint. The launcher targets macOS/Linux.

## Verification scope

Live tests exercise actual HTTP services, spaCy, Neo4j queries, and the GraphSAGE checkpoint. One explicitly synthetic article makes a disruption-keyword test reproducible; a separate test processes a real RSS article. Browser checks exercise the actual React controls and mobile layout. This establishes local integration, not production accuracy, security, uptime, or team approval.

See [local demo instructions](../integration/local_demo.md) and [validation report](../integration/local_demo_validation.md).
