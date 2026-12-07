# AtmoGraph integrated local data flow

This describes the implemented local research demo. See [startup and validation](../integration/local_demo.md).

## News, extraction, matching, and storage

```mermaid
sequenceDiagram
    participant UI as React dashboard
    participant Backend as Backend FastAPI
    participant NLP as Existing NLP service
    participant RSS as Public RSS feeds
    participant DB as Neo4j
    UI->>Backend: POST /api/v1/news/ingest
    Backend->>NLP: POST /api/news/ingest/rss
    NLP->>RSS: Fetch configured feeds
    NLP->>NLP: Normalize and deduplicate articles
    NLP-->>Backend: Saved, duplicate, success and failure counters
    Backend-->>UI: Ingestion result
    UI->>Backend: GET /api/v1/news
    Backend->>NLP: GET /api/news
    NLP-->>UI: Stored articles through backend
    alt Selected stored article
        UI->>Backend: POST /api/v1/news/analyze/{article_id} without body
        Backend->>NLP: POST /api/nlp/analyze/{article_id} without body
    else New manual or mock text
        UI->>Backend: POST /api/v1/news/analyze
        Backend->>NLP: POST /api/nlp/analyze
    end
    NLP->>NLP: Existing spaCy and domain rules; persist annotations
    NLP-->>Backend: Article and entity annotations with provenance
    Backend->>DB: Read known entity IDs, names, and explicit aliases
    Backend->>Backend: Unique exact matching; fuzzy suggestions require review
    Backend->>Backend: Detect unverified keyword evidence
    Backend->>DB: One managed transaction reconciles article, signals, and mentions
    Backend-->>UI: Extraction, matching, signals and warnings
    UI->>Backend: GET /api/v1/graph/downstream/{entity_id}
    Backend->>DB: Directed shortest-path reachability up to requested hop limit
    DB-->>UI: Reachable entity IDs and paths through backend
```

News signals have no generated severity, risk, or delay. A mention is not proof of an effect. No configured keyword means no signal. Ambiguous and unmatched entities receive no fabricated graph ID. RSS failures are reported individually; successful feeds remain usable. Manually edited text is marked as manual input.

## Research graph and link inference

The importer reads a connected named SAMPOQ subset from the existing processed graph and preserves node IDs. The local view has 160 entities and 319 observed directed relationships. It does not assign risk scores or transit times.

```mermaid
sequenceDiagram
    participant UI as React dashboard
    participant Backend as Backend FastAPI
    participant Predictor as Existing link predictor
    participant Data as Original graph and feature files
    participant Model as Preserved GraphSAGE checkpoint
    UI->>Backend: POST /api/v1/link-predictions with source and target IDs
    Backend->>Backend: Validate request IDs
    Backend->>Predictor: score_pair with exact research IDs
    Predictor->>Data: Rebuild original training graph context on first use
    Predictor->>Model: Load compatible weights and encode training graph
    Predictor->>Predictor: Resolve indices, decode pair, validate finite output
    Predictor-->>Backend: Experimental LinkPredictionRecord
    Backend->>Backend: Validate response schema and requested IDs
    Backend-->>UI: Real uncalibrated link score, metadata and warnings
```

The default checkpoint selects 136 ordered features from the existing feature pipeline. This flow does not retrain the model. The dot-product decoder is symmetric and cannot distinguish pair direction. Scores are not stored as risk/delay predictions. `/api/v1/predictions` and `/api/v1/disruptions` remain separate caller-supplied storage APIs.

Errors are explicit: invalid request `422`, unknown stored article or ML node `404`, identity conflict `409`, malformed upstream/model output `502`, and unavailable inference/NLP/Neo4j `503`. No error returns a fake score.

Canonical article identity is resolved before extraction. Graph failures report confirmed NLP persistence and a stored-ID retry endpoint; NLP and Neo4j do not share a distributed transaction. See [identity, provenance, and consistency](../integration/news_consistency.md).
