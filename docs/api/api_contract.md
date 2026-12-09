# AtmoGraph System & API Integration Contracts

**Document Version:** 1.1.0

**Status:** Link-prediction contract validated locally; team review pending
**Authors:** Team Integration Lead (Member 1: Aiman, Member 2: Vidhi, Member 3: Yash, Member 4: Supraja)  

---

## 1. Overview & Data Flow

AtmoGraph operates as four decoupled, cooperative modules:
1. **NLP Service (`atmograph-nlp/`, Vidhi):** Ingests RSS and GDELT news feeds, extracts named entities (facilities, ports, materials, companies) via spaCy and fuzzy string matching, categorizes disruption signals, and posts events to the backend.
2. **Backend API (`backend/`, Aiman):** FastAPI REST application managing graph persistence, disruption registration, prediction storage, and ripple effect traversals in Neo4j.
3. **Graph Neural Network Engine (`ml/`, Yash):** PyG GraphSAGE link prediction evaluating directed supplier-customer edge likelihoods. The backend exposes ML scores through a read-only inference adapter; link scores are **not** stored as risk or delay predictions.
4. **Frontend Dashboard (`frontend/`, Supraja):** Interactive React/TypeScript web UI displaying supply chain topology, live disruptions, and downstream blast radiuses.

---

## 2. Contract 1: NLP Service $\to$ Backend API

When the NLP service detects a supply-chain disruption event referencing an entity known to the supply chain graph, it submits a disruption event to the backend.

- **Endpoint:** `POST /api/v1/disruptions`
- **Content-Type:** `application/json`
- **Status Code:** `201 Created`

### JSON Schema
```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "title": "DisruptionCreate",
  "type": "object",
  "required": ["id", "entity_id", "kind", "severity", "description", "risk_score"],
  "properties": {
    "id": {
      "type": "string",
      "minLength": 1,
      "maxLength": 100
    },
    "entity_id": {
      "type": "string",
      "description": "Unique identifier of the affected entity in Neo4j (e.g. mumbai_port, nhava_sheva_dock)"
    },
    "kind": {
      "type": "string",
      "enum": ["FLOOD", "STRIKE", "PORT_CLOSURE", "FIRE", "EARTHQUAKE", "TRANSPORT_DELAY", "OTHER"]
    },
    "severity": {
      "type": "string",
      "enum": ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    },
    "description": {
      "type": "string",
      "minLength": 1,
      "maxLength": 2000
    },
    "observed_at": {
      "type": "string",
      "format": "date-time"
    },
    "risk_score": {
      "type": "number",
      "minimum": 0,
      "maximum": 100
    }
  }
}
```

### Sample Payload
```json
{
  "id": "disr-2026-mumbai-001",
  "entity_id": "mumbai_port",
  "kind": "PORT_CLOSURE",
  "severity": "HIGH",
  "description": "Dockworkers strike and severe monsoon flooding halts container operations at terminal 2.",
  "observed_at": "2026-11-30T10:00:00Z",
  "risk_score": 85.0
}
```

---

## 3. Contract 2: Backend API $\to$ Neo4j Graph Database

The backend maintains graph state, relationships, and traversal paths using parameterized Cypher queries.

### 3.1 Node Labels & Schema
- `(:Entity {id: STRING, name: STRING, kind: STRING, country: STRING, city: STRING, risk_score: FLOAT})`
- `(:Disruption {id: STRING, entity_id: STRING, kind: STRING, severity: STRING, description: STRING, observed_at: DATETIME, risk_score: FLOAT})`
- `(:Prediction {id: STRING, entity_id: STRING, horizon_days: INTEGER, predicted_delay_days: FLOAT, risk_score: FLOAT, model_name: STRING, generated_at: DATETIME})`

### 3.2 Relationships
- `(source:Entity)-[:SHIPS_TO {transit_days: FLOAT}]->(target:Entity)`
- `(source:Entity)-[:DISTRIBUTES_TO {transit_days: FLOAT}]->(target:Entity)`
- `(source:Entity)-[:SUPPLIES_TO {transit_days: FLOAT}]->(target:Entity)`
- `(d:Disruption)-[:AFFECTS]->(e:Entity)`
- `(p:Prediction)-[:PREDICTS_FOR]->(e:Entity)`

### 3.3 Ripple Effect Traversal Query
```cypher
MATCH path = (origin:Entity {id: $entity_id})-[:SHIPS_TO|DISTRIBUTES_TO|SUPPLIES_TO*1..$max_hops]->(downstream:Entity)
RETURN downstream.id AS id,
       downstream.name AS name,
       downstream.kind AS kind,
       downstream.country AS country,
       length(path) AS hops,
       downstream.risk_score AS risk_score
ORDER BY hops ASC, risk_score DESC
LIMIT $limit;
```

---

## 4. Contract 3: Backend $\leftrightarrow$ Machine Learning Engine

The ML module supports one task: **directed supplier $\to$ customer link prediction** (whether a directed relationship exists between two research graph nodes).

> [!IMPORTANT]
> **Scientific Integrity Notice:** A link score is an uncalibrated model score. It is **not** a calibrated probability, a disruption-risk score, or a shipment-delay forecast. The research datasets contain no verified company-level disruption labels. Do not multiply, threshold, or map a link score into `risk_score` or `predicted_delay_days`.

### 4.1 Graph Context and Node IDs
- The ML graph has **130,020 nodes** and **166,690 directed edges** (`supplier -> customer`).
- The processed node matrix has **146 features**; the preserved original checkpoint uses the 136-feature contract (8 static flags + 128 IC-SPLC embedding dimensions).
- ML node IDs are namespaced research IDs such as `sampoq:*`, `icsplc:*`, and `anonnet:*`. `ic_splc` is a dataset label, not the IC-SPLC node ID prefix.
- Backend demo IDs such as `supplier_india` and `mumbai_port` are a separate graph. There is no ID mapping between the two graphs. Unknown ML IDs must be rejected, never silently mapped or assigned a fabricated score.

### 4.2 ML Output Contract (`ml/inference/predict.py`)
`LinkPredictionRecord` is the authoritative response shape:
The following values illustrate the shape; they are not measured predictions.
```json
{
  "source_id": "sampoq:0000320193",
  "target_id": "anonnet:n0",
  "link_score": 0.42,
  "source": {
    "id": "sampoq:0000320193",
    "node_index": 123,
    "source_dataset": "sampoq",
    "has_embedding": false
  },
  "target": {
    "id": "anonnet:n0",
    "node_index": 0,
    "source_dataset": "anonnet",
    "has_embedding": false
  },
  "model": {
    "name": "GraphSAGE",
    "type": "sage",
    "version": "sage:link_prediction:seed42",
    "dataset_version": "atmo_graph_v1_015d0c924af0",
    "protocol": "original_random_split",
    "feature_config": null,
    "checkpoint_path": "ml/experiments/graphsage_link_prediction/checkpoint.pt"
  },
  "task": "link_prediction",
  "score_type": "model_score",
  "score_semantics": "Uncalibrated GraphSAGE score ...",
  "probability_calibrated": false,
  "prediction_status": "experimental",
  "warnings": [
    "This is a directed supplier/customer link score, not a disruption-risk prediction.",
    "The link score is uncalibrated and must not be interpreted as a verified probability.",
    "No verified company-level risk labels exist in the current datasets.",
    "The current dot-product decoder is symmetric and cannot distinguish link direction."
  ]
}
```

Contract rules:
- `task` is always `link_prediction`; `score_type` is always `model_score`.
- `link_score` is finite and in `[0, 1]`; it is not calibrated.
- `probability_calibrated` is always `false`; `prediction_status` remains `experimental`.
- `source_id`, `target_id`, and their metadata are required, and the IDs must differ. Each ID must contain 1–200 printable characters without whitespace; IDs are never stripped or remapped. Metadata IDs must match the request IDs.
- No `risk_score`, `risk_level`, `predicted_delay_days`, `horizon_days`, or severity labels are part of this record.

### 4.3 Backend Inference Adapter
- **Endpoint:** `POST /api/v1/link-predictions`
- **Content-Type:** `application/json`
- **Status Code:** `200 OK`

Request:
```json
{
  "source_id": "sampoq:0000320193",
  "target_id": "anonnet:n0"
}
```

Response: the `LinkPredictionRecord` object from section 4.2, validated by the backend's `LinkPredictionResponse` model and declared in OpenAPI (`/openapi.json`, browsable at `/docs`). Extra response fields, non-numeric scores, non-finite scores, and mismatched IDs are rejected.

The graph and training pairs are directed, but the existing dot-product decoder is symmetric: reversing a pair produces the same score. Cross-source pairs were not included in the source-matched evaluation; cross-source scores have no demonstrated evaluation performance.

Error behavior:
| Status | Meaning |
|---|---|
| `404` | Source or target node ID is not present in the ML graph. No score is generated. |
| `422` | Malformed request, identical source/target, or unsupported field. No score is generated. |
| `503` | Missing checkpoint/graph/features/dependencies, model initialization failure, or adapter/scoring failure. No score is returned. |
| `502` | Invalid model logits (including NaN/infinity or wrong shape), malformed record, or mismatched response IDs. No score is returned. |

Errors use FastAPI's `{"detail": ...}` format. Request-schema errors use its standard validation-detail list. No error includes a fallback `link_score`.

The adapter loads `ml/experiments/graphsage_link_prediction/checkpoint.pt` by default. Set `ML_LINK_CHECKPOINT` in the backend process environment before startup to select another compatible local checkpoint; restart the process after changing the checkpoint or datasets. Checkpoints trained on other split protocols are rejected rather than scored with the wrong graph context. Feature names and model dimensions must match; incompatible feature configurations fail explicitly. The checkpoint is gitignored: obtain the existing trusted artifact for a fresh clone. Integration does not require retraining.

From the repository root, install `backend/requirements.txt` and `ml/requirements-ml.txt` in the same Python environment. Start the backend from the repository root with `python -m uvicorn app.main:app --app-dir backend --port 8000` so both `app` and `ml` are importable. Link inference does not query Neo4j.

Graph context is rebuilt using the existing feature pipeline and these files:

- `datasets/processed/graph/{nodes.csv,edges.csv,node_features.csv}`
- `datasets/training/{node_index_mapping.csv,edge_index.csv,node_embeddings.parquet,dataset_splits.json}`

Node indices come from `node_index_mapping.csv`, with ordered checkpoint features selected from the existing feature builder. Only training edges are used for message passing. The predictor and embeddings are cached in process. The original checkpoint has no graph fingerprint or fitted preprocessing state; preserve the original datasets and splits. Matching feature names alone does not prove dataset identity.

### 4.4 Prediction Storage Is Not Link Inference
The existing storage endpoint remains available for callers that already own a risk/delay prediction:
- **Endpoint:** `POST /api/v1/predictions`
- **Status Code:** `201 Created`

Its required fields (`horizon_days`, `predicted_delay_days`, `risk_score`, `model_name`) must be supplied by a validated model or process. The backend does not derive them from `POST /api/v1/link-predictions`, and no disruption-risk or delay model currently exists in the ML module.

---

## 5. Contract 4: Backend API $\to$ Frontend Dashboard

### Integrated local news and graph workflow

The local launcher runs the backend on `8010`, the existing NLP service on `8011`, and React on `3000`. See [the complete local demo guide](../integration/local_demo.md). The connected view imports real named SAMPOQ companies with unchanged ML IDs, so no inferred mapping between backend demo IDs and research IDs is needed. The original demo graph and storage APIs remain separate.

| Method | Endpoint | Behavior |
|---|---|---|
| GET | `/api/v1/news?limit=200` | Lists RSS articles newest-publication first by default; explicit manual/mock/all archive filters remain available. |
| POST | `/api/v1/news/ingest` | Calls real public RSS ingestion; returns saved/duplicate/feed-success/feed-failure counters. |
| POST | `/api/v1/news/analyze-recent?limit=10` | Bodyless bounded analysis of validated canonical RSS candidates; returns counts, partial failures and cache/completion metadata. |
| POST | `/api/v1/news/analyze` | Submits manual/mock text, extracts entities, and commits an article analysis. |
| POST | `/api/v1/news/analyze/{article_id}` | Analyzes the canonical stored article; accepts no request body or provenance overrides. |
| GET | `/api/v1/news/signals` | Lists RSS-derived signals by publication instant by default; filters before pagination. |
| GET | `/api/v1/news/health` | Reports the existing NLP model availability. |

Article analysis accepts `title` (1–1000 characters), `description` (up to 20000 characters), `source`, `url`, optional `published_at`, and `source_type` (`manual` or `mock`; default `manual`). Raw submissions cannot claim RSS provenance. RSS articles must be analyzed through the bodyless stored-ID endpoint. Response fields are `article`, `annotation`, `matches`, `matched_entity_ids`, `signals`, `warnings`, canonical `article_id`, `nlp_status: "stored"`, `graph_status: "committed"`, and `analysis_revision`. NLP annotation output retains its model name, mention offsets, taxonomy labels, and extraction methods. Same-content submissions from the same origin return the actual stored article and preserve its ID and provenance. Changed content reusing an existing URL/ID, cross-origin duplicates, and ambiguous identity keys return `409`.

Only unique exact names or explicit dataset aliases receive an entity ID. Fuzzy/ambiguous matches remain review suggestions. An unmatched company is never created or mapped to an anonymous node automatically. Matching uses the bounded imported research view; graph matching is not complete company coverage.

News signals are keyword evidence with `verification_status: "unverified"` and `detection_method: "keyword_rule_v1"`. They are stored as `NewsSignal` records connected to `NewsArticle` and mentioned `Entity` records. They contain no inferred risk, severity, or delay. Absence of a configured keyword creates no signal. A company mention is not proof that the company is affected. Keyword rules have no claimed classifier accuracy or negation handling.

News errors use the existing FastAPI `detail` convention: `422` for invalid requests, `404` for unknown stored IDs, `409` for identity conflicts, `502` for malformed or mismatched NLP output, and `503` for unavailable NLP or Neo4j. A graph failure after NLP persistence returns structured `detail` with canonical `article_id`, `nlp_status: "stored"`, `graph_status: "not_committed"`, and `retry_endpoint`. Retry that endpoint without a body. A timeout before a valid NLP response leaves persistence unknown. Article/provenance, analysis, signals, and mention reconciliation commit in one Neo4j transaction; NLP JSON and Neo4j do not share a distributed transaction. See [identity and consistency rules](../integration/news_consistency.md).

The downstream response contains `source_id`, `max_hops`, and `downstream` entries with `entity_id`, `name`, `kind`, `country`, `hops`, and `path`. The React types now use `entity_id` and `path` to match the actual backend. Imported research relationships have no measured `transit_days`, and imported companies have no model-generated `risk_score`; missing properties remain null/absent.

The frontend interacts with the backend over HTTP JSON REST endpoints:

### 5.1 Health Check
- `GET /health`
- **Response:**
  ```json
  {
    "status": "healthy",
    "database": "connected"
  }
  ```

### 5.2 Full Graph Export
- `GET /api/v1/graph?limit=500`
- **Response:**
  ```json
  {
    "nodes": [
      {
        "id": "mumbai_port",
        "name": "Port of Mumbai",
        "kind": "PORT",
        "country": "India",
        "city": "Mumbai",
        "risk_score": 0.0
      }
    ],
    "edges": [
      {
        "source": "supplier_gujarat_chem",
        "target": "mumbai_port",
        "kind": "SHIPS_TO",
        "transit_days": 2.5
      }
    ]
  }
  ```

### 5.3 Downstream Ripple Effect Analysis
- `GET /api/v1/graph/downstream/{entity_id}?max_hops=3&limit=100`
- **Response:**
  ```json
  {
    "source_id": "mumbai_port",
    "max_hops": 3,
    "downstream": [
      {
        "id": "warehouse_bhiwandi",
        "name": "Bhiwandi Central Hub",
        "kind": "WAREHOUSE",
        "country": "India",
        "hops": 1,
        "risk_score": 0.0
      },
      {
        "id": "delhi_retail_depot",
        "name": "Delhi NCR Depot",
        "kind": "RETAILER",
        "country": "India",
        "hops": 2,
        "risk_score": 0.0
      }
    ]
  }
  ```

### 5.4 Get Entity Predictions
- `GET /api/v1/predictions/{entity_id}`
- **Response:**
  ```json
  [
    {
      "id": "pred-graphsage-001",
      "entity_id": "mumbai_port",
      "horizon_days": 30,
      "predicted_delay_days": 4.5,
      "risk_score": 67.5,
      "model_name": "GraphSAGE-Phase2-c5",
      "generated_at": "2026-11-30T12:00:00Z"
    }
  ]
  ```

> These are stored caller-supplied prediction records, not ML link-prediction output. Do not derive them from `POST /api/v1/link-predictions`.


## Live RSS defaults

The integrated backend automatically fetches real RSS at startup and every five minutes while it runs. Visible dashboard pages read stored headlines, signals and monitor status every 30 seconds. Headline cards are independent of keyword signal detection. Manual/mock records remain stored but are excluded from default news, signals, counts and map highlights. `GET /api/v1/news` accepts `source_type=rss|manual|mock|all`, `order=published_desc|ingested`, `limit` and `offset`; signals accept origin, limit and offset. Publication dates are not fabricated. See [live RSS workflow and error/cache semantics](../integration/live_news.md).

## SEC supplier evidence

The additive `/api/v1/supplier-evidence` API discovers SEC filings and stores explicit review decisions separately from the research graph. It does not generate company-risk probabilities, delays, or ML relationship scores.

| Endpoint | Contract |
| --- | --- |
| `GET /sec/status` | Configuration status only; no SEC contact address is returned. |
| `GET /sec/companies/{cik}/filings?limit=3` | Identified, bounded SEC submissions discovery; returns actual source fetch time and cache state. |
| `POST /sec/filings/import` | Strict body: `cik`, `accession`. Primary document URL comes from issuer submissions, never caller text. |
| `GET /filings`, `GET /filings/{filing_id}` | Stored canonical source metadata and initial passages; full text is not returned. |
| `POST /filings/{filing_id}/passages/search` | Strict body: literal `term` (2–100 characters), `limit` (1–20). Saves actual source spans without modifying the filing version. |
| `POST /observations` | Strict body: `filing_id`, `passage_id`, `supplier_name`, `customer_name`, `relationship_status`, `scope`, optional `valid_from`/`valid_to`. New assertions start pending; identical repeats preserve existing review history. Provenance comes from stored source evidence. |
| `GET /observations`, `GET /observations/{observation_id}` | Assertions with current version and append-only review history. |
| `POST /observations/{observation_id}/reviews` | `expected_version`, `decision`, `reviewer`, `reviewer_kind`, `reason`; approval also requires distinct existing `supplier_entity_id`, `customer_entity_id` and `identity_notes`. Stale versions return 409. |
| `GET /relationships`, `GET /graph` | Current approved ongoing disclosures with eligible stated validity dates. A separate evidence view; no research `SUPPLIES_TO` write or model-context update occurs. |

Paths in the table follow `/api/v1/supplier-evidence`. Listing endpoints accept bounded `limit` and nonnegative `offset`. Relationship status is `reported_ongoing`, `announced_planned`, `terminated`, or `unknown`; review decisions are `approved`, `rejected`, or `revoked`. `reviewer_kind` is `human` or `agent`, with caller-asserted local attribution rather than authenticated identity. Unknown contract validity stays explicit. Planned or terminated assertions cannot become ongoing evidence edges merely because they were reviewed.

Invalid request schemas return 422, missing evidence/entities 404, conflicts 409, source contract violations 502, and unavailable/unconfigured source or database access 503. External source failures never create substitute filings, relationships or fake scores. See [SEC setup, review workflow and limitations](../integration/sec_relationships.md).

## Continuous source monitor

`GET /api/v1/live-data/status` returns the local monitor's enabled/leader/running state, session start/update timestamps, pending sources, and separate `rss`/`sec` source states. Each source includes its interval, last attempt, last successful source check, next scheduled check, counters, sanitized errors and warnings. SEC status includes per-issuer source timestamps and cache labels. A source attempt or cached metadata read is not automatically a new successful source retrieval.

Bodyless `POST /api/v1/live-data/refresh?source=rss|sec|all` queues the shared background job and returns 202 with `status="queued"`, `sources`, and `queued_at`. Busy/queued/follower requests return 409, invalid bodies/source parameters 422, and disabled/stopping or missing required source configuration 503. No source text, contact address, model parameters or arbitrary URLs are accepted.

The integrated launcher enables server-owned RSS checks every 300 seconds and SEC checks every 900 seconds. Browser automatic polling performs GET requests; dashboard manual source checks use the shared queue. Explicit older ingestion/import APIs remain compatible developer interfaces. Source data collection does not create approved relationships. See [continuous operation and lifecycle limits](../integration/continuous_live_data.md).

## Canonical supplier expansion

`POST /api/v1/supplier-evidence/entities/import` accepts strict `entity_id` and optional `expected_cik`. The server reads the existing named SAMPOQ identity and original ML node index; it does not accept caller-supplied names, country, risk values or new IDs. Existing compatible entities remain unchanged. New identities are marked `evidence_only=true` and excluded from the research graph before pagination. Response fields identify the canonical basis and whether a node was created.

`GET /api/v1/supplier-evidence/filings/{filing_id}/passages/{passage_id}` reads a stored canonical passage linked to that filing. Missing or foreign passages return 404; caller evidence text is never accepted.

SEC discovery accepts optional `forms` as a CSV list of supported form types, filtered before the existing limit. The five-company monitor uses a deduplicated pool of up to two recent general filings and one annual/quarterly filing; the existing three-document attempt limit and issuer rotation remain unchanged. This avoids suppressing manufacturing disclosures behind newer 8-Ks without unbounded retrieval.

The pinned expansion CLI is GET-only by default and requires explicit attributed apply mode to prepare missing evidence and record reviewed assertions. It reports unknown persistence after lost write responses and never transfers rejected/revoked reviews. See [supplier expansion](../integration/supplier_expansion.md) and [risk/delay readiness](../integration/prediction_data_readiness.md). No risk/delay inference endpoint is added.
