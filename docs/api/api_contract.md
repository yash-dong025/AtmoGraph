# AtmoGraph System & API Integration Contracts

**Document Version:** 1.0.0  
**Status:** Approved for Team Integration  
**Authors:** Team Integration Lead (Member 1: Aiman, Member 2: Vidhi, Member 3: Yash, Member 4: Supraja)  

---

## 1. Overview & Data Flow

AtmoGraph operates as four decoupled, cooperative modules:
1. **NLP Service (`atmograph-nlp/`, Vidhi):** Ingests RSS and GDELT news feeds, extracts named entities (facilities, ports, materials, companies) via spaCy and fuzzy string matching, categorizes disruption signals, and posts events to the backend.
2. **Backend API (`backend/`, Aiman):** FastAPI REST application managing graph persistence, disruption registration, prediction storage, and ripple effect traversals in Neo4j.
3. **Graph Neural Network Engine (`ml/`, Yash):** PyG GraphSAGE link prediction evaluating edge likelihoods in supplier-customer networks. Generates `LinkPredictionRecord` objects stored in Neo4j.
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
- `(p:Prediction)-[:PREDICTS]->(e:Entity)`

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

The ML module investigates **link prediction** (predicting whether a directed supplier-customer link exists between two entities).

> [!IMPORTANT]
> **Scientific Integrity Notice:** The ML link score is an uncalibrated link-existence probability. It is **not** a disruption probability or shipment delay forecast. The research datasets contain no verified company-level disruption labels.

### 4.1 Graph Ingestion by ML
The ML pipeline ingests graph topology and node features from the processed datasets in `datasets/processed/` and exports predictions.
- **Node Matrix:** 146 dimensions (18 numeric metadata features + 128 IC-SPLC embeddings).
- **Edge Direction:** Directed (Supplier $\to$ Customer).

### 4.2 ML Output Contract (`ml/inference/predict.py`)
```python
@dataclass(frozen=True)
class LinkPredictionRecord:
    source_id: str
    target_id: str
    link_score: float         # 0.0 to 1.0 (likelihood of directed link existing)
    model_name: str           # e.g. "GraphSAGE-Phase2-c5"
    feature_version: str      # e.g. "v2-struct-cat"
    generated_at: str         # ISO 8601 UTC timestamp
```

### 4.3 Storing Prediction in Backend
- **Endpoint:** `POST /api/v1/predictions`
- **Content-Type:** `application/json`
- **Status Code:** `201 Created`

```json
{
  "id": "pred-graphsage-001",
  "entity_id": "mumbai_port",
  "horizon_days": 30,
  "predicted_delay_days": 4.5,
  "risk_score": 67.5,
  "model_name": "GraphSAGE-Phase2-c5",
  "generated_at": "2026-11-30T12:00:00Z"
}
```

---

## 5. Contract 4: Backend API $\to$ Frontend Dashboard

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

