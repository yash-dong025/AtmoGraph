# AtmoGraph End-to-End Data Flow

**Document:** Data Flow & Event Progression Specification  
**Project:** AtmoGraph — Supply Chain Ripple Effect Predictor  

---

## 1. Disruption Detection & Ripple Propagation Flow

```mermaid
sequenceDiagram
    autonumber
    participant Feed as News RSS / GDELT
    participant NLP as Member 2: NLP Service
    participant Backend as Member 1: FastAPI Gateway
    participant Neo4j as Member 1: Neo4j DBMS
    participant UI as Member 4: React Dashboard

    Feed->>NLP: Fetch raw RSS XML article items
    NLP->>NLP: Deduplicate by normalized URL & hash
    NLP->>NLP: Extract entities (spaCy NER + patterns)
    NLP->>NLP: Match mention to Graph Entity (RapidFuzz >= 80% threshold)
    NLP->>NLP: Classify disruption event & calculate risk score

    NLP->>Backend: POST /api/v1/disruptions {id, entity_id, kind, severity, risk_score}
    Backend->>Neo4j: Validate entity exists: MATCH (e:Entity {id: $entity_id})
    Backend->>Neo4j: CREATE (:Disruption)-[:AFFECTS]->(e) & update e.risk_score
    Backend-->>NLP: 201 Created

    UI->>Backend: GET /api/v1/graph/downstream/mumbai_port?max_hops=3
    Backend->>Neo4j: Cypher multi-hop traversal query
    Neo4j-->>Backend: Nodes reached along SHIPS_TO / DISTRIBUTES_TO paths
    Backend-->>UI: Return list of impacted downstream nodes with hop distance & risks
    UI->>UI: Highlight affected supply chain paths in dashboard
```

---

## 2. ML Training, Inference, and Graph Augmentation Flow

```mermaid
sequenceDiagram
    autonumber
    participant Data as Processed Graph Data
    participant Feat as Feature Engineering
    participant Model as PyG GraphSAGE GNN
    participant Backend as FastAPI Gateway
    participant Neo4j as Neo4j DBMS

    Data->>Feat: Read edge index, node metadata & IC-SPLC embeddings
    Feat->>Model: Construct 146-d node feature matrix & negative samples
    Model->>Model: Train inductive GraphSAGE with neighbor sampling
    Model->>Model: Predict candidate links between supplier and customer nodes
    Model->>Backend: POST /api/v1/predictions {entity_id, model_name, risk_score, delay_days}
    Backend->>Neo4j: CREATE (:Prediction)-[:PREDICTS]->(Entity)
    Backend-->>Model: 201 Created
```

