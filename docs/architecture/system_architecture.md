# AtmoGraph System Architecture

**Document:** System Architecture Specification  
**Project:** AtmoGraph — Supply Chain Ripple Effect Predictor  

---

## 1. High-Level Architecture Overview

AtmoGraph is designed around four decoupled, cohesive tiers:

```mermaid
flowchart TD
    subgraph Data Sources
        RSS[Public RSS Feeds]
        GDELT[GDELT News Stream]
        Bench[Research Graph Datasets\nIC-SPLC, SAMPOQ, AnonNet]
    end

    subgraph "Tier 1: NLP & Ingestion (Vidhi)"
        Ingest[News Feed Ingestor]
        Dedupe[Article Deduplication & Normalization]
        NER[spaCy NER & Pattern Matcher]
        Fuzzy[RapidFuzz Entity Resolver]
        Classify[Disruption Event Classifier]
    end

    subgraph "Tier 2: Backend API & Storage (Aiman)"
        API[FastAPI Gateway]
        Repo[Graph Repository & Traversal Engine]
        DB[(Neo4j Graph Database\nNodes: Entity, Disruption, Prediction\nEdges: SHIPS_TO, DISTRIBUTES_TO)]
    end

    subgraph "Tier 3: Machine Learning & GNN (Yash)"
        FeatEng[Feature Engineering\n146-d Feature Matrix]
        GNN[PyG GraphSAGE GNN\nLink Prediction Architecture]
        Eval[Phase 2 Protocol Suite & Baseline Benchmarks]
    end

    subgraph "Tier 4: Frontend UI (Supraja)"
        ReactUI[React 18 + TypeScript Dashboard]
        GraphVis[D3.js Network Visualization]
        DownstreamUI[Ripple Effect Traversal Explorer]
    end

    RSS --> Ingest
    GDELT --> Ingest
    Ingest --> Dedupe --> NER --> Fuzzy --> Classify
    Classify -->|POST /api/v1/disruptions| API

    Bench --> FeatEng --> GNN --> Eval
    GNN -.->|POST /api/v1/predictions| API

    API <--> Repo <--> DB

    ReactUI -->|GET /health| API
    ReactUI -->|GET /api/v1/graph| API
    ReactUI -->|GET /api/v1/graph/downstream/:id| API
    GraphVis --- ReactUI
    DownstreamUI --- ReactUI
```

---

## 2. Component Breakdown

### 2.1 NLP Intelligence Service (`atmograph-nlp/`)
- Ingestion engine polling configured maritime, supply chain, and logistics news feeds.
- Entity extraction using spaCy `en_core_web_sm` pipeline augmented with domain-specific patterns (ports, terminals, canals, logistics providers).
- Entity resolution using RapidFuzz matching extracted text strings against known entities in the Neo4j supply chain dictionary.
- Rule-based & heuristic classifier categorizing events into `FLOOD`, `STRIKE`, `PORT_CLOSURE`, `FIRE`, `EARTHQUAKE`, or `TRANSPORT_DELAY`.

### 2.2 Backend & Graph Engine (`backend/`)
- High-performance FastAPI server exposing typed REST endpoints with Pydantic v2 data validation.
- Neo4j official Python driver managing thread-safe connection pooling to local Neo4j Desktop or Community edition.
- Multi-hop graph traversal algorithms computing downstream supply-chain cascade blast radiuses.

### 2.3 ML & GNN Research Engine (`ml/`)
- PyTorch Geometric implementation of inductive GraphSAGE graph neural networks for edge link prediction.
- Standardized, reproducible protocols (Protocols A, B, C, D) controlling for reverse-edge leakage and cross-source feature collapse.
- Isolated synthetic test suite validating inference data contracts without requiring multi-gigabyte raw datasets.

### 2.4 Interactive Frontend (`frontend/`)
- Modern Vite + React 18 single page application built with TypeScript.
- Real-time status reporting on database and backend API health.
- Interactive table and downstream ripple effect explorer allowing operators to select any port, supplier, or warehouse and compute supply chain vulnerabilities up to 6 hops away.

