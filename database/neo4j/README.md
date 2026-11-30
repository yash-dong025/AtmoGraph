# AtmoGraph Neo4j Graph Database

This directory houses the schema definitions, index migrations, and operational Cypher queries for the Neo4j graph database powering AtmoGraph.

---

## 1. Schema Overview

The graph database stores entities in a multi-tier supply chain network along with disruption events and ML link predictions.

### 1.1 Node Labels
- **`Entity`**: Represents physical or organizational nodes in the supply chain:
  - Properties: `id` (string, unique), `name` (string), `kind` (string, e.g., `Supplier`, `Port`, `Warehouse`, `Manufacturer`, `Retailer`), `location` (string), `country` (string), `risk_score` (float, 0.0 to 1.0).
- **`Disruption`**: Disruption events extracted from news intelligence feeds:
  - Properties: `id` (string, unique), `entity_id` (string), `title` (string), `description` (string), `severity` (string), `category` (string), `timestamp` (datetime).
- **`Prediction`**: Predicted links from the ML / GraphSAGE pipeline:
  - Properties: `id` (string, unique), `source_id` (string), `target_id` (string), `link_score` (float), `created_at` (datetime).

### 1.2 Relationship Types
- `SHIPS_TO`: Directed movement of goods between nodes (e.g., Supplier $\to$ Port or Port $\to$ Warehouse).
- `DISTRIBUTES_TO`: Distribution legs (e.g., Warehouse $\to$ Manufacturer or Retailer).
- `SUPPLIES`: General procurement relationship.
- `AFFECTS`: Links `Disruption` node to target `Entity`.
- `PREDICTS`: Links `Prediction` node to candidate target `Entity`.

---

## 2. Initialization & Seeding

Database setup can be executed using the automated Python scripts in `backend/scripts/`:

```bash
# 1. Apply unique constraints and indexes
python -m backend.scripts.init_db

# 2. Seed synthetic supply chain graph from CSV data (17 nodes, 16 relationships)
python -m backend.scripts.seed_graph
```

Or execute directly in Neo4j Browser using [`schema.cypher`](file:///Users/yash/Desktop/Infotact/database/neo4j/schema.cypher) and [`queries.cypher`](file:///Users/yash/Desktop/Infotact/database/neo4j/queries.cypher).

---

## 3. Configuration

Neo4j connection parameters are configured via environment variables:
- `NEO4J_URI`: Bolt connection string (default: `bolt://localhost:7687`)
- `NEO4J_USER`: Neo4j username (default: `neo4j`)
- `NEO4J_PASSWORD`: Neo4j password (e.g., `password123`)
- `NEO4J_DATABASE`: Target database name (default: `neo4j`)

