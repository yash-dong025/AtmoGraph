// Cypher schema constraints and indexes for AtmoGraph Neo4j Database

// --- Unique Constraints ---
CREATE CONSTRAINT entity_id IF NOT EXISTS 
FOR (n:Entity) REQUIRE n.id IS UNIQUE;

CREATE CONSTRAINT disruption_id IF NOT EXISTS 
FOR (d:Disruption) REQUIRE d.id IS UNIQUE;

CREATE CONSTRAINT prediction_id IF NOT EXISTS 
FOR (p:Prediction) REQUIRE p.id IS UNIQUE;

// --- Node Property Indexes ---
CREATE INDEX entity_kind IF NOT EXISTS 
FOR (n:Entity) ON (n.kind);

CREATE INDEX entity_risk IF NOT EXISTS 
FOR (n:Entity) ON (n.risk_score);

CREATE INDEX disruption_entity IF NOT EXISTS 
FOR (d:Disruption) ON (d.entity_id);

CREATE INDEX prediction_source IF NOT EXISTS 
FOR (p:Prediction) ON (p.source_id);

