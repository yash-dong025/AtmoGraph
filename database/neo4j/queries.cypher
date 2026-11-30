// Useful Cypher Queries for AtmoGraph Supply Chain Graph Analysis

// 1. Count entities by kind (Supplier, Port, Warehouse, Manufacturer, Retailer)
MATCH (n:Entity) 
RETURN n.kind AS kind, count(*) AS total 
ORDER BY total DESC;

// 2. Count relationship types
MATCH ()-[r]->() 
RETURN type(r) AS relationship_type, count(*) AS count 
ORDER BY count DESC;

// 3. Inspect high-risk entities
MATCH (n:Entity) 
WHERE n.risk_score > 0.0 
RETURN n.id, n.name, n.kind, n.location, n.risk_score 
ORDER BY n.risk_score DESC;

// 4. Downstream ripple effect: find all downstream entities within 1 to 3 hops
// Example: downstream from 'mumbai_port'
MATCH path = (origin:Entity {id: 'mumbai_port'})-[:SHIPS_TO|DISTRIBUTES_TO*1..3]->(downstream:Entity)
RETURN path
LIMIT 50;

// 5. Find disruption events and affected nodes
MATCH (d:Disruption)-[:AFFECTS]->(e:Entity)
RETURN d.id AS disruption_id, d.title AS title, d.severity AS severity, e.id AS entity_id, e.name AS entity_name
ORDER BY d.timestamp DESC;

// 6. Inspect ML link predictions stored in graph
MATCH (p:Prediction)-[:PREDICTS]->(e:Entity)
RETURN p.id, p.source_id, p.target_id, p.link_score, p.created_at
ORDER BY p.link_score DESC
LIMIT 20;

// 7. Full graph overview (Entities and directed relationships)
MATCH (a:Entity)-[r]->(b:Entity)
RETURN a.id AS source, a.name AS source_name, type(r) AS relationship, b.id AS target, b.name AS target_name
LIMIT 100;

