"""Import a bounded, connected SAMPOQ view without changing research IDs."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict, deque
from pathlib import Path

from app.database.neo4j_connection import db
from app.database.schema import initialize_schema

ROOT = Path(__file__).resolve().parents[2]


def research_view(root_id: str = "sampoq:ticker:AAPL", limit: int = 160):
    with (ROOT / "datasets/processed/graph/nodes.csv").open() as stream:
        nodes = {
            row["company_id"]: row for row in csv.DictReader(stream)
            if row["source_dataset"] == "sampoq" and row["name_is_anonymised"].lower() not in {"true", "1"}
        }
    with (ROOT / "datasets/processed/graph/edges.csv").open() as stream:
        edges = [row for row in csv.DictReader(stream)
                 if row["source_company_id"] in nodes and row["target_company_id"] in nodes]
    if root_id not in nodes:
        raise ValueError(f"Root is not a named SAMPOQ node: {root_id}")
    neighbors = defaultdict(set)
    for edge in edges:
        a, b = edge["source_company_id"], edge["target_company_id"]
        neighbors[a].add(b)
        neighbors[b].add(a)
    selected, queue = {root_id}, deque([root_id])
    while queue and len(selected) < limit:
        for node_id in sorted(neighbors[queue.popleft()]):
            if node_id not in selected:
                selected.add(node_id)
                queue.append(node_id)
                if len(selected) == limit:
                    break
    records = []
    for node_id in sorted(selected):
        row = nodes[node_id]
        records.append({
            "id": node_id, "name": row["company_name"], "kind": "COMPANY",
            "country": row["country"] or None, "city": None,
            "source_dataset": "sampoq", "ml_available": True,
            "aliases": sorted(set([row["company_name"], *filter(None, row["name_variants"].split(" | "))])),
        })
    links = [{
        "source_id": row["source_company_id"], "target_id": row["target_company_id"],
        "confidence": float(row["confidence"]), "source_dataset": row["source_datasets"],
        "edge_id": row["edge_id"],
    } for row in edges if row["source_company_id"] in selected and row["target_company_id"] in selected]
    return records, links


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="sampoq:ticker:AAPL")
    parser.add_argument("--limit", type=int, default=160)
    args = parser.parse_args()
    if not 2 <= args.limit <= 1000:
        parser.error("--limit must be between 2 and 1000")
    nodes, links = research_view(args.root, args.limit)
    try:
        db.verify_connection()
        initialize_schema()
        db.query("UNWIND $nodes AS row MERGE (n:Entity {id:row.id}) SET n += row", {"nodes": nodes}, read=False)
        db.query("""
            UNWIND $links AS row
            MATCH (a:Entity {id:row.source_id}), (b:Entity {id:row.target_id})
            MERGE (a)-[r:SUPPLIES_TO]->(b)
            SET r.confidence=row.confidence, r.source_dataset=row.source_dataset,
                r.edge_id=row.edge_id
        """, {"links": links}, read=False)
        print(f"Imported {len(nodes)} named research entities and {len(links)} real directed relationships. No risk or delay values assigned.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
