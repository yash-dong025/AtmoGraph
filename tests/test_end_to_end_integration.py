"""End-to-End Cross-Module Integration Tests for AtmoGraph.

Validates the full flow across:
1. News intelligence & Entity extraction (Member 2 - Vidhi)
2. Graph entity matching & Disruption models (Member 1 - Aiman)
3. Multi-hop downstream supply chain ripple traversal
4. GNN Link Prediction contract (Member 3 - Yash)
5. Frontend API data shape compatibility (Member 4 - Supraja)
"""

import csv
from datetime import datetime, timezone
from pathlib import Path
import pytest

from backend.app.models.integration_models import (
    DisruptionCreate,
    DisruptionKind,
    PredictionCreate,
)
from backend.app.models.graph_models import (
    EntityCreate,
    EntityKind,
    RelationCreate,
    RelationKind,
)
from backend.scripts.match_nlp_entities import normalize_name, match_entity
from ml.inference.predict import LinkPredictionRecord


REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def graph_nodes():
    nodes_csv = REPO_ROOT / "backend" / "data" / "nodes.csv"
    nodes = []
    with open(nodes_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            nodes.append(row)
    return nodes


@pytest.fixture(scope="module")
def graph_relationships():
    rels_csv = REPO_ROOT / "backend" / "data" / "relationships.csv"
    rels = []
    with open(rels_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rels.append(row)
    return rels


def test_entity_matching_from_news_text(graph_nodes):
    """Test matching an extracted entity name to the graph node repository."""
    # Simulated NLP extraction output from news headline
    extracted_entity = {
        "text": "Mumbai Port",
        "entity_type": "FACILITY",
        "normalized_name": "Mumbai Port",
    }

    match_result = match_entity(extracted_entity, graph_nodes, threshold=0.80)

    assert match_result["status"] == "matched"
    assert match_result["matched_entity_id"] == "mumbai_port"
    assert match_result["matched_name"] == "Mumbai Port"


def test_disruption_payload_contract(graph_nodes):
    """Test creating and validating a Disruption payload targeting a matched entity."""
    matched_id = "mumbai_port"
    assert any(n["id"] == matched_id for n in graph_nodes)

    disruption = DisruptionCreate(
        id="disr-test-integration-001",
        entity_id=matched_id,
        kind=DisruptionKind.port_closure,
        severity="HIGH",
        description="Monsoon storm closes container terminals.",
        observed_at=datetime.now(timezone.utc),
        risk_score=85.0,
    )

    data = disruption.model_dump(mode="json")
    assert data["id"] == "disr-test-integration-001"
    assert data["entity_id"] == "mumbai_port"
    assert data["kind"] == "PORT_CLOSURE"
    assert data["severity"] == "HIGH"
    assert data["risk_score"] == 85.0


def test_multi_hop_downstream_ripple_simulation(graph_relationships):
    """Simulate downstream traversal from disrupted origin entity."""
    # BFS traversal starting at mumbai_port
    origin = "mumbai_port"
    max_hops = 3

    visited = {origin: 0}
    queue = [(origin, 0)]
    downstream_nodes = []

    while queue:
        curr, hops = queue.pop(0)
        if hops >= max_hops:
            continue

        for rel in graph_relationships:
            if rel["source_id"] == curr:
                target = rel["target_id"]
                if target not in visited:
                    visited[target] = hops + 1
                    downstream_nodes.append({
                        "id": target,
                        "hops": hops + 1,
                        "relationship": rel["kind"],
                    })
                    queue.append((target, hops + 1))

    # Verify downstream propagation:
    # mumbai_port -> bengaluru_warehouse, delhi_warehouse, singapore_warehouse (Hop 1)
    # -> retailers (Hop 2)
    hop_1_nodes = [n["id"] for n in downstream_nodes if n["hops"] == 1]
    hop_2_nodes = [n["id"] for n in downstream_nodes if n["hops"] == 2]

    assert "bengaluru_warehouse" in hop_1_nodes
    assert "delhi_warehouse" in hop_1_nodes
    assert "singapore_warehouse" in hop_1_nodes

    assert "retailer_north" in hop_2_nodes
    assert "retailer_south" in hop_2_nodes
    assert "retailer_east" in hop_2_nodes
    assert "retailer_west" in hop_2_nodes


def test_ml_link_prediction_and_backend_contract():
    """Verify that ML LinkPredictionRecord matches backend PredictionCreate ingestion format."""
    ml_record = LinkPredictionRecord(
        source_id="supplier_india",
        target_id="manufacturer_pune",
        link_score=0.8842,
        source={"id": "supplier_india", "kind": "SUPPLIER"},
        target={"id": "manufacturer_pune", "kind": "MANUFACTURER"},
        model={
            "name": "GraphSAGE-Phase2-c5",
            "version": "v2-struct-cat",
        },
    )

    # Convert ML output into Backend prediction storage format
    # Note: Link score represents link probability, not calibrated disruption risk
    prediction_payload = PredictionCreate(
        id=f"pred-{ml_record.source_id}-{ml_record.target_id}",
        entity_id=ml_record.target_id,
        horizon_days=30,
        predicted_delay_days=2.0,
        risk_score=round(ml_record.link_score * 100, 2),
        model_name=ml_record.model["name"],
    )

    dumped = prediction_payload.model_dump(mode="json")
    assert dumped["entity_id"] == "manufacturer_pune"
    assert dumped["model_name"] == "GraphSAGE-Phase2-c5"
    assert dumped["risk_score"] == 88.42


def test_frontend_data_contract_conformance(graph_nodes, graph_relationships):
    """Verify that graph export data shapes match Frontend TypeScript interfaces."""
    frontend_nodes = [
        {
            "id": n["id"],
            "name": n["name"],
            "kind": n["kind"],
            "country": n["country"],
            "city": n.get("city") or None,
            "risk_score": float(n["risk_score"]),
        }
        for n in graph_nodes
    ]

    frontend_edges = [
        {
            "source": r["source_id"],
            "target": r["target_id"],
            "kind": r["kind"],
            "transit_days": float(r["transit_days"]),
        }
        for r in graph_relationships
    ]

    graph_payload = {"nodes": frontend_nodes, "edges": frontend_edges}

    assert len(graph_payload["nodes"]) == 17
    assert len(graph_payload["edges"]) == 16
    assert graph_payload["nodes"][0]["id"] == "supplier_india"
    assert graph_payload["edges"][0]["source"] == "supplier_india"
