import csv
from scripts.import_research_graph import ROOT, research_view


def test_import_view_preserves_ml_ids_and_never_assigns_risk_or_delays():
    nodes, links = research_view(limit=20)
    assert len(nodes) == 20 and links
    ids = {node["id"] for node in nodes}
    assert "sampoq:ticker:AAPL" in ids
    with (ROOT / "datasets/training/node_index_mapping.csv").open() as stream:
        ml_ids = {row["node_id"] for row in csv.DictReader(stream)}
    assert ids <= ml_ids
    assert all(node["source_dataset"] == "sampoq" for node in nodes)
    assert all(node.get("risk_score") is None for node in nodes)
    assert all(link.get("transit_days") is None for link in links)
    assert all(link["source_id"] in ids and link["target_id"] in ids for link in links)


def test_import_does_not_treat_anonymous_ids_as_named_companies():
    import pytest
    with pytest.raises(ValueError, match="named SAMPOQ"):
        research_view(root_id="anonnet:n0", limit=20)
