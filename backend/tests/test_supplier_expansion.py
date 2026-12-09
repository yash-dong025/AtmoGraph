"""Independent canonical entity import tests with explicit repository mocks."""
from __future__ import annotations

import csv
import importlib

from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest


@pytest.fixture
def expansion(monkeypatch, tmp_path):
    service = importlib.import_module('app.services.supplier_evidence_service')
    repository = importlib.import_module('app.repositories.supplier_evidence_repository')
    nodes_path = tmp_path / 'nodes.csv'
    mapping_path = tmp_path / 'mapping.csv'
    rows = [
        {'company_id': 'sampoq:ticker:NVDA', 'company_name': 'NVIDIA Corporation', 'name_variants': 'NVIDIA | Nvidia Corp.', 'source_dataset': 'sampoq', 'name_is_anonymised': '', 'cik': '1045810', 'country': '', 'ticker': 'NVDA'},
        {'company_id': 'sampoq:ticker:AMD', 'company_name': 'Advanced Micro Devices, Inc.', 'name_variants': 'AMD', 'source_dataset': 'sampoq', 'name_is_anonymised': '', 'cik': '2488', 'country': '', 'ticker': 'AMD'},
        {'company_id': 'anonnet:n0', 'company_name': 'Anonymous Company', 'name_variants': '', 'source_dataset': 'anonnet', 'name_is_anonymised': 'true', 'cik': '', 'country': ''},
        {'company_id': 'sampoq:anonymous', 'company_name': 'Masked Company', 'name_variants': '', 'source_dataset': 'sampoq', 'name_is_anonymised': '1', 'cik': '', 'country': ''},
        {'company_id': 'sampoq:notmapped', 'company_name': 'Not Mapped Company', 'name_variants': '', 'source_dataset': 'sampoq', 'name_is_anonymised': '', 'cik': '', 'country': ''},
    ]
    fields = ['company_id','company_name','name_variants','source_dataset','name_is_anonymised','cik','country','ticker']
    def write_nodes():
        with nodes_path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    write_nodes()
    mapping_path.write_text('node_id,node_index\nsampoq:ticker:NVDA,0\nsampoq:ticker:AMD,1\nanonnet:n0,2\nsampoq:anonymous,3\n')
    monkeypatch.setattr(service, 'RESEARCH_NODES_PATH', nodes_path)
    monkeypatch.setattr(service, 'TRAINING_MAPPING_PATH', mapping_path)
    return {'service': service, 'repository': repository, 'nodes': nodes_path, 'mapping': mapping_path, 'rows': rows, 'write_nodes': write_nodes}


def load(expansion, node_id='sampoq:ticker:NVDA', expected_cik='1045810'):
    return expansion['service'].load_canonical_evidence_entity(node_id, expected_cik)


def test_canonical_named_original_ml_index_entity_has_exact_identity_and_unknown_country(expansion):
    result = load(expansion)
    assert result['id'] == 'sampoq:ticker:NVDA'
    assert result['name'] == 'NVIDIA Corporation'
    assert result['cik'] == '0001045810'
    assert result['source_dataset'] == 'sampoq'
    assert result['ml_available'] is True and result['evidence_only'] is True
    assert result['country'] is None and result.get('city') is None
    assert 'risk_score' not in result and 'predicted_delay_days' not in result


def test_exact_amd_id_and_cik_are_used_instead_of_ambiguous_name_guess(expansion):
    result = load(expansion, 'sampoq:ticker:AMD', '2488')
    assert result['name'] == 'Advanced Micro Devices, Inc.'
    assert result['cik'] == '0000002488'
    with pytest.raises(ValidationError):
        load(expansion, 'AMD', '2488')


@pytest.mark.parametrize('node_id', ['sampoq:unknown', 'anonnet:n0', 'sampoq:anonymous', 'sampoq:notmapped'])
def test_unknown_anonymized_or_non_original_graph_entities_rejected(expansion, node_id):
    with pytest.raises((HTTPException, ValidationError)) as error:
        load(expansion, node_id, None)
    if isinstance(error.value, ValidationError):
        assert node_id == 'anonnet:n0'
    else:
        assert error.value.status_code in {404, 409, 422}


def test_wrong_expected_cik_fails_closed(expansion):
    with pytest.raises(HTTPException) as error:
        load(expansion, expected_cik='2488')
    assert error.value.status_code == 409


def test_missing_canonical_artifact_returns_clear_unavailable(expansion):
    expansion['nodes'].unlink()
    with pytest.raises(HTTPException) as error:
        load(expansion)
    assert error.value.status_code == 503


def test_conflicting_duplicate_canonical_id_rejected(expansion):
    expansion['rows'].append({**expansion['rows'][0], 'company_name': 'Wrong Company', 'cik': '999'})
    expansion['write_nodes']()
    with pytest.raises(HTTPException) as error:
        load(expansion)
    assert error.value.status_code in {409, 503}


def test_entity_import_api_rejects_untrusted_fields_and_preserves_canonical_output(expansion, monkeypatch):
    main = importlib.import_module('app.main')
    calls = []
    def store(data):
        calls.append(data)
        return {'entity': data, 'created': True}
    monkeypatch.setattr(expansion['repository'], 'import_evidence_entity', store)
    with TestClient(main.app) as client:
        result = client.post('/api/v1/supplier-evidence/entities/import', json={'entity_id': 'sampoq:ticker:NVDA', 'expected_cik': '1045810'})
        assert result.status_code == 200, result.text
        payload = result.json()
        assert payload['created'] is True
        assert payload['identity_basis'] == 'canonical_named_sampoq_and_training_index'
        assert payload['entity']['id'] == 'sampoq:ticker:NVDA'
        assert len(calls) == 1
        bad = client.post('/api/v1/supplier-evidence/entities/import', json={'entity_id': 'sampoq:ticker:NVDA', 'expected_cik': '1045810', 'name': 'Invented Company', 'risk_score': 0})
        assert bad.status_code == 422
        assert len(calls) == 1


@pytest.mark.parametrize('payload,status', [
    ({'entity_id': 'AMD', 'expected_cik': '2488'}, 422),
    ({'entity_id': 'anonnet:n0'}, 422),
    ({'entity_id': 'sampoq:unknown'}, 404),
    ({'entity_id': 'sampoq:ticker:NVDA', 'expected_cik': '2488'}, 409),
])
def test_entity_import_api_fails_before_repository_on_unknown_or_wrong_identity(expansion, monkeypatch, payload, status):
    main = importlib.import_module('app.main')
    monkeypatch.setattr(expansion['repository'], 'import_evidence_entity', lambda *args: pytest.fail('Rejected identities must not write entities'))
    with TestClient(main.app) as client:
        assert client.post('/api/v1/supplier-evidence/entities/import', json=payload).status_code == status
