"""Independent pinned-manifest expansion tests; all backend HTTP is mocked."""
from __future__ import annotations

from copy import deepcopy
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts/expand_supplier_evidence.py'


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def canonical_hash(value):
    return digest(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False))


@pytest.fixture
def expansion():
    spec = importlib.util.spec_from_file_location('qa_supplier_expansion', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def bundle(tmp_path):
    text = 'Alpha Components supplies Beta Devices under a component agreement.'
    content_hash = digest('<p>' + text + '</p>')
    cik, accession, document = '0000000002', '0000000002-26-000001', 'beta-20261001.htm'
    filing_id = 'secfiling_' + digest(f'{cik}:{accession}:{document}:{content_hash}')
    passage_id = 'secpass_' + canonical_hash([filing_id, 0, len(text), text])
    source = {'key': 'beta_q3', 'cik': cik, 'accession': accession, 'primary_document': document,
              'filing_id': filing_id, 'content_sha256': content_hash, 'text_sha256': digest(text),
              'filing_date': '2026-10-01', 'report_date': '2026-09-30', 'acceptance_datetime': None, 'company_name': 'Beta Devices'}
    entities = [{'entity_id': 'sampoq:ticker:ALPHA', 'expected_cik': '0000000001', 'canonical_name': 'Alpha Components'},
                {'entity_id': 'sampoq:ticker:BETA', 'expected_cik': cik, 'canonical_name': 'Beta Devices'}]
    case = {'case_id': 'alpha_beta_components', 'source_key': source['key'], 'passage_id': passage_id,
            'search_term': 'Alpha Components',
            'start_char': 0, 'end_char': len(text), 'passage_sha256': digest(text), 'anchors': ['Alpha Components', 'component agreement'],
            'supplier_entity_id': entities[0]['entity_id'], 'customer_entity_id': entities[1]['entity_id'],
            'supplier_name': 'Alpha Components', 'customer_name': 'Beta Devices', 'relationship_status': 'reported_ongoing',
            'scope': 'Component supply disclosed in this synthetic source fixture.', 'valid_from': None, 'valid_to': None,
            'identity_notes': 'Synthetic exact identity mapping for both fixture companies.', 'review_reason': 'Synthetic source passage explicitly describes component supply.'}
    manifest = {'schema_version': 1, 'prepared_at': '2026-12-09T12:00:00Z', 'review_basis': 'Synthetic pinned source fixture; no real supplier verification claimed.', 'sources': [source], 'entities': entities, 'cases': [case]}
    url = f'https://www.sec.gov/Archives/edgar/data/2/{accession.replace("-", "")}/{document}'
    filing = {**{key: value for key, value in source.items() if key != 'key'}, 'source_url': url, 'text_truncated': False, 'retrieved_at': '2026-12-09T11:00:00+00:00'}
    passage = {'id': passage_id, 'start_char': 0, 'end_char': len(text), 'text': text}
    nodes = tmp_path / 'nodes.csv'
    with nodes.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['company_id', 'company_name', 'name_variants', 'source_dataset', 'name_is_anonymised', 'cik'])
        writer.writeheader()
        writer.writerows({'company_id': entity['entity_id'], 'company_name': entity['canonical_name'], 'name_variants': '', 'source_dataset': 'sampoq', 'name_is_anonymised': '', 'cik': entity['expected_cik']} for entity in entities)
    mapping = tmp_path / 'mapping.csv'
    mapping.write_text('node_id,node_index\n' + ''.join(f'{entity["entity_id"]},{number}\n' for number, entity in enumerate(entities)))
    expected = {key: case[key] for key in ['passage_id', 'supplier_name', 'customer_name', 'relationship_status', 'scope', 'valid_from', 'valid_to']}
    expected.update(filing_id=filing_id, evidence=text, source_url=url, source_published_on=source['filing_date'], retrieved_at=filing['retrieved_at'], content_sha256=content_hash, acceptance_datetime=None, filer_context_role=None)
    expected['observation_id'] = 'secobs_' + canonical_hash(expected)
    return {'manifest': manifest, 'filing': filing, 'passage': passage, 'nodes': nodes, 'mapping': mapping, 'expected': expected}


class Backend:
    def __init__(self, bundle):
        self.bundle = bundle
        self.calls = []
        self.history = []
        self.observation = None
        self.missing_source = False
        self.missing_entities = False
        self.source_override = None
        self.passage_override = None
        self.fail_review = False
        self.missing_passage = False
        self.search_items_override = None
    def __call__(self, request):
        method, path = request.method, request.url.path
        payload = json.loads(request.content) if request.content else None
        self.calls.append((method, path, payload))
        if method == 'GET' and '/filings/' in path and '/passages/' not in path:
            return httpx.Response(404) if self.missing_source else httpx.Response(200, json=self.source_override or self.bundle['filing'])
        if method == 'GET' and '/passages/' in path:
            if self.missing_passage:
                return httpx.Response(404)
            return httpx.Response(200, json=self.passage_override or self.bundle['passage'])
        if method == 'GET' and path.startswith('/api/v1/entities/'):
            if self.missing_entities:
                return httpx.Response(404)
            entity_id = path.removeprefix('/api/v1/entities/')
            entity = next(entity for entity in self.bundle['manifest']['entities'] if entity['entity_id'] == entity_id)
            return httpx.Response(200, json={'id': entity_id, 'name': entity['canonical_name'], 'cik': entity['expected_cik'], 'kind': 'COMPANY', 'source_dataset': 'sampoq', 'aliases': [entity['canonical_name']]})
        if method == 'GET' and path == '/api/v1/supplier-evidence/observations':
            return httpx.Response(200, json={'items': self.history, 'limit': 100, 'offset': 0})
        if method == 'GET' and '/observations/' in path:
            return httpx.Response(200, json=self.observation) if self.observation else httpx.Response(404)
        if method == 'POST' and path.endswith('/sec/filings/import'):
            self.missing_source = False
            return httpx.Response(200, json=self.bundle['filing'])
        if method == 'POST' and path.endswith('/passages/search'):
            self.missing_passage = False
            items = [self.bundle['passage']] if self.search_items_override is None else self.search_items_override
            return httpx.Response(200, json={'filing_id': self.bundle['filing']['filing_id'], 'term': payload['term'], 'items': items, 'limit': payload['limit'], 'warnings': []})
        if method == 'POST' and path.endswith('/entities/import'):
            entity = next(entity for entity in self.bundle['manifest']['entities'] if entity['entity_id'] == payload['entity_id'])
            return httpx.Response(200, json={'entity': {'id': entity['entity_id'], 'name': entity['canonical_name'], 'cik': entity['expected_cik'], 'kind': 'COMPANY', 'source_dataset': 'sampoq', 'aliases': [entity['canonical_name']]}, 'created': True})
        if method == 'POST' and path == '/api/v1/supplier-evidence/observations':
            self.observation = {**self.bundle['expected'], 'version': 0, 'review_status': 'pending', 'reviews': []}
            return httpx.Response(200, json=self.observation)
        if method == 'POST' and path.endswith('/reviews'):
            if self.fail_review:
                return httpx.Response(409, json={'detail': 'Synthetic concurrent review'})
            review = {**payload, 'version': 1}
            self.observation = {**self.bundle['expected'], 'version': 1, 'review_status': 'approved', 'reviews': [review]}
            self.history = [self.observation]
            return httpx.Response(200, json=self.observation)
        pytest.fail(f'Unexpected mocked backend request: {method} {path}')


def execute(expansion, bundle, backend, **options):
    with httpx.Client(base_url='http://127.0.0.1:8010', transport=httpx.MockTransport(backend)) as client:
        return expansion.run_expansion(bundle['manifest'], client, nodes_path=bundle['nodes'], mapping_path=bundle['mapping'], **options)


def apply_options():
    return {'apply_reviewed': True, 'reviewer': 'Independent synthetic QA agent', 'reviewer_kind': 'agent'}


def test_default_preview_performs_get_only_and_never_claims_approval(expansion, bundle):
    backend = Backend(bundle)
    result = execute(expansion, bundle, backend)
    assert result['status'] == 'preview_complete' and result['preflight_complete'] is True
    assert result['actions'] == [] and result['cases'][0]['action'] == 'new'
    assert all(method == 'GET' for method, _, _ in backend.calls)


def test_explicit_apply_records_attributed_review_then_rerun_is_idempotent(expansion, bundle):
    backend = Backend(bundle)
    result = execute(expansion, bundle, backend, **apply_options())
    assert result['status'] == 'applied'
    assert [action['action'] for action in result['actions']] == ['observation_stored', 'approved']
    review_request = next(payload for method, path, payload in backend.calls if path.endswith('/reviews'))
    assert review_request['reviewer_kind'] == 'agent' and review_request['expected_version'] == 0
    backend.calls.clear()
    again = execute(expansion, bundle, backend, **apply_options())
    assert again['cases'][0]['action'] == 'already_approved'
    assert again['actions'] == []
    assert all(method == 'GET' for method, _, _ in backend.calls)


@pytest.mark.parametrize('field,value', [('content_sha256', 'f' * 64), ('source_url', 'https://evil.com/replaced'), ('company_name', 'Wrong Issuer'), ('text_truncated', True)])
def test_source_substitution_fails_preflight_before_claims_or_reviews(expansion, bundle, field, value):
    backend = Backend(bundle)
    backend.source_override = {**bundle['filing'], field: value}
    with pytest.raises(expansion.ExpansionError) as error:
        execute(expansion, bundle, backend, **apply_options())
    assert error.value.report['preflight_complete'] is False
    assert not any(method == 'POST' for method, _, _ in backend.calls)


@pytest.mark.parametrize('field,value', [('text', 'Fabricated supplier statement'), ('start_char', 1), ('id', 'secpass_' + 'f' * 64)])
def test_passage_hash_offsets_and_identity_fail_closed(expansion, bundle, field, value):
    backend = Backend(bundle)
    backend.passage_override = {**bundle['passage'], field: value}
    with pytest.raises(expansion.ExpansionError):
        execute(expansion, bundle, backend, **apply_options())
    assert all(method == 'GET' for method, _, _ in backend.calls)


@pytest.mark.parametrize('state', ['revoked', 'rejected'])
def test_revoked_or_rejected_matching_relationship_is_never_reapproved(expansion, bundle, state):
    backend = Backend(bundle)
    backend.history = [{**bundle['expected'], 'review_status': state, 'version': 1, 'reviews': []}]
    with pytest.raises(expansion.ExpansionError, match='rejected or revoked'):
        execute(expansion, bundle, backend, **apply_options())
    assert all(method == 'GET' for method, _, _ in backend.calls)


def test_changed_scope_existing_same_source_fails_before_other_writes(expansion, bundle):
    backend = Backend(bundle)
    backend.history = [{**bundle['expected'], 'observation_id': 'secobs_' + '9' * 64, 'scope': 'Changed relationship interpretation', 'review_status': 'pending', 'version': 0, 'reviews': []}]
    with pytest.raises(expansion.ExpansionError, match='different scope or passage'):
        execute(expansion, bundle, backend, **apply_options())
    assert all(method == 'GET' for method, _, _ in backend.calls)


def test_missing_source_preview_never_imports(expansion, bundle):
    backend = Backend(bundle)
    backend.missing_source = True
    with pytest.raises(expansion.ExpansionError, match='preview does not import'):
        execute(expansion, bundle, backend)
    assert all(method == 'GET' for method, _, _ in backend.calls)


def test_explicit_source_import_can_precede_claim_preflight_but_failure_reports_partial_writes(expansion, bundle):
    backend = Backend(bundle)
    backend.missing_source = True
    backend.passage_override = {**bundle['passage'], 'text': 'Incorrect pinned passage'}
    with pytest.raises(expansion.ExpansionError) as error:
        execute(expansion, bundle, backend, **apply_options())
    assert error.value.report['partial_writes'] is True
    assert [item['action'] for item in error.value.report['actions']] == ['source_imported']
    assert not any(path.endswith('/reviews') or path.endswith('/observations') and method == 'POST' for method, path, _ in backend.calls)


def test_concurrent_review_failure_reports_created_claim_without_retrying_approval(expansion, bundle):
    backend = Backend(bundle)
    backend.fail_review = True
    with pytest.raises(expansion.ExpansionError) as error:
        execute(expansion, bundle, backend, **apply_options())
    assert error.value.report['partial_writes'] is True
    assert [item['action'] for item in error.value.report['actions']] == ['observation_stored']
    assert len([path for method, path, _ in backend.calls if path.endswith('/reviews')]) == 1


@pytest.mark.parametrize('change', [
    {'schema_version': True}, {'unexpected': 'unknown'}, {'prepared_at': '2026-12-09T00:00:00'},
    {'review_basis': 'short'},
])
def test_strict_manifest_root_rejects_unreviewed_or_malformed_inputs(expansion, bundle, change):
    with pytest.raises(expansion.ExpansionError):
        expansion.validate_manifest({**bundle['manifest'], **change})


@pytest.mark.parametrize('field,value', [('end_char', 1600), ('start_char', True), ('supplier_entity_id', 'sampoq:unknown'), ('relationship_status', 'verified_current'), ('anchors', [' '.join(['word'] * 13)]), ('valid_to', '2026-02-30')])
def test_case_bounds_and_reference_validation(expansion, bundle, field, value):
    bundle['manifest']['cases'][0][field] = value
    with pytest.raises(expansion.ExpansionError):
        expansion.validate_manifest(bundle['manifest'])


@pytest.mark.parametrize('base', ['https://127.0.0.1:8010', 'http://evil.com:8010', 'http://127.0.0.1:8010/evil', 'http://user:pass@127.0.0.1:8010', 'http://127.0.0.1:8000'])
def test_client_destination_is_fixed_local_backend_before_any_http(expansion, bundle, base):
    def forbidden(request):
        pytest.fail('Invalid local backend destination must fail before HTTP')
    with httpx.Client(base_url=base, transport=httpx.MockTransport(forbidden)) as client:
        with pytest.raises(expansion.ExpansionError):
            expansion.run_expansion(bundle['manifest'], client, nodes_path=bundle['nodes'], mapping_path=bundle['mapping'])


@pytest.mark.parametrize('content', [b'{broken', b'{"schema_version":1,"schema_version":1}', b'{"schema_version":NaN}', b' ' * (128 * 1024 + 1)])
def test_manifest_json_duplicate_nonfinite_and_size_errors_are_rejected(expansion, tmp_path, content):
    path = tmp_path / 'invalid.json'
    path.write_bytes(content)
    with pytest.raises(expansion.ExpansionError):
        expansion.load_manifest(path)


def test_cli_malformed_manifest_exits_two_with_structured_failure_no_traceback(tmp_path):
    path = tmp_path / 'invalid.json'
    path.write_text('{broken')
    result = subprocess.run([sys.executable, str(SCRIPT), '--manifest', str(path)], text=True, capture_output=True)
    assert result.returncode == 2
    report = json.loads(result.stdout)
    assert report['status'] == 'failed' and report['partial_writes'] is False
    assert report['actions'] == [] and 'Traceback' not in result.stderr


def test_all_cases_preflight_before_first_claim_is_created(expansion, bundle):
    second = deepcopy(bundle['manifest']['cases'][0])
    second.update(case_id='second_pinned_case', supplier_entity_id='sampoq:ticker:BETA', customer_entity_id='sampoq:ticker:ALPHA',
                  supplier_name='Beta Devices', customer_name='Alpha Components', passage_id='secpass_' + '0' * 64)
    bundle['manifest']['cases'].append(second)
    backend = Backend(bundle)
    with pytest.raises(expansion.ExpansionError) as error:
        execute(expansion, bundle, backend, **apply_options())
    assert len(error.value.report['cases']) == 1
    assert error.value.report['preflight_complete'] is False
    assert all(method == 'GET' for method, _, _ in backend.calls)


def test_existing_approval_with_changed_entity_mapping_is_not_silently_overwritten(expansion, bundle):
    backend = Backend(bundle)
    backend.history = [{**bundle['expected'], 'review_status': 'approved', 'version': 1,
                        'reviews': [{'version': 1, 'decision': 'approved', 'supplier_entity_id': 'sampoq:WRONG', 'customer_entity_id': 'sampoq:ticker:BETA'}]}]
    with pytest.raises(expansion.ExpansionError, match='different canonical entities'):
        execute(expansion, bundle, backend, **apply_options())
    assert all(method == 'GET' for method, _, _ in backend.calls)


def test_historical_revocation_mapping_blocks_new_name_alias_interpretation(expansion, bundle):
    backend = Backend(bundle)
    backend.history = [{'observation_id': 'old-assertion', 'supplier_name': 'Old abbreviated supplier name', 'customer_name': 'Old abbreviated customer name',
                        'review_status': 'revoked', 'version': 2, 'reviews': [
                            {'version': 1, 'decision': 'approved', 'supplier_entity_id': 'sampoq:ticker:ALPHA', 'customer_entity_id': 'sampoq:ticker:BETA'},
                            {'version': 2, 'decision': 'revoked', 'supplier_entity_id': None, 'customer_entity_id': None}]}]
    with pytest.raises(expansion.ExpansionError, match='rejected or revoked'):
        execute(expansion, bundle, backend, **apply_options())
    assert all(method == 'GET' for method, _, _ in backend.calls)


def test_explicit_apply_requires_attributed_reviewer_before_any_http(expansion, bundle):
    backend = Backend(bundle)
    with pytest.raises(expansion.ExpansionError):
        execute(expansion, bundle, backend, apply_reviewed=True)
    assert backend.calls == []


def test_actual_pinned_manifest_is_strict_and_contains_no_full_passage_copies(expansion):
    manifest = expansion.load_manifest(ROOT / 'backend/data/sec_relationship_expansion.json')
    assert len(manifest['cases']) == 6
    assert len(manifest['entities']) == 7
    assert {case['relationship_status'] for case in manifest['cases']} <= {'reported_ongoing', 'announced_planned'}
    assert all('evidence' not in case and 'text' not in case for case in manifest['cases'])
    assert all(len(anchor.split()) <= 12 for case in manifest['cases'] for anchor in case['anchors'])


@pytest.mark.parametrize('stage', ['source', 'passage', 'entity', 'claim', 'review'])
def test_committed_post_followed_by_transport_timeout_reports_unknown_persistence_without_retry(expansion, bundle, stage):
    backend = Backend(bundle)
    backend.missing_source = stage == 'source'
    backend.missing_entities = stage == 'entity'
    backend.missing_passage = stage == 'passage'
    committed = []
    def matches(path):
        return {'source': path.endswith('/sec/filings/import'), 'passage': path.endswith('/passages/search'), 'entity': path.endswith('/entities/import'),
                'claim': path == '/api/v1/supplier-evidence/observations', 'review': path.endswith('/reviews')}[stage]
    def server(request):
        response = backend(request)
        if request.method == 'POST' and matches(request.url.path):
            # Simulate server commit before the client receives its response.
            # This must remain an unknown outcome from the CLI's perspective.
            committed.append((stage, request.url.path))
            raise httpx.ReadTimeout('Synthetic response lost after server committed', request=request)
        return response
    with httpx.Client(base_url='http://127.0.0.1:8010', transport=httpx.MockTransport(server)) as client:
        with pytest.raises(expansion.ExpansionError) as error:
            expansion.run_expansion(bundle['manifest'], client, nodes_path=bundle['nodes'], mapping_path=bundle['mapping'], **apply_options())
    report = error.value.report
    assert len(committed) == 1
    assert report['status'] == 'failed'
    assert report['partial_writes'] is True and report['possible_partial_writes'] is True
    assert report['persistence_unknown'] is True
    assert report['write_attempts'][-1]['outcome'] == 'unknown'
    assert len([path for method, path, _ in backend.calls if method == 'POST' and matches(path)]) == 1
    if stage == 'review':
        assert report['confirmed_partial_writes'] is True
        assert [item['action'] for item in report['actions']] == ['observation_stored']
        assert report['write_attempts'][0]['outcome'] == 'confirmed'
        assert backend.observation['review_status'] == 'approved'
    else:
        assert report['confirmed_partial_writes'] is False and report['actions'] == []
    if stage == 'claim':
        assert backend.observation['review_status'] == 'pending'
    if stage == 'source':
        assert backend.missing_source is False
    if stage == 'passage':
        assert backend.missing_passage is False


def test_missing_pinned_passage_preview_stays_get_only_and_never_searches(expansion, bundle):
    backend = Backend(bundle)
    backend.missing_passage = True
    with pytest.raises(expansion.ExpansionError) as error:
        execute(expansion, bundle, backend)
    assert error.value.report['preflight_complete'] is False
    assert all(method == 'GET' for method, _, _ in backend.calls)


def test_fresh_source_and_missing_late_passage_apply_replays_source_preparation_then_idempotent_review(expansion, bundle):
    backend = Backend(bundle)
    backend.missing_source = True
    backend.missing_passage = True
    result = execute(expansion, bundle, backend, **apply_options())
    assert result['status'] == 'applied'
    assert [item['action'] for item in result['actions']] == ['source_imported', 'passages_stored', 'observation_stored', 'approved']
    paths = [path for method, path, _ in backend.calls if method == 'POST']
    assert paths[0].endswith('/sec/filings/import') and paths[1].endswith('/passages/search')
    assert paths[2] == '/api/v1/supplier-evidence/observations' and paths[3].endswith('/reviews')
    search = next(payload for method, path, payload in backend.calls if path.endswith('/passages/search'))
    assert search == {'term': 'Alpha Components', 'limit': 20}
    assert all(attempt['outcome'] == 'confirmed' for attempt in result['write_attempts'])
    backend.calls.clear()
    rerun = execute(expansion, bundle, backend, **apply_options())
    assert rerun['cases'][0]['action'] == 'already_approved'
    assert rerun['actions'] == []
    assert all(method == 'GET' for method, _, _ in backend.calls)


@pytest.mark.parametrize('failure', ['absent', 'wrong_id', 'wrong_text', 'wrong_start'])
def test_search_results_must_match_exact_pinned_window_before_any_claim_or_entity_write(expansion, bundle, failure):
    backend = Backend(bundle)
    backend.missing_passage = True
    backend.missing_entities = True
    wrong = deepcopy(bundle['passage'])
    if failure == 'absent':
        backend.search_items_override = []
    else:
        key, value = {'wrong_id': ('id', 'secpass_' + '0' * 64), 'wrong_text': ('text', 'Different canonical window'), 'wrong_start': ('start_char', 1)}[failure]
        wrong[key] = value
        backend.search_items_override = [wrong]
    with pytest.raises(expansion.ExpansionError) as error:
        execute(expansion, bundle, backend, **apply_options())
    report = error.value.report
    assert report['preflight_complete'] is False
    assert report['possible_partial_writes'] is True
    posts = [path for method, path, _ in backend.calls if method == 'POST']
    assert len(posts) == 1 and posts[0].endswith('/passages/search')
    assert backend.observation is None
