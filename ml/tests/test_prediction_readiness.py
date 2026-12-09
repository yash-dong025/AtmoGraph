"""Independent read-only evidence audit tests; no estimator is deserialized."""
from __future__ import annotations

import builtins
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'ml/reports/prediction_readiness.py'


@pytest.fixture
def readiness():
    spec = importlib.util.spec_from_file_location('qa_prediction_readiness', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def evidence_root(tmp_path):
    training = tmp_path / 'datasets/training'
    artifacts = tmp_path / 'ml/artifacts'
    training.mkdir(parents=True)
    artifacts.mkdir(parents=True)
    (training / 'risk_labels.csv').write_text('node_id,risk_label,label_status,label_source\ncompany:1,,not_available,none\n')
    (training / 'delay_labels.csv').write_text('shipment_id,target_name,target_value,target_type,is_synthetic,label_semantics,source_dataset\nship:1,delay_class,2,classification,1,unverified_integer_class_0_1_2,syndelay\nship:2,logistics_delay,1,classification,,binary_Logistics_Delay_0_1,smart_logistics\n')
    (artifacts / 'inference_manifest.json').write_text(json.dumps({'task': 'link_prediction', 'serving_role': 'experimental'}))
    return tmp_path


def snapshot(root):
    return {str(path.relative_to(root)): path.read_bytes() for path in root.rglob('*') if path.is_file()}


def test_audit_keeps_missing_risk_blocked_and_unknown_synthetic_flag_unknown(readiness, evidence_root):
    before = snapshot(evidence_root)
    report = readiness.audit(evidence_root)
    assert report['company_risk']['status'] == 'blocked'
    assert report['company_risk']['populated_labels'] == 0
    assert report['shipment_delay_days']['status'] == 'blocked'
    assert report['shipment_delay_days']['synthetic_status_counts'] == {'synthetic': 1, 'unknown': 1}
    assert report['shipment_delay_days']['verified_delay_day_outcomes_established'] is False
    assert report['existing_inference']['task'] == 'link_prediction'
    assert report['training_performed'] is False and report['training_recommended_now'] is False
    assert snapshot(evidence_root) == before
    assert all(len(value) == 64 for value in report['source_fingerprints'].values())


def test_populated_labels_require_review_and_never_automatically_establish_readiness(readiness, evidence_root):
    path = evidence_root / 'datasets/training/risk_labels.csv'
    path.write_text('node_id,risk_label,label_status,label_source\ncompany:1,1,unverified,unknown_news\n')
    report = readiness.audit(evidence_root)
    assert report['company_risk']['status'] == 'needs_review'
    assert report['company_risk']['populated_labels'] == 1
    assert report['training_recommended_now'] is False
    assert report['company_risk']['required_evidence']


def test_estimator_filename_presence_is_not_model_validation_or_permission_to_load(readiness, evidence_root, monkeypatch):
    estimator = evidence_root / 'ml/artifacts/risk_model.joblib'
    estimator.write_bytes(b'UNTRUSTED_PICKLE_MUST_NOT_BE_LOADED')
    original_open = Path.open
    def bounded_open(path, *args, **kwargs):
        if path.suffix in {'.joblib', '.pkl', '.pickle'}:
            pytest.fail('Readiness audit must not deserialize or inspect estimator payloads')
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', bounded_open)
    report = readiness.audit(evidence_root)
    assert report['company_risk']['status'] == 'blocked'
    assert report['existing_inference']['risk_or_delay_estimator_files_in_artifact_directory'] == ['risk_model.joblib']


def test_audit_does_not_import_training_or_inference_frameworks(readiness, evidence_root, monkeypatch):
    original_import = builtins.__import__
    def restricted(name, *args, **kwargs):
        assert name.split('.')[0] not in {'torch', 'sklearn', 'joblib', 'pandas', 'numpy'}
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', restricted)
    assert readiness.audit(evidence_root)['audit_status'] == 'complete'


@pytest.mark.parametrize('flag', ['NaN', 'Infinity', '-Infinity', 'real', 'yes'])
def test_invalid_or_nonfinite_synthetic_flags_rejected(readiness, evidence_root, flag):
    path = evidence_root / 'datasets/training/delay_labels.csv'
    path.write_text('shipment_id,target_name,target_value,target_type,is_synthetic,label_semantics,source_dataset\nship:1,delay_class,2,classification,' + flag + ',unverified,unknown\n')
    with pytest.raises(readiness.ReadinessError):
        readiness.audit(evidence_root)


@pytest.mark.parametrize('content', [
    'node_id,risk_label\ncompany:1,1\n',
    'node_id,risk_label,label_status,label_status,label_source\ncompany:1,,not_available,not_available,none\n',
    'node_id,risk_label,label_status,label_source\ncompany:1,,not_available\n',
    'node_id,risk_label,label_status,label_source\ncompany:1,,not_available,none,extra\n',
])
def test_corrupt_risk_csv_schema_fails_closed(readiness, evidence_root, content):
    (evidence_root / 'datasets/training/risk_labels.csv').write_text(content)
    with pytest.raises(readiness.ReadinessError):
        readiness.audit(evidence_root)


def test_missing_evidence_cli_exits_two_without_partial_json_or_traceback(evidence_root):
    (evidence_root / 'datasets/training/risk_labels.csv').unlink()
    result = subprocess.run([sys.executable, str(SCRIPT), '--root', str(evidence_root)], capture_output=True, text=True)
    assert result.returncode == 2 and result.stdout == ''
    assert 'Prediction readiness audit failed' in result.stderr
    assert 'Traceback' not in result.stderr


@pytest.mark.parametrize('manifest', [{'task': 'risk_prediction'}, [], {'task': 'link_prediction_bad'}])
def test_wrong_inference_manifest_task_cannot_certify_risk(readiness, evidence_root, manifest):
    (evidence_root / 'ml/artifacts/inference_manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(readiness.ReadinessError):
        readiness.audit(evidence_root)


def test_actual_repository_counts_match_missing_company_outcomes(readiness):
    result = readiness.audit(ROOT)
    assert result['company_risk']['rows'] == 130020
    assert result['company_risk']['populated_labels'] == 0
    assert result['shipment_delay_days']['classification_rows'] == 156488
    assert result['shipment_delay_days']['synthetic_status_counts'] == {'synthetic': 155488, 'unknown': 1000}
    assert result['company_risk']['status'] == result['shipment_delay_days']['status'] == 'blocked'
