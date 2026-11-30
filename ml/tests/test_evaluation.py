import numpy as np
import pytest

from ml.training.evaluate_link_prediction_baseline import sample_negative_pairs
from ml.training.phase2_utils import evaluate_predictions


def test_evaluation_selects_threshold_on_validation_and_scores_test_once():
    validation_labels = np.array([1, 0, 1, 0])
    validation_scores = np.array([0.9, 0.1, 0.8, 0.2])
    validation_sources = np.array(["sampoq", "sampoq", "ic_splc", "ic_splc"])
    test_labels = np.array([1, 0, 1, 0])
    test_scores = np.array([0.95, 0.05, 0.75, 0.25])
    test_sources = np.array(["sampoq", "sampoq", "ic_splc", "ic_splc"])

    result = evaluate_predictions(
        validation_labels,
        validation_scores,
        validation_sources,
        None,
        test_labels,
        test_scores,
        test_sources,
        None,
        include_curves=False,
    )

    assert result["threshold_selection"]["source"] == "validation"
    assert result["validation"]["roc_auc"] == pytest.approx(1.0)
    assert result["test"]["roc_auc"] == pytest.approx(1.0)
    assert result["test"]["average_precision"] == pytest.approx(1.0)
    assert result["test"]["counts"]["positive"] == 2
    assert result["test"]["counts"]["negative"] == 2
    assert result["test"]["per_source"]["sampoq"]["roc_auc"] == pytest.approx(1.0)
    assert result["test"]["per_source"]["ic_splc"]["roc_auc"] == pytest.approx(1.0)
    assert result["calibration"]["score_type"] == "score_platt_scaling"
    assert result["calibration"]["test"]["positive_count"] == 2
    assert result["calibration"]["test"]["negative_count"] == 2


def test_evaluation_handles_single_class_source_without_fabricating_auc():
    validation_labels = np.array([1, 0, 1, 0])
    validation_scores = np.array([0.9, 0.1, 0.8, 0.2])
    validation_sources = np.array(["a", "a", "b", "b"])
    test_labels = np.array([1, 0, 1, 1])
    test_scores = np.array([0.9, 0.1, 0.8, 0.7])
    test_sources = np.array(["a", "a", "b", "b"])

    result = evaluate_predictions(
        validation_labels,
        validation_scores,
        validation_sources,
        None,
        test_labels,
        test_scores,
        test_sources,
        None,
        include_curves=False,
    )

    assert result["test"]["per_source"]["b"]["roc_auc"] is None
    assert result["test"]["per_source"]["b"]["average_precision"] is None


def test_negative_sampling_excludes_observed_edges_self_loops_and_duplicates():
    num_nodes = 9
    node_sources = np.array(["a"] * 3 + ["b"] * 3 + ["c"] * 3)
    positive_sources = np.array([0, 1, 3, 4, 6, 7], dtype=np.int64)
    positive_targets = np.array([1, 2, 4, 5, 7, 8], dtype=np.int64)
    observed_keys = {
        int(source) * num_nodes + int(target)
        for source, target in zip(positive_sources, positive_targets)
    }
    positive_groups = {
        (str(node_sources[int(source)]), str(node_sources[int(target)]))
        for source, target in zip(positive_sources, positive_targets)
    }

    negative_sources, negative_targets = sample_negative_pairs(
        np.random.default_rng(42),
        count=6,
        num_nodes=num_nodes,
        observed_keys=observed_keys,
        positive_sources=positive_sources,
        positive_targets=positive_targets,
        node_sources=node_sources,
    )

    assert len(negative_sources) == len(negative_targets) == 6
    assert (negative_sources != negative_targets).all()
    negative_keys = {
        int(source) * num_nodes + int(target)
        for source, target in zip(negative_sources, negative_targets)
    }
    assert len(negative_keys) == 6
    assert not negative_keys & observed_keys
    assert {
        (str(node_sources[int(source)]), str(node_sources[int(target)]))
        for source, target in zip(negative_sources, negative_targets)
    } <= positive_groups
