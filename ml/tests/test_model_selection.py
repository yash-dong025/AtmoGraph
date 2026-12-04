"""Independent model-comparison regression checks, entirely synthetic evidence."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from ml.reports import model_selection as selection


def predictions(prefix="val", *, score=None, source="sampoq"):
    return pd.DataFrame({
        "source_company_id": [f"{source}:{prefix}:a{i}" for i in range(4)],
        "target_company_id": [f"{source}:{prefix}:b{i}" for i in range(4)],
        "source": [source] * 4,
        "label": [1, 0, 1, 0],
        "score": score if score is not None else [0.9, 0.8, 0.7, 0.1],
    })


def record(name="c1_current_136", *, protocol="B", source="sampoq", val_score=None, test_score=None):
    return selection.make_record(
        family="synthetic", protocol=protocol, name=name, source=source,
        validation=selection.validate_predictions(predictions(score=val_score, source=source)),
        test=selection.validate_predictions(predictions("test", score=test_score, source=source)),
        validation_path="fixture_val.csv", test_path="fixture_test.csv",
    )


def test_only_validation_ranking_selects_winner():
    good_validation = record("c1_current_136", val_score=[0.9, 0.2, 0.8, 0.1], test_score=[0.1, 0.9, 0.2, 0.8])
    good_test = record("c2_flags8", val_score=[0.1, 0.9, 0.2, 0.8], test_score=[0.9, 0.2, 0.8, 0.1])
    candidates = [good_test, good_validation]
    before = deepcopy(candidates)
    result = selection.select_winners(candidates)
    assert result[0]["winners"]["gnn"]["candidate_id"] == good_validation["candidate_id"]
    # Changing every held-out score cannot affect the model-selection decision.
    candidates[0]["test"]["average_precision"] = 1.0
    candidates[1]["test"]["average_precision"] = 0.0
    after = selection.select_winners(candidates)
    assert after[0]["winners"]["gnn"]["candidate_id"] == result[0]["winners"]["gnn"]["candidate_id"]
    assert before[1]["test"] != candidates[1]["test"]


def test_exact_validation_tie_is_deterministic_without_test_tiebreak():
    first, second = record("c1_current_136"), record("c2_flags8")
    first["test"]["average_precision"] = 0.0
    second["test"]["average_precision"] = 1.0
    for candidates in ([first, second], [second, first]):
        result = selection.select_winners(candidates)
        assert result[0]["winners"]["gnn"]["candidate_id"] == first["candidate_id"]


def test_pair_identity_ignores_row_order_and_scores_but_not_labels():
    original = selection.validate_predictions(predictions())
    reordered = original.iloc[::-1].copy()
    reordered["score"] = [0.02, 0.03, 0.04, 0.05]
    assert selection.canonical_pair_hash(original) == selection.canonical_pair_hash(reordered)
    assert selection.canonical_pair_hash(original, include_labels=True) == selection.canonical_pair_hash(reordered, include_labels=True)
    reordered["label"] = 1 - reordered["label"]
    assert selection.canonical_pair_hash(original) == selection.canonical_pair_hash(reordered)
    assert selection.canonical_pair_hash(original, include_labels=True) != selection.canonical_pair_hash(reordered, include_labels=True)


@pytest.mark.parametrize("difference", ["protocol", "source", "validation_pairs", "test_pairs"])
def test_incompatible_populations_never_share_selection_cohort(difference):
    first, second = record("c1_current_136"), record("c2_flags8")
    if difference in {"protocol", "source"}:
        second[difference] = "different-scope"
    elif difference == "validation_pairs":
        second["validation_pair_hash"] = "different-validation-pairs"
    else:
        second["test_pair_hash"] = "different-test-pairs"
    cohorts = selection.select_winners([first, second])
    assert len(cohorts) == 2
    assert all(cohort["candidate_count"] == 1 for cohort in cohorts)


def test_same_pair_populations_cannot_have_conflicting_labels():
    first, second = record("c1_current_136"), record("c2_flags8")
    second["validation_label_hash"] = "different-labels-for-same-pairs"
    with pytest.raises(selection.EvidenceError, match="inconsistent labels"):
        selection.select_winners([first, second])


def test_candidates_without_validation_pairs_cannot_win():
    candidate = record()
    candidate.update(selection_eligible=False, validation_pair_hash=None, validation_label_hash=None)
    candidate["validation"]["average_precision"] = 1.0
    assert selection.select_winners([candidate]) == []


@pytest.mark.parametrize("score", [np.nan, np.inf, -np.inf])
def test_nonfinite_validation_metric_cannot_choose_winner(score):
    candidate = record()
    candidate["validation"]["average_precision"] = score
    with pytest.raises(selection.EvidenceError, match="finite"):
        selection.select_winners([candidate])


def test_baseline_and_gnn_remain_explicitly_separate():
    baseline = record("directed_preferential_attachment")
    gnn = record("c1_current_136")
    winners = selection.select_winners([baseline, gnn])[0]["winners"]
    assert set(winners) == {"baseline", "gnn"}
    assert winners["baseline"]["candidate_id"] == baseline["candidate_id"]
    assert winners["gnn"]["candidate_id"] == gnn["candidate_id"]


@pytest.mark.parametrize("column,value", [
    ("score", np.nan), ("score", np.inf), ("score", -np.inf),
    ("score", "not-a-number"), ("score", True),
    ("label", 2), ("label", np.nan), ("label", True),
    ("source_company_id", None), ("target_company_id", "  "), ("source", ""),
])
def test_invalid_prediction_rows_fail_instead_of_disappearing(column, value):
    frame = predictions()
    frame[column] = frame[column].astype(object)
    frame.loc[0, column] = value
    with pytest.raises(selection.EvidenceError):
        selection.validate_predictions(frame)


def test_duplicate_or_self_pairs_and_missing_classes_rejected():
    original = predictions()
    duplicate = pd.concat([original, original.iloc[[0]]], ignore_index=True)
    self_pair = original.copy()
    self_pair.loc[0, "target_company_id"] = self_pair.loc[0, "source_company_id"]
    one_class = original.copy()
    one_class["label"] = 1
    for invalid in (duplicate, self_pair, one_class, original.iloc[:0], original.drop(columns="source")):
        with pytest.raises(selection.EvidenceError):
            selection.validate_predictions(invalid)


def test_baseline_raw_scores_allowed_but_sigmoid_scores_bounded():
    frame = predictions(score=[20.0, 5.0, 10.0, 0.0])
    assert selection.validate_predictions(frame)["score"].max() == 20.0
    with pytest.raises(selection.EvidenceError, match="within"):
        selection.validate_predictions(frame, probability_score=True)


@pytest.mark.parametrize("text", ["unexpected,column\na,b\n", 'source_company_id,target_company_id,source,label,score\na,b,sampoq,1,"unterminated'])
def test_corrupted_csv_is_an_explicit_evidence_failure(tmp_path, text):
    path = tmp_path / "corrupt.csv"
    path.write_text(text)
    with pytest.raises(selection.EvidenceError):
        selection.read_predictions(path, probability_score=True)


@pytest.fixture
def prediction_tree(tmp_path):
    for family in selection.FAMILIES:
        directory = tmp_path / "ml/experiments" / family / "predictions/B"
        directory.mkdir(parents=True)
        predictions().to_csv(directory / "c1_current_136_val.csv", index=False)
        predictions("test").to_csv(directory / "c1_current_136_test.csv", index=False)
    return tmp_path


def test_reordered_candidate_rows_remain_same_comparison_group(prediction_tree):
    directory = prediction_tree / "ml/experiments" / selection.FAMILIES[0] / "predictions/B"
    predictions().iloc[::-1].to_csv(directory / "c2_flags8_val.csv", index=False)
    predictions("test").iloc[::-1].to_csv(directory / "c2_flags8_test.csv", index=False)
    records, _ = selection.prediction_records(prediction_tree)
    cohorts = selection.select_winners(records)
    assert len(cohorts) == 2  # pooled and source-specific, never merged
    assert all(cohort["candidate_count"] == 4 for cohort in cohorts)


@pytest.mark.parametrize("split", ["val", "test"])
def test_missing_pair_file_is_not_silently_ignored(prediction_tree, split):
    path = prediction_tree / "ml/experiments" / selection.FAMILIES[0] / f"predictions/B/c1_current_136_{split}.csv"
    path.unlink()
    with pytest.raises(selection.EvidenceError, match="Unpaired"):
        selection.prediction_records(prediction_tree)


def test_empty_experiment_directory_is_not_reported_as_complete(prediction_tree):
    directory = prediction_tree / "ml/experiments" / selection.FAMILIES[0] / "predictions/B"
    for path in directory.iterdir():
        path.unlink()
    directory.rmdir()
    with pytest.raises(selection.EvidenceError):
        selection.prediction_records(prediction_tree)


def test_positive_validation_test_overlap_is_rejected(prediction_tree):
    directory = prediction_tree / "ml/experiments" / selection.FAMILIES[0] / "predictions/B"
    validation = predictions()
    test = predictions("test")
    test.loc[0, ["source_company_id", "target_company_id"]] = validation.loc[0, ["source_company_id", "target_company_id"]]
    test.to_csv(directory / "c1_current_136_test.csv", index=False)
    with pytest.raises(selection.EvidenceError):
        selection.prediction_records(prediction_tree)


def test_same_pair_cannot_switch_label_across_validation_and_test(prediction_tree):
    directory = prediction_tree / "ml/experiments" / selection.FAMILIES[0] / "predictions/B"
    validation = predictions()
    test = predictions("test")
    # A validation negative cannot become a test positive without corrupt evidence.
    test.loc[0, ["source_company_id", "target_company_id"]] = validation.loc[1, ["source_company_id", "target_company_id"]]
    test.to_csv(directory / "c1_current_136_test.csv", index=False)
    with pytest.raises(selection.EvidenceError):
        selection.prediction_records(prediction_tree)


def test_shared_sampled_negatives_are_explicit_caveat_not_hidden_leakage():
    validation = selection.validate_predictions(predictions())
    test = selection.validate_predictions(predictions("test"))
    test.loc[1, ["source_company_id", "target_company_id"]] = validation.loc[1, ["source_company_id", "target_company_id"]]
    result = selection.validate_split_pair(validation, test)
    assert result["shared_negative_pairs"] == 1
    assert result["shared_positive_pairs"] == 0
