"""
Integration tests against the trained model artifacts.

These require `python -m nids.train` (or `--full`) to have been run at
least once so that models/ is populated — they're skipped automatically
otherwise, so `pytest` still passes cleanly on a fresh checkout before
training.
"""

import pytest

from nids.config import MODEL_ARTIFACT_PATHS

pytestmark = pytest.mark.skipif(
    not MODEL_ARTIFACT_PATHS["binary_model"].exists(),
    reason="No trained model artifacts found — run `python -m nids.train` first.",
)


@pytest.fixture(scope="module")
def predictor():
    from nids.predict import get_predictor
    return get_predictor()


def test_predictor_loads(predictor):
    assert predictor.registry["champion_binary_model"]
    assert len(predictor.feature_names) > 0


def test_predict_one_returns_expected_keys(predictor, sample_normal_record):
    result = predictor.predict_one(sample_normal_record)
    for key in ("prediction", "is_attack", "confidence", "attack_probability",
                "attack_family", "unsupervised_outlier"):
        assert key in result


def test_predict_one_normal_traffic(predictor, sample_normal_record):
    result = predictor.predict_one(sample_normal_record)
    assert result["prediction"] in ("normal", "anomaly")
    assert 0.0 <= result["attack_probability"] <= 1.0


def test_predict_one_flags_obvious_dos(predictor, sample_dos_record):
    result = predictor.predict_one(sample_dos_record)
    assert result["is_attack"] is True
    assert result["attack_probability"] > 0.5


def test_predict_batch_matches_predict_one(predictor, sample_normal_record, sample_dos_record):
    batch = predictor.predict_batch([sample_normal_record, sample_dos_record])
    assert len(batch) == 2
    single_dos = predictor.predict_one(sample_dos_record)
    assert batch[1]["prediction"] == single_dos["prediction"]


def test_predict_batch_missing_columns_default_gracefully(predictor):
    # A record with almost nothing set should not raise — missing NSL-KDD
    # columns must default to 0 rather than crash the pipeline.
    result = predictor.predict_one({"protocol_type": "tcp"})
    assert result["prediction"] in ("normal", "anomaly")


def test_explain_one_returns_contributions(predictor, sample_dos_record):
    explanation = predictor.explain_one(sample_dos_record)
    assert explanation["supported"] is True
    assert len(explanation["top_features"]) > 0
    for item in explanation["top_features"]:
        assert "feature" in item and "shap_value" in item
