"""Tests for UCI dataset loading and Random Forest phishing classification."""

from __future__ import annotations

from phishcheck.dataset_loader import ensure_sample_uci_dataset, load_uci_url_dataset
from phishcheck.ml_model import analyze_url, train_random_forest


def test_load_sample_uci_dataset_and_train_random_forest(tmp_path):
    csv_path = ensure_sample_uci_dataset(tmp_path / "uci_sample.csv")
    x_df, y_series, _ = load_uci_url_dataset(csv_path)
    assert len(x_df) >= 500
    assert set(y_series.unique()) == {0, 1}

    metrics = train_random_forest(
        csv_path=csv_path,
        dataset_name="Test UCI Sample",
        model_path=tmp_path / "rf.joblib",
        metrics_path=tmp_path / "metrics.json",
    )
    assert metrics["test_accuracy"] >= 90.0
    assert len(metrics["feature_importances"]) == len(x_df.columns)


def test_analyze_url_rates_safe_suspicious_and_dangerous(tmp_path):
    model_path = tmp_path / "rf.joblib"
    metrics_path = tmp_path / "metrics.json"
    train_random_forest(model_path=model_path, metrics_path=metrics_path)

    safe = analyze_url(
        "https://www.wikipedia.org/wiki/Computer_security",
        model_path=model_path,
        metrics_path=metrics_path,
    )
    assert safe["rating"] == "SAFE"
    assert safe["risk_score"] < 30.0

    suspicious = analyze_url(
        "http://bit.ly/3x902VerifyAccount",
        model_path=model_path,
        metrics_path=metrics_path,
    )
    assert suspicious["rating"] in {"SUSPICIOUS", "DANGEROUS"}
    assert suspicious["risk_score"] >= 30.0

    dangerous = analyze_url(
        "http://paypal.com.verify-security-login.tk/signin?session=12345",
        model_path=model_path,
        metrics_path=metrics_path,
    )
    assert dangerous["rating"] == "DANGEROUS"
    assert dangerous["risk_score"] >= 65.0
    assert len(dangerous["top_reasons"]) >= 1
