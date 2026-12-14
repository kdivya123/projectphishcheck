"""Scikit-learn Random Forest model training, persistence, and plain-language scoring."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from config import METRICS_PATH, MODEL_PATH, SAMPLE_DATASET_PATH
from phishcheck.dataset_loader import ensure_sample_uci_dataset, load_uci_url_dataset
from phishcheck.inspector import FEATURE_COLUMNS, FEATURE_HUMAN_NAMES, inspect_url_details

_MODEL_CACHE: dict[str, Any] = {}


def train_random_forest(
    csv_path: Path | str | None = None,
    dataset_name: str = "UCI Phishing URL Dataset (Sample)",
    model_path: Path | str | None = None,
    metrics_path: Path | str | None = None,
    n_estimators: int = 150,
) -> dict[str, Any]:
    """Train a RandomForestClassifier on URL features extracted from a UCI-format CSV."""
    resolved_csv = Path(csv_path) if csv_path else ensure_sample_uci_dataset(SAMPLE_DATASET_PATH)
    resolved_model = Path(model_path) if model_path else MODEL_PATH
    resolved_metrics = Path(metrics_path) if metrics_path else METRICS_PATH

    x_df, y_series, _ = load_uci_url_dataset(resolved_csv)

    x_train, x_test, y_train, y_test = train_test_split(
        x_df,
        y_series,
        test_size=0.2,
        stratify=y_series if y_series.nunique() > 1 else None,
        random_state=42,
    )

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
    )
    clf.fit(x_train, y_train)

    train_preds = clf.predict(x_train)
    test_preds = clf.predict(x_test)

    importances = sorted(
        [
            {
                "feature": col,
                "label": FEATURE_HUMAN_NAMES.get(col, col),
                "importance": round(float(imp) * 100.0, 2),
            }
            for col, imp in zip(FEATURE_COLUMNS, clf.feature_importances_)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )

    metrics = {
        "dataset_name": dataset_name,
        "dataset_file": resolved_csv.name,
        "total_samples": int(len(x_df)),
        "phishing_samples": int((y_series == 1).sum()),
        "legitimate_samples": int((y_series == 0).sum()),
        "n_estimators": n_estimators,
        "train_accuracy": round(float(accuracy_score(y_train, train_preds)) * 100.0, 2),
        "test_accuracy": round(float(accuracy_score(y_test, test_preds)) * 100.0, 2),
        "precision": round(float(precision_score(y_test, test_preds, zero_division=0)) * 100.0, 2),
        "recall": round(float(recall_score(y_test, test_preds, zero_division=0)) * 100.0, 2),
        "f1": round(float(f1_score(y_test, test_preds, zero_division=0)) * 100.0, 2),
        "feature_importances": importances,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
    }

    resolved_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, resolved_model)
    resolved_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    _MODEL_CACHE["clf"] = clf
    _MODEL_CACHE["metrics"] = metrics
    _MODEL_CACHE["model_path"] = str(resolved_model)
    return metrics


def get_model_and_metrics(
    model_path: Path | str | None = None,
    metrics_path: Path | str | None = None,
) -> tuple[RandomForestClassifier, dict[str, Any]]:
    """Return the loaded Random Forest classifier and its training metrics, training if needed."""
    resolved_model = Path(model_path) if model_path else MODEL_PATH
    resolved_metrics = Path(metrics_path) if metrics_path else METRICS_PATH

    if (
        _MODEL_CACHE.get("clf") is not None
        and _MODEL_CACHE.get("model_path") == str(resolved_model)
        and resolved_model.exists()
    ):
        return _MODEL_CACHE["clf"], _MODEL_CACHE["metrics"]

    if resolved_model.exists() and resolved_metrics.exists():
        clf = joblib.load(resolved_model)
        metrics = json.loads(resolved_metrics.read_text(encoding="utf-8"))
        _MODEL_CACHE["clf"] = clf
        _MODEL_CACHE["metrics"] = metrics
        _MODEL_CACHE["model_path"] = str(resolved_model)
        return clf, metrics

    metrics = train_random_forest(model_path=resolved_model, metrics_path=resolved_metrics)
    return _MODEL_CACHE["clf"], metrics


def _build_plain_summary(
    rating: str,
    inspection: dict[str, Any],
    ml_prob: float,
) -> tuple[str, list[str]]:
    """Produce a human-friendly headline and top bullet reasons explaining the verdict."""
    anatomy = inspection["anatomy"]
    reg_domain = anatomy["registered_domain"]
    marks = inspection["marks"]

    fail_marks = [m for m in marks if m["status"] == "FAIL"]
    warn_marks = [m for m in marks if m["status"] == "WARN"]

    reasons: list[str] = []
    for mark in fail_marks + warn_marks:
        reasons.append(f"{mark['title']}: {mark['plain_explanation']}")

    if not reasons:
        reasons.append(
            f"All {inspection['pass_count']} security checks passed for '{reg_domain}', "
            f"and the Random Forest model gives it a {round((1 - ml_prob) * 100)}% safety score."
        )
    else:
        reasons.append(
            f"Random Forest pattern analysis estimates a {round(ml_prob * 100)}% similarity to known phishing links."
        )

    if rating == "DANGEROUS":
        headline = (
            f"Dangerous link — strong signs of phishing. Do not enter passwords or personal details on '{reg_domain}'."
        )
    elif rating == "SUSPICIOUS":
        headline = (
            f"Suspicious link — '{reg_domain}' shows {len(fail_marks) + len(warn_marks)} warning sign(s). "
            "Verify the sender independently before clicking or logging in."
        )
    else:
        headline = (
            f"Looks safe — '{reg_domain}' passed our security-mark checks with no major phishing indicators."
        )

    return headline, reasons[:5]


def analyze_url(
    raw_url: str,
    model_path: Path | str | None = None,
    metrics_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run currency-note security mark inspection + Random Forest prediction on a URL."""
    inspection = inspect_url_details(raw_url)
    clf, metrics = get_model_and_metrics(model_path=model_path, metrics_path=metrics_path)

    feature_df = pd.DataFrame([inspection["features"]])[FEATURE_COLUMNS]
    ml_prob = float(clf.predict_proba(feature_df)[0][1])

    fail_count = inspection["fail_count"]
    warn_count = inspection["warn_count"]
    feats = inspection["features"]

    # Combine ML probability with explicit critical security-mark safeguards
    risk_score = ml_prob * 100.0
    if feats["brand_spoof_flag"] == 1 or fail_count >= 2:
        risk_score = max(risk_score, 78.0)
    elif fail_count == 1:
        risk_score = max(risk_score, 48.0)
    elif warn_count >= 2:
        risk_score = max(risk_score, 36.0)

    # If all 8 marks passed cleanly and no brand/IP/redirect/shortener flags exist, cap noise
    if fail_count == 0 and warn_count == 0 and feats["is_shortener"] == 0:
        risk_score = min(risk_score, 26.0)

    risk_score = round(min(max(risk_score, 1.0), 99.0), 1)

    if risk_score >= 65.0:
        rating = "DANGEROUS"
    elif risk_score >= 30.0:
        rating = "SUSPICIOUS"
    else:
        rating = "SAFE"

    headline, top_reasons = _build_plain_summary(rating, inspection, ml_prob)

    # Identify top ML feature contributors relevant to this specific URL
    ml_signals = []
    for item in metrics.get("feature_importances", [])[:6]:
        col = item["feature"]
        val = inspection["features"][col]
        ml_signals.append(
            {
                "label": item["label"],
                "importance": item["importance"],
                "observed_value": val,
            }
        )

    return {
        **inspection,
        "rating": rating,
        "risk_score": risk_score,
        "ml_probability": round(ml_prob * 100.0, 1),
        "summary_headline": headline,
        "top_reasons": top_reasons,
        "ml_signals": ml_signals,
    }
