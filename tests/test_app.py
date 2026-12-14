"""End-to-end integration tests for the PhishCheck Flask app and SQLite database."""

from __future__ import annotations

import io

import pytest

from app import create_app
from phishcheck import db


@pytest.fixture()
def client(tmp_path):
    db_file = tmp_path / "test_phishcheck.db"
    model_file = tmp_path / "rf.joblib"
    metrics_file = tmp_path / "metrics.json"
    flask_app = create_app(
        db_path=db_file,
        model_path=model_file,
        metrics_path=metrics_file,
    )
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as test_client:
        yield test_client, db_file


def test_single_url_check_feedback_and_history(client):
    test_client, db_file = client

    home = test_client.get("/")
    assert home.status_code == 200
    assert b"Check Any Link Like a Currency Note" in home.data

    # Inspect a dangerous lookalike link
    resp = test_client.post(
        "/",
        data={"url": "http://paypal.com.verify-login.tk/signin"},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"DANGEROUS" in resp.data
    assert b"Brand Watermark Check" in resp.data

    checks = db.get_recent_checks(db_file)
    assert len(checks) == 1
    check_id = checks[0]["id"]
    assert checks[0]["rating"] == "DANGEROUS"

    # Submit feedback
    fb_resp = test_client.post(
        f"/check/{check_id}/feedback",
        data={"feedback": "confirmed_phish"},
        follow_redirects=True,
    )
    assert fb_resp.status_code == 200
    assert db.get_url_check(db_file, check_id)["user_feedback"] == "confirmed_phish"

    # History & delete
    hist = test_client.get("/history?rating=DANGEROUS")
    assert hist.status_code == 200
    assert b"verify-login.tk" in hist.data

    del_resp = test_client.post(f"/history/{check_id}/delete", follow_redirects=True)
    assert del_resp.status_code == 200
    assert db.get_url_check(db_file, check_id) is None


def test_bulk_scan_model_retrain_and_api(client):
    test_client, db_file = client

    # Bulk scan
    bulk_resp = test_client.post(
        "/bulk",
        data={
            "urls_text": "https://docs.python.org/3/\nhttp://192.168.1.99/login/verify.php\n"
        },
        follow_redirects=True,
    )
    assert bulk_resp.status_code == 200
    assert b"docs.python.org" in bulk_resp.data or b"python.org" in bulk_resp.data
    assert db.get_stats(db_file)["total"] == 2

    # Model Lab upload & retrain with custom UCI-format CSV
    rows = ["URL,label"]
    for i in range(15):
        rows.append(f"https://example{i}.org/docs/page,0")
        rows.append(f"http://192.168.1.{i + 10}/paypal-login/verify,1")
    csv_bytes = "\n".join(rows).encode("utf-8")

    retrain_resp = test_client.post(
        "/model",
        data={
            "action": "upload_uci",
            "dataset_name": "Custom Mini UCI Set",
            "dataset_file": (io.BytesIO(csv_bytes), "mini_uci.csv"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert retrain_resp.status_code == 200
    assert b"Custom Mini UCI Set" in retrain_resp.data

    # JSON API
    api_resp = test_client.post(
        "/api/check",
        json={"url": "https://github.com/features"},
    )
    assert api_resp.status_code == 200
    payload = api_resp.get_json()
    assert payload["rating"] == "SAFE"
    assert len(payload["marks"]) == 8

    stats_resp = test_client.get("/api/stats")
    assert stats_resp.status_code == 200
    assert stats_resp.get_json()["total"] == 3
