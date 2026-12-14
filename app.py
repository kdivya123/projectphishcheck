"""PhishCheck Flask web application — Plain-language URL security-mark inspector."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from flask import Flask, flash, jsonify, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

import config
from phishcheck import db
from phishcheck.ml_model import analyze_url, get_model_and_metrics, train_random_forest

SAMPLE_TEST_URLS = [
    {
        "label": "Genuine Site (GitHub Docs)",
        "url": "https://docs.github.com/en/get-started",
        "kind": "safe",
    },
    {
        "label": "Suspicious Shortener / Unencrypted",
        "url": "http://bit.ly/3x902VerifyAccount",
        "kind": "suspicious",
    },
    {
        "label": "Dangerous Fake PayPal Lookalike",
        "url": "http://paypal.com.verify-security-login.tk/signin?session=89412",
        "kind": "dangerous",
    },
    {
        "label": "Dangerous Raw IP Login Trap",
        "url": "http://192.168.45.12:8080/microsoft/login/update-password.php",
        "kind": "dangerous",
    },
]


def create_app(
    db_path: Path | str | None = None,
    model_path: Path | str | None = None,
    metrics_path: Path | str | None = None,
) -> Flask:
    """Application factory for PhishCheck."""
    app = Flask(__name__)
    app.config["SECRET_KEY"] = config.SECRET_KEY
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH

    resolved_db = Path(db_path) if db_path else config.DATABASE_PATH
    resolved_model = Path(model_path) if model_path else config.MODEL_PATH
    resolved_metrics = Path(metrics_path) if metrics_path else config.METRICS_PATH

    app.config["DATABASE_PATH"] = resolved_db
    app.config["MODEL_PATH"] = resolved_model
    app.config["METRICS_PATH"] = resolved_metrics

    config.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    db.init_db(resolved_db)

    _, initial_metrics = get_model_and_metrics(
        model_path=resolved_model,
        metrics_path=resolved_metrics,
    )
    if not db.get_model_runs(resolved_db, limit=1):
        db.save_model_run(resolved_db, initial_metrics)

    @app.context_processor
    def inject_nav_stats() -> dict[str, Any]:
        return {"nav_stats": db.get_stats(app.config["DATABASE_PATH"])}

    @app.route("/", methods=["GET", "POST"])
    def index():
        db_file = app.config["DATABASE_PATH"]
        report = None
        entered_url = ""

        if request.method == "POST":
            entered_url = (request.form.get("url") or "").strip()
            if not entered_url:
                flash("Please paste or type a link to inspect.", "error")
            else:
                try:
                    report = analyze_url(
                        entered_url,
                        model_path=app.config["MODEL_PATH"],
                        metrics_path=app.config["METRICS_PATH"],
                    )
                    check_id = db.save_url_check(db_file, report)
                    report["id"] = check_id
                    report["user_feedback"] = "none"
                except ValueError as exc:
                    flash(str(exc), "error")
        else:
            check_id_arg = request.args.get("check_id", type=int)
            if check_id_arg:
                report = db.get_url_check(db_file, check_id_arg)
                if report:
                    entered_url = report["raw_url"]
                else:
                    flash("Saved report not found.", "warning")

        recent = db.get_recent_checks(db_file, limit=6)
        return render_template(
            "index.html",
            report=report,
            entered_url=entered_url,
            sample_urls=SAMPLE_TEST_URLS,
            recent_checks=recent,
        )

    @app.route("/check/<int:check_id>/feedback", methods=["POST"])
    def submit_feedback(check_id: int):
        db_file = app.config["DATABASE_PATH"]
        feedback = request.form.get("feedback", "none")
        try:
            db.update_feedback(db_file, check_id, feedback)
            flash("Thanks! Your feedback was saved to SQLite.", "success")
        except ValueError as exc:
            flash(str(exc), "error")
        return redirect(url_for("index", check_id=check_id))

    @app.route("/bulk", methods=["GET", "POST"])
    def bulk_check():
        db_file = app.config["DATABASE_PATH"]
        results: list[dict[str, Any]] = []
        raw_text = ""

        if request.method == "POST":
            raw_text = request.form.get("urls_text") or ""
            lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
            if not lines:
                flash("Paste at least one link (one per line) to scan.", "error")
            else:
                for line in lines[:50]:
                    try:
                        res = analyze_url(
                            line,
                            model_path=app.config["MODEL_PATH"],
                            metrics_path=app.config["METRICS_PATH"],
                        )
                        res["id"] = db.save_url_check(db_file, res)
                        results.append(res)
                    except ValueError as exc:
                        results.append(
                            {
                                "raw_url": line,
                                "rating": "ERROR",
                                "risk_score": 0,
                                "summary_headline": str(exc),
                                "anatomy": {"registered_domain": "-"},
                            }
                        )
                flash(f"Scanned {len(results)} link(s) and saved results to history.", "success")

        return render_template("bulk.html", results=results, raw_text=raw_text)

    @app.route("/model", methods=["GET", "POST"])
    def model_lab():
        db_file = app.config["DATABASE_PATH"]
        if request.method == "POST":
            action = request.form.get("action", "retrain_sample")
            if action == "upload_uci":
                uploaded = request.files.get("dataset_file")
                if not uploaded or not uploaded.filename:
                    flash("Please select a UCI phishing URL CSV file to upload.", "error")
                    return redirect(url_for("model_lab"))
                safe_name = secure_filename(uploaded.filename)
                if not safe_name.lower().endswith(".csv"):
                    flash("Please upload a .csv file containing 'URL' and 'label' columns.", "error")
                    return redirect(url_for("model_lab"))
                dest = config.UPLOADS_DIR / safe_name
                uploaded.save(dest)
                ds_name = (request.form.get("dataset_name") or "").strip() or safe_name
                try:
                    metrics = train_random_forest(
                        csv_path=dest,
                        dataset_name=ds_name,
                        model_path=app.config["MODEL_PATH"],
                        metrics_path=app.config["METRICS_PATH"],
                    )
                    db.save_model_run(db_file, metrics)
                    flash(
                        f"Retrained Random Forest on '{ds_name}' "
                        f"({metrics['total_samples']} URLs, test accuracy {metrics['test_accuracy']}%).",
                        "success",
                    )
                except Exception as exc:
                    flash(f"Could not train on uploaded dataset: {exc}", "error")
            else:
                metrics = train_random_forest(
                    csv_path=None,
                    dataset_name="UCI Phishing URL Dataset (Sample)",
                    model_path=app.config["MODEL_PATH"],
                    metrics_path=app.config["METRICS_PATH"],
                )
                db.save_model_run(db_file, metrics)
                flash(
                    f"Retrained Random Forest on bundled UCI sample "
                    f"(test accuracy {metrics['test_accuracy']}%).",
                    "info",
                )
            return redirect(url_for("model_lab"))

        _, current_metrics = get_model_and_metrics(
            model_path=app.config["MODEL_PATH"],
            metrics_path=app.config["METRICS_PATH"],
        )
        runs = db.get_model_runs(db_file, limit=10)
        return render_template("model.html", metrics=current_metrics, runs=runs)

    @app.route("/history")
    def history():
        db_file = app.config["DATABASE_PATH"]
        rating_filter = request.args.get("rating", "ALL").upper()
        active_filter = rating_filter if rating_filter in {"SAFE", "SUSPICIOUS", "DANGEROUS"} else None
        checks = db.get_recent_checks(db_file, rating=active_filter, limit=150)
        stats = db.get_stats(db_file)
        return render_template(
            "history.html",
            checks=checks,
            rating_filter=rating_filter,
            stats=stats,
        )

    @app.route("/history/<int:check_id>/delete", methods=["POST"])
    def remove_check(check_id: int):
        db.delete_check(app.config["DATABASE_PATH"], check_id)
        flash("Removed entry from check history.", "info")
        return redirect(url_for("history"))

    @app.route("/api/check", methods=["POST"])
    def api_check():
        payload = request.get_json(silent=True) or {}
        url_input = (payload.get("url") or "").strip()
        if not url_input:
            return jsonify({"error": "Field 'url' is required."}), 400
        try:
            result = analyze_url(
                url_input,
                model_path=app.config["MODEL_PATH"],
                metrics_path=app.config["METRICS_PATH"],
            )
            check_id = db.save_url_check(app.config["DATABASE_PATH"], result)
            result["id"] = check_id
            return jsonify(result)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/stats")
    def api_stats():
        return jsonify(db.get_stats(app.config["DATABASE_PATH"]))

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=port, debug=False)
