import json
import os
import sys
from pathlib import Path

from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
    send_from_directory,
    stream_with_context,
)

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_prep import ENGINEERED_FEATURE_LABELS
from predictor import (
    PLOTS_DIR,
    check_artifacts,
    get_dataset_summary,
    get_metrics_summary,
    iter_screening,
    run_screening,
)
from schema import FEATURE_SCHEMA, PATIENT_PRESETS, validate_payload

app = Flask(__name__, template_folder="templates", static_folder="static")


def _list_plots() -> list[str]:
    if not PLOTS_DIR.exists():
        return []
    return sorted(
        path.name for path in PLOTS_DIR.glob("*.png") if path.is_file()
    )


def _weighted_f1_from_cm(cm) -> float | None:
    """Hitung weighted F1 eksak dari confusion matrix [[TN, FP], [FN, TP]]."""
    if not (isinstance(cm, list) and len(cm) == 2 and len(cm[0]) == 2 and len(cm[1]) == 2):
        return None
    tn, fp = float(cm[0][0]), float(cm[0][1])
    fn, tp = float(cm[1][0]), float(cm[1][1])
    n0 = tn + fp
    n1 = fn + tp
    total = n0 + n1
    if total <= 0:
        return None
    f1_0 = (2.0 * tn / (2.0 * tn + fp + fn)) if (2.0 * tn + fp + fn) > 0 else 0.0
    f1_1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 0.0
    return round((n0 * f1_0 + n1 * f1_1) / total, 4)


def _enrich_metrics_with_weighted_f1(metrics: dict) -> dict:
    """Pastikan weighted_f1 tersedia pada setiap model (kompatibel artefak v1 & v2)."""
    if not isinstance(metrics, dict):
        return {}
    models = metrics.get("models")
    if not isinstance(models, dict):
        return metrics
    for entry in models.values():
        if not isinstance(entry, dict):
            continue
        for mode_key in ("default_05", "optimal"):
            block = entry.get(mode_key)
            if isinstance(block, dict) and block.get("weighted_f1") is None:
                wf1 = _weighted_f1_from_cm(block.get("confusion_matrix"))
                if wf1 is not None:
                    block["weighted_f1"] = wf1
    return metrics


def _compute_best_summary(metrics: dict) -> dict:
    """Hitung model terbaik secara keseluruhan dan per metrik dari data uji."""
    models = metrics.get("models", {}) if isinstance(metrics, dict) else {}
    label_map = {"xgboost": "XGBoost", "fnn": "FNN", "tabnet": "TabNet"}
    all_keys = list(label_map.keys()) + (["ensemble"] if "ensemble" in models else [])
    metric_keys = (
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "weighted_f1",
        "roc_auc",
        "pr_auc",
    )

    best_per_metric: dict[str, list[str]] = {}
    for mk in metric_keys:
        vals: dict[str, float] = {}
        for key in all_keys:
            entry = models.get(key) or {}
            opt = entry.get("optimal") or {}
            val = opt.get(mk)
            if val is not None:
                try:
                    vals[key] = float(val)
                except (TypeError, ValueError):
                    pass
        if vals:
            max_val = max(vals.values())
            best_per_metric[mk] = [
                k for k, v in vals.items() if abs(v - max_val) <= 1e-6
            ]
        else:
            best_per_metric[mk] = []

    overall_key = None
    best_roc = -1.0
    for key in label_map:
        opt = (models.get(key) or {}).get("optimal") or {}
        val = opt.get("roc_auc")
        if val is not None and float(val) > best_roc:
            best_roc = float(val)
            overall_key = key

    pr_key = None
    best_pr = -1.0
    for key in label_map:
        opt = (models.get(key) or {}).get("optimal") or {}
        val = opt.get("pr_auc")
        if val is not None and float(val) > best_pr:
            best_pr = float(val)
            pr_key = key

    return {
        "overall_key": overall_key,
        "overall_label": label_map.get(overall_key, ""),
        "overall_metrics": (models.get(overall_key) or {}).get("optimal", {})
        if overall_key
        else {},
        "overall_train_seconds": (models.get(overall_key) or {}).get("train_seconds")
        if overall_key
        else None,
        "pr_key": pr_key,
        "pr_label": label_map.get(pr_key, ""),
        "pr_metrics": (models.get(pr_key) or {}).get("optimal", {}) if pr_key else {},
        "ensemble_metrics": (models.get("ensemble") or {}).get("optimal", {})
        if "ensemble" in models
        else {},
        "best_per_metric": best_per_metric,
    }


def _build_dashboard_context() -> dict:
    status = check_artifacts()
    metrics = _enrich_metrics_with_weighted_f1(get_metrics_summary())
    dataset = get_dataset_summary()
    plots = _list_plots()
    schema = FEATURE_SCHEMA
    presets = PATIENT_PRESETS
    best_summary = _compute_best_summary(metrics)
    feature_labels = {
        str(item["name"]): str(item.get("label", item["name"]))
        for item in schema
        if isinstance(item, dict) and "name" in item
    }
    feature_labels.update(ENGINEERED_FEATURE_LABELS)

    dashboard_data = {
        "status": status,
        "schema": schema,
        "presets": presets,
        "metrics": metrics,
        "dataset": dataset,
        "plots": plots,
        "best_summary": best_summary,
        "feature_labels": feature_labels,
    }

    return {
        "status": status,
        "schema": schema,
        "presets": presets,
        "metrics": metrics,
        "dataset": dataset,
        "plots": plots,
        "best_summary": best_summary,
        "feature_labels": feature_labels,
        "dashboard_data": dashboard_data,
    }


def _valid_feature_names() -> set[str]:
    if isinstance(FEATURE_SCHEMA, dict):
        return set(FEATURE_SCHEMA.keys())
    return {
        str(item["name"])
        for item in FEATURE_SCHEMA
        if isinstance(item, dict) and "name" in item
    }


@app.get("/")
def index():
    return render_template("index.html", **_build_dashboard_context())


@app.get("/plots/<path:filename>")
def plot_file(filename: str):
    return send_from_directory(PLOTS_DIR, filename)


@app.get("/health")
def health():
    return jsonify({"status": "ok", "artifacts": check_artifacts()})


@app.get("/api/metrics")
def api_metrics():
    return jsonify(
        {
            "metrics": get_metrics_summary(),
            "plots": [f"/plots/{name}" for name in _list_plots()],
        }
    )


@app.get("/api/dataset")
def api_dataset():
    return jsonify(get_dataset_summary())


@app.post("/api/predict")
def api_predict():
    payload = request.get_json(silent=True)
    cleaned, errors = validate_payload(payload)
    if errors:
        return jsonify({"error": "; ".join(errors)}), 400

    if not check_artifacts()["all_ready"]:
        return (
            jsonify(
                {
                    "error": (
                        "Artefak model belum lengkap di folder models/. "
                        "Jalankan training terlebih dahulu."
                    )
                }
            ),
            503,
        )

    result = run_screening(cleaned)
    return jsonify(result), 200


def _compute_simulate_delta(before: dict, after: dict) -> dict:
    before_avg = float(before["consensus"]["avg_prob"])
    after_avg = float(after["consensus"]["avg_prob"])
    delta_avg_prob = after_avg - before_avg

    before_models = before.get("models", {})
    after_models = after.get("models", {})
    per_model = {
        key: round(
            float(after_models[key]["risk_percent"])
            - float(before_models[key]["risk_percent"]),
            2,
        )
        for key in after_models
        if key in before_models
    }
    return {
        "avg_prob": round(delta_avg_prob, 4),
        "avg_percent": round(delta_avg_prob * 100.0, 2),
        "per_model": per_model,
    }


def _validate_simulate_request(payload) -> tuple[dict | None, dict | None, str | None]:
    if not isinstance(payload, dict):
        return None, None, "Body JSON harus berupa objek."

    baseline = payload.get("baseline")
    overrides = payload.get("overrides")
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, dict):
        return None, None, "Field overrides wajib berupa objek."

    base_clean, errors = validate_payload(baseline)
    if errors:
        return None, None, "; ".join(errors)

    valid_names = _valid_feature_names()
    merged = dict(baseline)
    for key, value in overrides.items():
        if key in valid_names:
            merged[key] = value

    sim_clean, errors = validate_payload(merged)
    if errors:
        return None, None, "; ".join(errors)

    return base_clean, sim_clean, None


def _ndjson_response(generator):
    return Response(
        stream_with_context(generator),
        mimetype="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/predict-stream")
def api_predict_stream():
    payload = request.get_json(silent=True)
    cleaned, errors = validate_payload(payload)
    if errors:
        return jsonify({"error": "; ".join(errors)}), 400

    if not check_artifacts()["all_ready"]:
        return (
            jsonify(
                {
                    "error": (
                        "Artefak model belum lengkap di folder models/. "
                        "Jalankan training terlebih dahulu."
                    )
                }
            ),
            503,
        )

    def _generate():
        for event in iter_screening(cleaned):
            if event.get("type") == "progress":
                yield json.dumps(event) + "\n"
            elif event.get("type") == "result":
                yield json.dumps({"type": "done", "data": event["result"]}) + "\n"

    return _ndjson_response(_generate())


@app.post("/api/simulate")
def api_simulate():
    payload = request.get_json(silent=True)
    base_clean, sim_clean, err_msg = _validate_simulate_request(payload)
    if err_msg:
        return jsonify({"error": err_msg}), 400

    if not check_artifacts()["all_ready"]:
        return (
            jsonify(
                {
                    "error": (
                        "Artefak model belum lengkap di folder models/. "
                        "Jalankan training terlebih dahulu."
                    )
                }
            ),
            503,
        )

    before = run_screening(base_clean)
    after = run_screening(sim_clean)
    delta = _compute_simulate_delta(before, after)

    return jsonify({"before": before, "after": after, "delta": delta}), 200


@app.post("/api/simulate-stream")
def api_simulate_stream():
    payload = request.get_json(silent=True)
    base_clean, sim_clean, err_msg = _validate_simulate_request(payload)
    if err_msg:
        return jsonify({"error": err_msg}), 400

    if not check_artifacts()["all_ready"]:
        return (
            jsonify(
                {
                    "error": (
                        "Artefak model belum lengkap di folder models/. "
                        "Jalankan training terlebih dahulu."
                    )
                }
            ),
            503,
        )

    def _generate():
        before = {}
        after = {}
        for event in iter_screening(base_clean):
            if event.get("type") == "progress":
                pct = max(2, int(round(event["percent"] * 0.48)))
                yield json.dumps(
                    {
                        "type": "progress",
                        "percent": pct,
                        "stage": f"Baseline: {event['stage']}",
                    }
                ) + "\n"
            elif event.get("type") == "result":
                before = event["result"]

        for event in iter_screening(sim_clean):
            if event.get("type") == "progress":
                pct = min(99, 50 + int(round(event["percent"] * 0.49)))
                yield json.dumps(
                    {
                        "type": "progress",
                        "percent": pct,
                        "stage": f"Simulasi: {event['stage']}",
                    }
                ) + "\n"
            elif event.get("type") == "result":
                after = event["result"]

        delta = _compute_simulate_delta(before, after)
        yield json.dumps(
            {"type": "progress", "percent": 100, "stage": "Perbandingan simulasi selesai"}
        ) + "\n"
        yield json.dumps(
            {
                "type": "done",
                "data": {"before": before, "after": after, "delta": delta},
            }
        ) + "\n"

    return _ndjson_response(_generate())


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    app.run(host=host, port=port, debug=False)
