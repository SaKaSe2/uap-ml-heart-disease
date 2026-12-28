import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_prep import ENGINEERED_FEATURE_LABELS, engineer_features
from schema import FEATURE_SCHEMA

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
PLOTS_DIR = MODEL_DIR / "plots"
_CACHE: dict[str, Any] = {}

MODEL_KEYS = ("xgboost", "fnn", "tabnet")


def _label_map() -> dict[str, str]:
    labels: dict[str, str] = {}
    if isinstance(FEATURE_SCHEMA, dict):
        labels = {
            str(name): str(meta.get("label", name))
            if isinstance(meta, dict)
            else str(name)
            for name, meta in FEATURE_SCHEMA.items()
        }
    else:
        for item in FEATURE_SCHEMA:
            if isinstance(item, dict) and "name" in item:
                name = str(item["name"])
                labels[name] = str(item.get("label", name))
    labels.update(ENGINEERED_FEATURE_LABELS)
    return labels


def check_artifacts() -> dict[str, bool]:
    artifacts = {
        "scaler": (MODEL_DIR / "scaler.pkl").exists()
        and (MODEL_DIR / "feature_names.pkl").exists(),
        "fnn": (MODEL_DIR / "fnn_model.keras").exists()
        or (MODEL_DIR / "fnn_model.weights.h5").exists(),
        "tabnet": (MODEL_DIR / "tabnet_model.zip").exists(),
        "xgboost": (MODEL_DIR / "xgb_model.pkl").exists(),
        "metrics": (MODEL_DIR / "metrics_summary.json").exists(),
        "dataset": (MODEL_DIR / "dataset_summary.json").exists(),
    }
    artifacts["all_ready"] = all(
        artifacts[key] for key in ("scaler", "fnn", "tabnet", "xgboost")
    )
    return artifacts


def get_metrics_summary() -> dict:
    if "metrics" in _CACHE:
        return _CACHE["metrics"]

    path = MODEL_DIR / "metrics_summary.json"
    if not path.exists():
        return {}

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}

    if not isinstance(data, dict):
        return {}

    _CACHE["metrics"] = data
    return data


def get_dataset_summary() -> dict:
    if "dataset" in _CACHE:
        return _CACHE["dataset"]

    path = MODEL_DIR / "dataset_summary.json"
    if not path.exists():
        _CACHE["dataset"] = {}
        return _CACHE["dataset"]

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        _CACHE["dataset"] = {}
        return _CACHE["dataset"]

    if not isinstance(data, dict):
        _CACHE["dataset"] = {}
        return _CACHE["dataset"]

    _CACHE["dataset"] = data
    return data


def get_scaler_and_features() -> tuple[Any, list[str]]:
    if "scaler" not in _CACHE:
        path = MODEL_DIR / "scaler.pkl"
        if not path.exists():
            raise FileNotFoundError("Artifak scaler.pkl tidak ditemukan.")
        _CACHE["scaler"] = joblib.load(path)

    if "feature_names" not in _CACHE:
        path = MODEL_DIR / "feature_names.pkl"
        if not path.exists():
            raise FileNotFoundError("Artifak feature_names.pkl tidak ditemukan.")
        names = joblib.load(path)
        _CACHE["feature_names"] = [str(name) for name in names]

    return _CACHE["scaler"], _CACHE["feature_names"]


def _default_input_dim() -> int:
    try:
        _, feature_names = get_scaler_and_features()
        if feature_names:
            return len(feature_names)
    except Exception:
        pass
    return len(_label_map())


def get_fnn_model():
    import tensorflow as tf

    if "fnn" in _CACHE:
        return _CACHE["fnn"]

    keras_path = MODEL_DIR / "fnn_model.keras"
    weights_path = MODEL_DIR / "fnn_model.weights.h5"
    model = None

    if keras_path.exists():
        try:
            model = tf.keras.models.load_model(str(keras_path), compile=False)
        except Exception:
            model = None

    if model is None:
        if not weights_path.exists():
            raise FileNotFoundError(
                "Artifak fnn_model.keras atau fnn_model.weights.h5 tidak ditemukan."
            )
        from train_models import build_fnn

        model = build_fnn(_default_input_dim())
        model.load_weights(str(weights_path))

    _CACHE["fnn"] = model
    return model


def get_xgb_model():
    if "xgb" not in _CACHE:
        path = MODEL_DIR / "xgb_model.pkl"
        if not path.exists():
            raise FileNotFoundError("Artifak xgb_model.pkl tidak ditemukan.")
        _CACHE["xgb"] = joblib.load(path)
    return _CACHE["xgb"]


def get_xgb_explainer(model: Any):
    if "xgb_explainer" not in _CACHE:
        try:
            _CACHE["xgb_explainer"] = shap.TreeExplainer(model)
        except Exception:
            _CACHE["xgb_explainer"] = None
    return _CACHE["xgb_explainer"]


def get_xgb_model_and_explainer():
    model = get_xgb_model()
    return model, get_xgb_explainer(model)


def get_tabnet_model():
    if "tabnet" in _CACHE:
        return _CACHE["tabnet"]

    from pytorch_tabnet.tab_model import TabNetClassifier

    path = MODEL_DIR / "tabnet_model.zip"
    if not path.exists():
        raise FileNotFoundError("Artifak tabnet_model.zip tidak ditemukan.")

    clf = TabNetClassifier()
    clf.load_model(str(path))
    _CACHE["tabnet"] = clf
    return clf


def _format_xai(
    feature_names: list[str],
    values: Any,
    raw_row: dict[str, float],
    mode: str,
) -> list[dict[str, Any]]:
    labels = _label_map()
    array = np.asarray(values, dtype=float).reshape(-1)
    entries: list[dict[str, Any]] = []

    for feature, raw_value in zip(feature_names, array):
        value = float(raw_value)
        rounded = round(value, 4)
        if mode == "attention" or value == 0:
            direction = "attention"
        elif value > 0:
            direction = "up"
        else:
            direction = "down"
        entries.append(
            {
                "feature": feature,
                "label": labels.get(feature, feature),
                "value": rounded,
                "raw_value": raw_row.get(feature),
                "direction": direction,
            }
        )

    entries.sort(key=lambda item: abs(item["value"]), reverse=True)
    return entries


def _extract_shap_vector(shap_values: Any, n_features: int) -> np.ndarray:
    values = shap_values.values if hasattr(shap_values, "values") else shap_values

    if isinstance(values, (list, tuple)):
        if not values:
            raise RuntimeError("Nilai SHAP kosong.")
        values = values[1] if len(values) == 2 else values[-1]
        if hasattr(values, "values"):
            values = values.values

    array = np.asarray(values, dtype=float)
    if array.ndim == 3:
        if array.shape[2] == 1:
            array = array[0, :, 0]
        elif array.shape[2] >= 2:
            array = array[0, :, 1]
        else:
            raise RuntimeError("Bentuk nilai SHAP tidak didukung.")
    elif array.ndim == 2:
        array = array[0]
    elif array.ndim != 1:
        raise RuntimeError("Bentuk nilai SHAP tidak didukung.")

    array = array.reshape(-1)
    if array.size != n_features:
        raise RuntimeError("Jumlah nilai SHAP tidak sesuai jumlah fitur.")
    return array


def _explain_xgboost(
    model: Any,
    explainer: Any,
    x_scaled: np.ndarray,
    feature_names: list[str],
    raw_row: dict[str, float],
) -> list[dict[str, Any]]:
    n_features = len(feature_names)
    values = None

    if explainer is not None:
        try:
            try:
                shap_values = explainer.shap_values(
                    x_scaled, check_additivity=False
                )
            except TypeError:
                shap_values = explainer.shap_values(x_scaled)
            values = _extract_shap_vector(shap_values, n_features)
        except Exception:
            values = None

    if values is None:
        import xgboost as xgb

        contribs = model.get_booster().predict(
            xgb.DMatrix(x_scaled), pred_contribs=True
        )
        contribs = np.asarray(contribs, dtype=float)
        if contribs.ndim == 1:
            contribs = contribs.reshape(1, -1)
        if contribs.shape[1] < n_features:
            raise RuntimeError(
                "Jumlah kontribusi SHAP tidak sesuai jumlah fitur."
            )
        values = contribs[0, :n_features]

    return _format_xai(feature_names, values, raw_row, "shap")


def _explain_fnn(
    model: Any,
    x_scaled: np.ndarray,
    feature_names: list[str],
    raw_row: dict[str, float],
) -> list[dict[str, Any]]:
    import tensorflow as tf

    x_tensor = tf.convert_to_tensor(x_scaled, dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(x_tensor)
        try:
            output = model(x_tensor, training=False)
        except TypeError:
            output = model(x_tensor)
        output = tf.reduce_sum(output)
    gradients = tape.gradient(output, x_tensor)
    if gradients is None:
        raise RuntimeError("Gradien model FNN tidak tersedia.")
    values = (gradients * x_tensor).numpy().reshape(-1)
    return _format_xai(feature_names, values, raw_row, "gradient")


def _explain_tabnet(
    model: Any,
    x_scaled: np.ndarray,
    feature_names: list[str],
    raw_row: dict[str, float],
) -> list[dict[str, Any]]:
    result = model.explain(x_scaled.astype(np.float32))
    m_explain = result[0] if isinstance(result, (tuple, list)) else result
    attention = np.asarray(m_explain, dtype=float)
    if attention.ndim == 2:
        attention = attention[0]
    attention = attention.reshape(-1)
    if attention.size != len(feature_names):
        raise RuntimeError("Jumlah bobot attention tidak sesuai jumlah fitur.")

    attention = np.maximum(attention, 0.0)
    total = float(np.sum(attention))
    percentages = (
        attention / total * 100.0 if total > 0 else np.zeros_like(attention)
    )
    return _format_xai(feature_names, percentages, raw_row, "attention")


def _threshold_for(metrics: dict[str, Any], key: str) -> float:
    models = metrics.get("models", {}) if isinstance(metrics, dict) else {}
    entry = models.get(key, {}) if isinstance(models, dict) else {}
    threshold = (
        entry.get("best_threshold", 0.50)
        if isinstance(entry, dict)
        else 0.50
    )
    try:
        value = float(threshold)
    except (TypeError, ValueError):
        return 0.50
    return value if np.isfinite(value) else 0.50


def _predict_xgboost(model: Any, x_scaled: np.ndarray) -> float:
    probabilities = np.asarray(model.predict_proba(x_scaled), dtype=float)
    if probabilities.ndim == 2 and probabilities.shape[1] >= 2:
        return float(probabilities[0, 1])
    return float(probabilities.reshape(-1)[0])


def _predict_fnn(model: Any, x_scaled: np.ndarray) -> float:
    try:
        prediction = model.predict(x_scaled, verbose=0)
    except TypeError:
        prediction = model.predict(x_scaled)
    return float(np.asarray(prediction, dtype=float).reshape(-1)[0])


def _predict_tabnet(model: Any, x_scaled: np.ndarray) -> float:
    probabilities = np.asarray(
        model.predict_proba(x_scaled.astype(np.float32)),
        dtype=float,
    )
    if probabilities.ndim == 2 and probabilities.shape[1] >= 2:
        return float(probabilities[0, 1])
    return float(probabilities.reshape(-1)[0])


def _risk_level(votes: int, avg_prob: float) -> str:
    if votes >= 2 or avg_prob >= 0.55:
        return "Tinggi"
    if votes == 1 or avg_prob >= 0.30:
        return "Sedang"
    return "Rendah"


def iter_screening(cleaned_input: dict[str, float]) -> Iterator[dict[str, Any]]:
    """Jalankan inferensi 3 model secara bertahap dan hasilkan event progres."""
    yield {"type": "progress", "percent": 6, "stage": "Validasi fitur & memuat scaler"}
    scaler, feature_names = get_scaler_and_features()
    metrics = get_metrics_summary()

    df_raw = pd.DataFrame([cleaned_input]).astype("float32")
    if any(col not in df_raw.columns for col in feature_names):
        df_prepared = engineer_features(df_raw)
    else:
        df_prepared = df_raw
    df = df_prepared.reindex(columns=feature_names, fill_value=0.0).astype("float32")
    feature_row = {
        str(k): float(v) for k, v in df.iloc[0].to_dict().items()
    }
    x_scaled = scaler.transform(df).astype(np.float32)
    yield {"type": "progress", "percent": 15, "stage": f"Normalisasi {len(feature_names)} fitur selesai (StandardScaler)"}

    artifacts = check_artifacts()
    probabilities: dict[str, float] = {}
    models: dict[str, dict[str, Any]] = {}
    explanations: dict[str, list[dict[str, Any]]] = {
        "xgboost": [],
        "fnn": [],
        "tabnet": [],
    }

    stage_specs = [
        ("xgboost", 22, 42, "Menjalankan XGBoost & TreeSHAP"),
        ("fnn", 48, 72, "Menjalankan FNN & atribusi gradien"),
        ("tabnet", 76, 94, "Menjalankan TabNet & attention mask"),
    ]

    for key, start_pct, done_pct, label in stage_specs:
        yield {"type": "progress", "percent": start_pct, "stage": label}
        if not artifacts.get(key):
            continue

        model = None
        try:
            if key == "xgboost":
                model = get_xgb_model()
            elif key == "fnn":
                model = get_fnn_model()
            else:
                model = get_tabnet_model()
        except Exception:
            model = None

        if model is None:
            continue

        try:
            if key == "xgboost":
                probability = _predict_xgboost(model, x_scaled)
            elif key == "fnn":
                probability = _predict_fnn(model, x_scaled)
            else:
                probability = _predict_tabnet(model, x_scaled)

            probability = float(np.clip(probability, 0.0, 1.0))
            threshold = _threshold_for(metrics, key)
            probabilities[key] = probability
            models[key] = {
                "probability": round(probability, 4),
                "risk_percent": round(probability * 100.0, 2),
                "threshold": round(threshold, 4),
                "positive_vote": bool(probability >= threshold),
            }
        except Exception:
            pass

        try:
            if key == "xgboost":
                xgb_explainer = None
                try:
                    xgb_explainer = get_xgb_explainer(model)
                except Exception:
                    xgb_explainer = None
                explanations["xgboost"] = _explain_xgboost(
                    model, xgb_explainer, x_scaled, feature_names, feature_row
                )
            elif key == "fnn":
                explanations["fnn"] = _explain_fnn(
                    model, x_scaled, feature_names, feature_row
                )
            else:
                explanations["tabnet"] = _explain_tabnet(
                    model, x_scaled, feature_names, feature_row
                )
        except Exception:
            pass

        yield {"type": "progress", "percent": done_pct, "stage": f"{key.upper()} selesai"}

    high_risk_votes = sum(
        1 for entry in models.values() if entry["positive_vote"]
    )
    ens_weights = (
        (metrics.get("models") or {}).get("ensemble", {}).get("weights")
        if isinstance(metrics, dict)
        else None
    )
    if (
        isinstance(ens_weights, dict)
        and probabilities
        and all(k in ens_weights for k in probabilities)
    ):
        w_sum = sum(float(ens_weights[k]) for k in probabilities)
        avg_prob = (
            sum(float(ens_weights[k]) * probabilities[k] for k in probabilities) / w_sum
            if w_sum > 0
            else float(np.mean(list(probabilities.values())))
        )
    else:
        avg_prob = (
            float(np.mean(list(probabilities.values())))
            if probabilities
            else 0.0
        )
    consensus = {
        "avg_prob": round(avg_prob, 4),
        "avg_probability": round(avg_prob, 4),
        "high_risk_votes": int(high_risk_votes),
        "total_models": len(models),
        "risk_level": _risk_level(high_risk_votes, avg_prob),
    }

    yield {"type": "progress", "percent": 100, "stage": "Konsensus & penjelasan XAI siap"}
    yield {
        "type": "result",
        "result": {
            "models": models,
            "consensus": consensus,
            "explanations": explanations,
            "input": dict(cleaned_input),
        },
    }


def run_screening(cleaned_input: dict[str, float]) -> dict[str, Any]:
    """Jalankan inferensi penuh dan kembalikan payload hasil akhir."""
    final_result: dict[str, Any] = {}
    for event in iter_screening(cleaned_input):
        if event.get("type") == "result":
            final_result = event["result"]
    return final_result
