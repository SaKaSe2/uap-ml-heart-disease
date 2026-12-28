import os

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import argparse
import json
import random
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import joblib
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import torch
from pytorch_tabnet.pretraining import TabNetPretrainer
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_prep import (
    ENGINEERED_FEATURE_LABELS,
    load_and_clean,
    save_eda_plots,
    split_and_scale,
)
from eval_shap import (
    compute_global_shap,
    evaluate_predictions,
    find_optimal_threshold,
    optimize_ensemble_weights,
    save_evaluation_plots,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT / "data" / "heart_disease_health_indicators_BRFSS2015.csv"
DEFAULT_OUT_DIR = ROOT / "models"
SEED = 42
MODEL_KEYS = ("fnn", "tabnet", "xgboost")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_fnn(input_dim: int) -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(
                256,
                activation="swish",
                kernel_regularizer=tf.keras.regularizers.l2(1e-4),
            ),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.30),
            tf.keras.layers.Dense(
                128,
                activation="swish",
                kernel_regularizer=tf.keras.regularizers.l2(1e-4),
            ),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.25),
            tf.keras.layers.Dense(
                64,
                activation="swish",
                kernel_regularizer=tf.keras.regularizers.l2(1e-4),
            ),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.15),
            tf.keras.layers.Dense(32, activation="swish"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    return model


def _first_series(history, candidates: tuple[str, ...]):
    if hasattr(history, "history"):
        history = history.history
    if not isinstance(history, dict):
        return None
    for key in candidates:
        values = history.get(key)
        if values is not None and len(values) > 0:
            return np.asarray(values, dtype=float)
    lowered = {str(key).lower(): key for key in history}
    for candidate in candidates:
        original = lowered.get(candidate.lower())
        if original is None:
            continue
        values = history.get(original)
        if values is not None and len(values) > 0:
            return np.asarray(values, dtype=float)
    return None


def _plot_curve(ax, x, values, label: str, color: str) -> bool:
    if values is None:
        return False
    ax.plot(x[: len(values)], values, label=label, color=color, linewidth=2)
    return True


def _finalize_axis(ax, title: str, ylabel: str, xlabel: str = "Epoch") -> None:
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best")


def save_fnn_history(history, path: Path) -> None:
    hist = history.history if hasattr(history, "history") else dict(history)
    loss = _first_series(hist, ("loss",))
    val_loss = _first_series(hist, ("val_loss",))
    auc = _first_series(hist, ("auc",))
    val_auc = _first_series(hist, ("val_auc",))

    total = max(
        (
            len(series)
            for series in (loss, val_loss, auc, val_auc)
            if series is not None
        ),
        default=0,
    )
    epochs = np.arange(1, total + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    _plot_curve(axes[0], epochs, loss, "Train Loss", "#2563EB")
    _plot_curve(axes[0], epochs, val_loss, "Val Loss", "#DC2626")
    _finalize_axis(axes[0], "FNN Loss", "Loss")

    _plot_curve(axes[1], epochs, auc, "Train AUC", "#2563EB")
    _plot_curve(axes[1], epochs, val_auc, "Val AUC", "#DC2626")
    _finalize_axis(axes[1], "FNN AUC", "AUC")

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_tabnet_history(
    pretrain_history,
    classifier_history,
    path: Path,
) -> None:
    if hasattr(pretrain_history, "history"):
        pretrain_history = pretrain_history.history
    if hasattr(classifier_history, "history"):
        classifier_history = classifier_history.history

    pretrain_loss = _first_series(pretrain_history or {}, ("loss",))
    pretrain_val = _first_series(
        pretrain_history or {},
        ("val_0_unsup_loss_numpy", "val_0_unsup_loss", "val_0_loss", "val_loss", "val_0", "valid_loss"),
    )

    classifier_history = classifier_history or {}
    train_logloss = _first_series(classifier_history, ("train_logloss", "loss"))
    val_logloss = _first_series(
        classifier_history,
        ("valid_logloss", "val_logloss", "val_0_logloss", "valid_loss", "val_loss"),
    )
    train_auc = _first_series(classifier_history, ("train_auc",))
    val_auc = _first_series(classifier_history, ("valid_auc", "val_auc", "val_0_auc"))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    pretrain_steps = np.arange(
        1,
        max(
            (
                len(series)
                for series in (pretrain_loss, pretrain_val)
                if series is not None
            ),
            default=0,
        )
        + 1,
    )
    _plot_curve(axes[0], pretrain_steps, pretrain_loss, "Pretrain Loss", "#7C3AED")
    _plot_curve(axes[0], pretrain_steps, pretrain_val, "Val Loss", "#DB2777")
    _finalize_axis(axes[0], "TabNet Pretraining Loss", "Loss")

    classifier_steps = np.arange(
        1,
        max(
            (
                len(series)
                for series in (train_logloss, val_logloss, train_auc, val_auc)
                if series is not None
            ),
            default=0,
        )
        + 1,
    )
    _plot_curve(axes[1], classifier_steps, train_logloss, "Train LogLoss", "#2563EB")
    _plot_curve(axes[1], classifier_steps, val_logloss, "Val LogLoss", "#DC2626")
    _finalize_axis(axes[1], "TabNet LogLoss", "LogLoss")

    _plot_curve(axes[2], classifier_steps, train_auc, "Train AUC", "#2563EB")
    _plot_curve(axes[2], classifier_steps, val_auc, "Val AUC", "#DC2626")
    _finalize_axis(axes[2], "TabNet AUC", "AUC")

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def run_training(
    data_path: Path,
    out_dir: Path,
    quick: bool = False,
) -> dict:
    data_path = Path(data_path)
    out_dir = Path(out_dir)
    plots_dir = out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    set_seed(SEED)

    X_df, y, eda_stats = load_and_clean(
        data_path,
        sample_n=12000 if quick else None,
    )
    save_eda_plots(X_df, y, plots_dir)
    split = split_and_scale(X_df, y, out_dir)

    X_train = split["X_train"]
    y_train = split["y_train"]
    X_val = split["X_val"]
    y_val = split["y_val"]
    X_test = split["X_test"]
    y_test = split["y_test"]
    feature_names = split["feature_names"]

    input_dim = int(X_train.shape[1])

    fnn_model = build_fnn(input_dim)
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1]),
        y=y_train,
    )
    cw_dict = {0: float(class_weights[0]), 1: float(class_weights[1])}

    fnn_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.AUC(name="pr_auc", curve="PR"),
        ],
    )
    fnn_callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=8,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_auc",
            mode="max",
            factor=0.5,
            patience=3,
            min_lr=1e-5,
        ),
    ]

    start = time.perf_counter()
    fnn_history = fnn_model.fit(
        X_train,
        y_train,
        epochs=5 if quick else 50,
        batch_size=512,
        validation_data=(X_val, y_val),
        class_weight=cw_dict,
        callbacks=fnn_callbacks,
        verbose=2,
    )
    fnn_train_seconds = time.perf_counter() - start

    fnn_model.save(out_dir / "fnn_model.keras")
    fnn_model.save_weights(out_dir / "fnn_model.weights.h5")
    save_fnn_history(fnn_history, plots_dir / "03_fnn_training_history.png")

    tabnet_params = dict(
        n_d=24,
        n_a=24,
        n_steps=4,
        gamma=1.4,
        lambda_sparse=1e-4,
        mask_type="entmax",
    )

    pretrainer = TabNetPretrainer(
        **tabnet_params,
        optimizer_fn=torch.optim.Adam,
        optimizer_params=dict(lr=2e-2),
        seed=SEED,
        verbose=5,
    )
    clf_tabnet = TabNetClassifier(
        **tabnet_params,
        optimizer_fn=torch.optim.Adam,
        optimizer_params=dict(lr=2e-2),
        scheduler_params={"step_size": 12, "gamma": 0.85},
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        seed=SEED,
        verbose=5,
    )

    start = time.perf_counter()
    pretrainer.fit(
        X_train=X_train,
        eval_set=[X_val],
        pretraining_ratio=0.5,
        max_epochs=3 if quick else 30,
        patience=6,
        batch_size=2048,
        virtual_batch_size=256,
        drop_last=False,
    )
    clf_tabnet.fit(
        X_train=X_train,
        y_train=y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        eval_name=["train", "valid"],
        eval_metric=["auc", "logloss"],
        weights=1,
        max_epochs=5 if quick else 50,
        patience=10,
        batch_size=2048,
        virtual_batch_size=256,
        drop_last=False,
        from_unsupervised=pretrainer,
    )
    tabnet_train_seconds = time.perf_counter() - start

    clf_tabnet.save_model(str(out_dir / "tabnet_model"))
    save_tabnet_history(
        getattr(pretrainer, "history", {}) or {},
        getattr(clf_tabnet, "history", {}) or {},
        plots_dir / "04_tabnet_training_history.png",
    )

    scale_pos_weight = float(
        (y_train == 0).sum() / max(1, (y_train == 1).sum())
    )
    xgb_model = XGBClassifier(
        n_estimators=80 if quick else 1200,
        max_depth=5,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=3.0,
        min_child_weight=10,
        gamma=0.2,
        max_delta_step=1,
        scale_pos_weight=scale_pos_weight,
        eval_metric="auc",
        early_stopping_rounds=50,
        random_state=SEED,
        tree_method="hist",
        n_jobs=-1,
    )

    start = time.perf_counter()
    xgb_model.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=50,
    )
    xgb_train_seconds = time.perf_counter() - start

    joblib.dump(xgb_model, out_dir / "xgb_model.pkl")

    val_probs = {
        "fnn": fnn_model.predict(X_val, batch_size=2048, verbose=0).ravel(),
        "tabnet": clf_tabnet.predict_proba(X_val.astype(np.float32))[:, 1],
        "xgboost": xgb_model.predict_proba(X_val)[:, 1],
    }
    test_probs = {
        "fnn": fnn_model.predict(X_test, batch_size=2048, verbose=0).ravel(),
        "tabnet": clf_tabnet.predict_proba(X_test.astype(np.float32))[:, 1],
        "xgboost": xgb_model.predict_proba(X_test)[:, 1],
    }
    train_seconds = {
        "fnn": fnn_train_seconds,
        "tabnet": tabnet_train_seconds,
        "xgboost": xgb_train_seconds,
    }

    ensemble_weights = optimize_ensemble_weights(y_val, val_probs)
    val_probs["ensemble"] = (
        ensemble_weights["xgboost"] * val_probs["xgboost"]
        + ensemble_weights["fnn"] * val_probs["fnn"]
        + ensemble_weights["tabnet"] * val_probs["tabnet"]
    )
    test_probs["ensemble"] = (
        ensemble_weights["xgboost"] * test_probs["xgboost"]
        + ensemble_weights["fnn"] * test_probs["fnn"]
        + ensemble_weights["tabnet"] * test_probs["tabnet"]
    )
    train_seconds["ensemble"] = (
        fnn_train_seconds + tabnet_train_seconds + xgb_train_seconds
    )

    models_summary = {}
    eval_summary = {}
    for key in (*MODEL_KEYS, "ensemble"):
        best_threshold = find_optimal_threshold(y_val, val_probs[key])
        default_metrics = evaluate_predictions(y_test, test_probs[key], 0.50)
        optimal_metrics = evaluate_predictions(
            y_test,
            test_probs[key],
            best_threshold,
        )

        entry = {
            "default_05": default_metrics,
            "optimal": optimal_metrics,
            "best_threshold": round(float(best_threshold), 4),
            "train_seconds": round(float(train_seconds[key]), 3),
        }
        if key == "ensemble":
            entry["weights"] = ensemble_weights
        models_summary[key] = entry
        eval_summary[key] = {
            "metrics": optimal_metrics,
            "threshold": float(best_threshold),
            "confusion_matrix": optimal_metrics["confusion_matrix"],
        }

    save_evaluation_plots(test_probs, eval_summary, y_test, plots_dir)

    shap_global = compute_global_shap(
        xgb_model=xgb_model,
        fnn_model=fnn_model,
        tabnet_model=clf_tabnet,
        X_train=X_train,
        X_test=X_test,
        feature_names=feature_names,
        plots_dir=plots_dir,
        quick=quick,
    )

    summary = {
        "training_version": "v2_fe28_tuned_ensemble",
        "engineered_features": list(ENGINEERED_FEATURE_LABELS.keys()),
        "eda": eda_stats,
        "split_sizes": split["split_sizes"],
        "models": models_summary,
        "shap_global": shap_global,
    }
    summary = _json_safe(summary)
    (out_dir / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Latih FNN, TabNet, dan XGBoost untuk prediksi penyakit jantung."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path ke dataset CSV.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Direktori output untuk model, plot, dan metrik.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Mode smoke test cepat (sample 12000, epoch/estimator kecil).",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    summary = run_training(
        data_path=args.data_path,
        out_dir=args.out_dir,
        quick=args.quick,
    )
    print(f"Training selesai. Output disimpan di: {args.out_dir}")
    print(json.dumps(summary["models"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
