from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import shap
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

MODEL_KEYS = ("fnn", "tabnet", "xgboost")
ALL_MODEL_KEYS = ("fnn", "tabnet", "xgboost", "ensemble")
MODEL_LABELS = {
    "fnn": "FNN",
    "tabnet": "TabNet",
    "xgboost": "XGBoost",
    "ensemble": "Ensemble",
}
MODEL_COLORS = {
    "fnn": "#4C72B0",
    "tabnet": "#DD8452",
    "xgboost": "#55A868",
    "ensemble": "#8172B3",
}
METRIC_KEYS = (
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc",
    "pr_auc",
)
METRIC_LABELS = (
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score",
    "ROC-AUC",
    "PR-AUC",
)


def _to_prob_vector(probs) -> np.ndarray:
    arr = np.asarray(probs, dtype=float)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        arr = arr[:, 1] if arr.shape[1] == 2 else arr[:, -1]
    return arr.reshape(-1)


def _lookup_by_model(mapping, key: str):
    if not isinstance(mapping, dict):
        return None
    if key in mapping:
        return mapping[key]
    lowered = {str(k).lower(): v for k, v in mapping.items()}
    if key.lower() in lowered:
        return lowered[key.lower()]
    aliases = {
        "xgboost": ("xgb",),
        "fnn": ("neural_network",),
        "tabnet": (),
    }
    for alias in aliases.get(key.lower(), ()):
        if alias in lowered:
            return lowered[alias]
    return None


def _resolve_eval_entry(eval_summary: dict, key: str):
    entry = _lookup_by_model(eval_summary, key)
    if entry is None and isinstance(eval_summary, dict):
        for container_name in ("metrics", "results", "evaluations"):
            container = eval_summary.get(container_name)
            candidate = _lookup_by_model(container, key)
            if candidate is not None:
                entry = candidate
                break
    if not isinstance(entry, dict):
        return {}, None, None

    metrics_container = entry.get("metrics")
    if isinstance(metrics_container, dict):
        merged = dict(entry)
        merged.update(metrics_container)
    else:
        merged = dict(entry)

    threshold = None
    for source in (entry, merged):
        for threshold_key in ("threshold", "optimal_threshold", "best_threshold"):
            if source.get(threshold_key) is not None:
                threshold = source[threshold_key]
                break
        if threshold is not None:
            break

    if threshold is None and isinstance(eval_summary, dict):
        for container_name in ("thresholds", "optimal_thresholds"):
            container = eval_summary.get(container_name)
            candidate = _lookup_by_model(container, key)
            if candidate is not None:
                threshold = candidate
                break

    cm = merged.get("confusion_matrix")
    if cm is None:
        cm = entry.get("confusion_matrix")
    return merged, threshold, cm


def find_optimal_threshold(y_val, val_probs) -> float:
    y_true = np.asarray(y_val).astype(int).reshape(-1)
    probs = _to_prob_vector(val_probs)
    thresholds = np.linspace(0.15, 0.85, 141)

    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in thresholds:
        preds = (probs >= threshold).astype(int)
        current_f1 = float(f1_score(y_true, preds, zero_division=0))
        if current_f1 > best_f1:
            best_f1 = current_f1
            best_threshold = float(threshold)
    return best_threshold


def evaluate_predictions(y_true, probs, threshold: float) -> dict:
    y_true_arr = np.asarray(y_true).astype(int).reshape(-1)
    prob_arr = _to_prob_vector(probs)
    preds = (prob_arr >= float(threshold)).astype(int)

    cm = confusion_matrix(y_true_arr, preds)
    return {
        "accuracy": round(float(accuracy_score(y_true_arr, preds)), 4),
        "precision": round(
            float(precision_score(y_true_arr, preds, zero_division=0)), 4
        ),
        "recall": round(float(recall_score(y_true_arr, preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true_arr, preds, zero_division=0)), 4),
        "weighted_f1": round(
            float(f1_score(y_true_arr, preds, average="weighted", zero_division=0)), 4
        ),
        "macro_f1": round(
            float(f1_score(y_true_arr, preds, average="macro", zero_division=0)), 4
        ),
        "roc_auc": round(float(roc_auc_score(y_true_arr, prob_arr)), 4),
        "pr_auc": round(float(average_precision_score(y_true_arr, prob_arr)), 4),
        "confusion_matrix": cm.tolist(),
    }


def optimize_ensemble_weights(
    y_val, val_probs: dict[str, np.ndarray]
) -> dict[str, float]:
    """Cari bobot soft-voting optimal (XGBoost, FNN, TabNet) pada data validasi."""
    y_true = np.asarray(y_val).astype(int).reshape(-1)
    p_xgb = _to_prob_vector(val_probs["xgboost"])
    p_fnn = _to_prob_vector(val_probs["fnn"])
    p_tab = _to_prob_vector(val_probs["tabnet"])

    best_score = -1.0
    best_weights = {"xgboost": 0.45, "fnn": 0.35, "tabnet": 0.20}
    grid = np.linspace(0.05, 0.85, 17)
    for w_xgb in grid:
        for w_fnn in grid:
            w_tab = 1.0 - w_xgb - w_fnn
            if w_tab < 0.049 or w_tab > 0.851:
                continue
            blend = w_xgb * p_xgb + w_fnn * p_fnn + w_tab * p_tab
            score = float(roc_auc_score(y_true, blend)) + float(
                average_precision_score(y_true, blend)
            )
            if score > best_score:
                best_score = score
                best_weights = {
                    "xgboost": round(float(w_xgb), 4),
                    "fnn": round(float(w_fnn), 4),
                    "tabnet": round(float(w_tab), 4),
                }
    return best_weights


def save_evaluation_plots(
    test_probs: dict[str, np.ndarray],
    eval_summary: dict,
    y_test: np.ndarray,
    plots_dir: Path,
) -> None:
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_test).astype(int).reshape(-1)
    sns.set_theme(style="whitegrid", context="notebook")

    active_keys = [
        k for k in ALL_MODEL_KEYS if _lookup_by_model(test_probs, k) is not None
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for key in active_keys:
        probs_raw = _lookup_by_model(test_probs, key)
        if probs_raw is None:
            continue

        probs = _to_prob_vector(probs_raw)
        label = MODEL_LABELS[key]
        color = MODEL_COLORS[key]
        metrics, _, _ = _resolve_eval_entry(eval_summary, key)

        fpr, tpr, _ = roc_curve(y_true, probs)
        roc_auc = metrics.get("roc_auc")
        if roc_auc is None:
            roc_auc = roc_auc_score(y_true, probs)
        axes[0].plot(
            fpr,
            tpr,
            color=color,
            linewidth=2.4 if key == "ensemble" else 2.0,
            linestyle="--" if key == "ensemble" else "-",
            label=f"{label} (AUC = {float(roc_auc):.4f})",
        )

        precision, recall, _ = precision_recall_curve(y_true, probs)
        pr_auc = metrics.get("pr_auc")
        if pr_auc is None:
            pr_auc = average_precision_score(y_true, probs)
        axes[1].plot(
            recall,
            precision,
            color=color,
            linewidth=2.4 if key == "ensemble" else 2.0,
            linestyle="--" if key == "ensemble" else "-",
            label=f"{label} (PR-AUC = {float(pr_auc):.4f})",
        )

    axes[0].plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        linewidth=1,
        label="Random",
    )
    axes[0].set_title("ROC Curve Comparison", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title(
        "Precision-Recall Curve Comparison", fontsize=13, fontweight="bold"
    )
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        plots_dir / "05_roc_pr_comparison.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, key in zip(axes, MODEL_KEYS):
        metrics, threshold, cm = _resolve_eval_entry(eval_summary, key)
        if cm is None:
            probs_raw = _lookup_by_model(test_probs, key)
            if probs_raw is not None:
                used_threshold = 0.5 if threshold is None else float(threshold)
                probs = _to_prob_vector(probs_raw)
                cm = confusion_matrix(
                    y_true, (probs >= used_threshold).astype(int)
                ).tolist()
            else:
                cm = [[0, 0], [0, 0]]

        cm_arr = np.asarray(cm, dtype=int)
        sns.heatmap(
            cm_arr,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            square=True,
            linewidths=0.5,
            annot_kws={"size": 14},
            ax=ax,
        )
        title = f"Confusion Matrix - {MODEL_LABELS[key]}"
        if threshold is not None:
            title += f" (threshold = {float(threshold):.2f})"
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")
        ax.set_xticklabels(["Negative", "Positive"], rotation=0)
        ax.set_yticklabels(["Negative", "Positive"], rotation=0)

    fig.tight_layout()
    fig.savefig(
        plots_dir / "06_confusion_matrices.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 6))
    x_positions = np.arange(len(METRIC_KEYS))
    bar_keys = [k for k in ALL_MODEL_KEYS if _lookup_by_model(eval_summary, k)]
    if not bar_keys:
        bar_keys = list(MODEL_KEYS)
    width = 0.8 / max(len(bar_keys), 1)
    for idx, key in enumerate(bar_keys):
        metrics, _, _ = _resolve_eval_entry(eval_summary, key)
        values = []
        for metric_key in METRIC_KEYS:
            value = metrics.get(metric_key)
            if value is None and metric_key == "f1_score":
                value = metrics.get("f1")
            values.append(0.0 if value is None else float(value))

        offset = (idx - (len(bar_keys) - 1) / 2.0) * width
        bars = ax.bar(
            x_positions + offset,
            values,
            width,
            label=MODEL_LABELS[key],
            color=MODEL_COLORS[key],
            edgecolor="white",
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(METRIC_LABELS)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title(
        "Evaluation Metrics Comparison at Optimal Threshold",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(loc="upper right", ncol=len(bar_keys))
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(
        plots_dir / "07_metrics_comparison.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)


def _mean_abs_shap(shap_values) -> np.ndarray:
    values = shap_values
    if hasattr(values, "values"):
        values = values.values

    if isinstance(values, (list, tuple)):
        if len(values) == 0:
            raise ValueError("SHAP values cannot be empty.")
        if len(values) == 1:
            values = values[0]
        elif len(values) == 2:
            values = values[1]
        else:
            values = values[-1]
        if hasattr(values, "values"):
            values = values.values

    values = np.asarray(values, dtype=float)

    if values.ndim == 3:
        if values.shape[2] == 1:
            values = values[:, :, 0]
        elif values.shape[2] == 2:
            values = values[:, :, 1]
        else:
            values = values[:, :, -1]
    elif values.ndim == 1:
        return np.abs(values).reshape(-1)
    elif values.ndim != 2:
        raise ValueError(f"Unsupported SHAP values shape: {values.shape}")

    return np.mean(np.abs(values), axis=0).reshape(-1)


def compute_global_shap(
    xgb_model,
    fnn_model,
    tabnet_model,
    X_train,
    X_test,
    feature_names: list[str],
    plots_dir: Path,
    quick: bool = False,
) -> dict:
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    feature_names = [str(name) for name in feature_names]

    xgb_sample_size = 200 if quick else 1000
    X_xgb = X_test[:xgb_sample_size]
    try:
        xgb_explainer = shap.TreeExplainer(xgb_model)
        sv_xgb = xgb_explainer.shap_values(X_xgb)
    except Exception:
        import xgboost as xgb_lib

        booster = xgb_model.get_booster()
        contribs = booster.predict(xgb_lib.DMatrix(X_xgb), pred_contribs=True)
        sv_xgb = contribs[:, : len(feature_names)]
    xgb_mean_abs = _mean_abs_shap(sv_xgb)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        sv_xgb,
        X_xgb,
        feature_names=feature_names,
        max_display=12,
        show=False,
    )
    fig = plt.gcf()
    fig.savefig(
        plots_dir / "08_shap_xgb_summary.png",
        bbox_inches="tight",
        dpi=150,
    )
    plt.close(fig)

    neural_sample_size = 40 if quick else 120
    X_fnn = X_test[:neural_sample_size]
    try:
        fnn_explainer = shap.GradientExplainer(fnn_model, X_train[:100])
        sv_fnn = fnn_explainer.shap_values(X_fnn)
    except Exception:
        fnn_background = shap.kmeans(X_train, 20)
        fnn_explainer = shap.KernelExplainer(
            lambda x: fnn_model.predict(x, verbose=0).ravel(),
            fnn_background,
        )
        sv_fnn = fnn_explainer.shap_values(X_fnn, nsamples=80)
    fnn_mean_abs = _mean_abs_shap(sv_fnn)

    X_tab = X_test[:neural_sample_size]
    tab_background = shap.kmeans(X_train, 20)
    tab_explainer = shap.KernelExplainer(
        lambda x: tabnet_model.predict_proba(x.astype(np.float32))[:, 1],
        tab_background,
    )
    sv_tab = tab_explainer.shap_values(X_tab, nsamples=80)
    tab_mean_abs = _mean_abs_shap(sv_tab)
    tabnet_attention = np.asarray(
        tabnet_model.feature_importances_, dtype=float
    ).reshape(-1)

    contributions = {}
    for key, values in (
        ("xgboost", xgb_mean_abs),
        ("fnn", fnn_mean_abs),
        ("tabnet", tab_mean_abs),
    ):
        total = float(np.sum(values))
        if total > 0:
            contributions[key] = (values / total) * 100.0
        else:
            contributions[key] = np.zeros_like(values, dtype=float)

    average_contribution = (
        contributions["xgboost"] + contributions["fnn"] + contributions["tabnet"]
    ) / 3.0
    order = np.argsort(average_contribution)[::-1]
    top_indices = order[:10]
    top_features = [feature_names[int(i)] for i in top_indices]

    fig, axes = plt.subplots(1, 3, figsize=(20, 6), sharex=True)
    y_positions = np.arange(len(top_indices))
    all_top_values = np.concatenate(
        [contributions[key][top_indices] for key in ("xgboost", "fnn", "tabnet")]
    )
    max_value = float(np.max(all_top_values)) if all_top_values.size else 0.0
    x_limit = max(max_value * 1.18, 1.0)
    top_count = min(10, len(feature_names))

    for ax, key in zip(axes, ("xgboost", "fnn", "tabnet")):
        values = contributions[key][top_indices]
        bars = ax.barh(
            y_positions,
            values,
            color=MODEL_COLORS[key],
            edgecolor="white",
        )
        ax.set_yticks(y_positions)
        ax.set_yticklabels(top_features)
        ax.invert_yaxis()
        ax.set_xlim(0, x_limit)
        ax.set_title(
            f"{MODEL_LABELS[key]} - Top {top_count} Features",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xlabel("SHAP Contribution (%)")
        ax.grid(axis="x", alpha=0.3)
        ax.set_axisbelow(True)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_width() + x_limit * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}%",
                va="center",
                ha="left",
                fontsize=8,
            )

    axes[0].set_ylabel("Feature")
    fig.suptitle(
        "Global SHAP Feature Importance Comparison",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(
        plots_dir / "09_shap_global_3models.png",
        bbox_inches="tight",
        dpi=150,
    )
    plt.close(fig)

    def _to_feature_dict(values: np.ndarray) -> dict[str, float]:
        return {
            name: float(value)
            for name, value in zip(feature_names, values.tolist())
        }

    return {
        "xgboost": _to_feature_dict(xgb_mean_abs),
        "fnn": _to_feature_dict(fnn_mean_abs),
        "tabnet": _to_feature_dict(tab_mean_abs),
        "tabnet_attention": _to_feature_dict(tabnet_attention),
        "top_features": top_features,
    }
