import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
TARGET_COL = "HeartDiseaseorAttack"

ENGINEERED_FEATURE_LABELS: dict[str, str] = {
    "RiskFactorCount": "Jumlah Faktor Risiko Utama",
    "Age_x_HighBP": "Interaksi Usia × Tensi Tinggi",
    "Age_x_GenHlth": "Interaksi Usia × Kesehatan Umum",
    "TotalUnhealthyDays": "Total Hari Sakit (Fisik + Mental)",
    "LifestyleScore": "Skor Gaya Hidup Protektif",
    "MetabolicRisk": "Indeks Risiko Metabolik",
    "BMI_Sq_Excess": "Kelebihan BMI Non-Linear",
}


def engineer_features(X_df: pd.DataFrame) -> pd.DataFrame:
    """Tambahkan 7 fitur interaksi klinis deterministik dari 21 fitur BRFSS 2015."""
    df = X_df.copy()
    has_required = all(
        col in df.columns
        for col in (
            "HighBP",
            "HighChol",
            "Smoker",
            "Stroke",
            "Diabetes",
            "Age",
            "GenHlth",
            "PhysHlth",
            "MentHlth",
            "PhysActivity",
            "Fruits",
            "Veggies",
            "HvyAlcoholConsump",
            "BMI",
        )
    )
    if not has_required:
        return df

    diab_full = (df["Diabetes"] >= 2).astype("float32")
    bmi_obese = (df["BMI"] >= 30.0).astype("float32")

    df["RiskFactorCount"] = (
        df["HighBP"] + df["HighChol"] + df["Smoker"] + df["Stroke"] + diab_full
    ).astype("float32")
    df["Age_x_HighBP"] = (df["Age"] * df["HighBP"]).astype("float32")
    df["Age_x_GenHlth"] = (df["Age"] * df["GenHlth"]).astype("float32")
    df["TotalUnhealthyDays"] = (df["PhysHlth"] + df["MentHlth"]).astype("float32")
    df["LifestyleScore"] = (
        df["PhysActivity"]
        + df["Fruits"]
        + df["Veggies"]
        - df["Smoker"]
        - df["HvyAlcoholConsump"]
    ).astype("float32")
    df["MetabolicRisk"] = (
        df["HighBP"] + df["HighChol"] + (df["Diabetes"] / 2.0) + bmi_obese
    ).astype("float32")
    df["BMI_Sq_Excess"] = (np.maximum(0.0, df["BMI"] - 25.0) ** 2).astype("float32")
    return df.astype("float32")


def _class_counts(y: pd.Series) -> dict[str, int]:
    counts = y.value_counts().reindex([0, 1], fill_value=0)
    return {"0": int(counts.loc[0]), "1": int(counts.loc[1])}


def _target_correlations(X_df: pd.DataFrame, y: pd.Series) -> pd.Series:
    target = pd.Series(y.to_numpy(), index=X_df.index)
    correlations = X_df.apply(lambda column: column.corr(target))
    return correlations.fillna(0.0)


def load_and_clean(
    data_path: Path, sample_n: int | None = None
) -> tuple[pd.DataFrame, pd.Series, dict]:
    df = pd.read_csv(data_path)

    if TARGET_COL not in df.columns:
        raise ValueError(f"Kolom target '{TARGET_COL}' tidak ditemukan pada {data_path}")

    raw_rows = int(len(df))
    raw_class_counts = _class_counts(df[TARGET_COL])
    duplicates_removed = int(df.duplicated().sum())

    df = df.drop_duplicates().reset_index(drop=True)

    if sample_n is not None and sample_n < len(df):
        df, _ = train_test_split(
            df,
            train_size=sample_n,
            stratify=df[TARGET_COL],
            random_state=SEED,
        )
        df = df.reset_index(drop=True)

    y_series = df[TARGET_COL].astype(int).reset_index(drop=True)
    X_raw = df.drop(columns=[TARGET_COL]).astype("float32")
    X_df = engineer_features(X_raw)

    correlations = _target_correlations(X_df, y_series)
    ordered_correlations = sorted(
        correlations.items(),
        key=lambda item: abs(float(item[1])),
        reverse=True,
    )
    top_correlations = {
        str(feature): round(float(value), 6)
        for feature, value in ordered_correlations
    }

    missing_values = int(X_df.isna().sum().sum() + y_series.isna().sum())

    eda_stats = {
        "raw_rows": raw_rows,
        "unique_rows": int(len(df)),
        "duplicates_removed": duplicates_removed,
        "raw_class_counts": raw_class_counts,
        "unique_class_counts": _class_counts(y_series),
        "n_features": int(X_df.shape[1]),
        "n_raw_features": int(X_raw.shape[1]),
        "n_engineered_features": int(X_df.shape[1] - X_raw.shape[1]),
        "missing_values": missing_values,
        "top_correlations": top_correlations,
    }

    return X_df, y_series, eda_stats


def save_eda_plots(X_df: pd.DataFrame, y: pd.Series, plots_dir: Path) -> None:
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#D1D5DB",
            "axes.labelcolor": "#111827",
            "text.color": "#111827",
            "xtick.color": "#374151",
            "ytick.color": "#374151",
        }
    )

    counts = y.value_counts().reindex([0, 1], fill_value=0)
    total = int(counts.sum())
    percentages = (counts / total * 100) if total > 0 else counts * 0.0

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bar_labels = ["Kelas 0", "Kelas 1"]
    bar_colors = ["#2563EB", "#DC2626"]
    bars = ax.bar(
        bar_labels,
        counts.to_numpy(),
        width=0.55,
        color=bar_colors,
        edgecolor="none",
        zorder=3,
    )

    max_count = max(int(counts.max()), 1)
    for bar, count, pct in zip(bars, counts.to_numpy(), percentages.to_numpy()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max_count * 0.015,
            f"{int(count):,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#111827",
        )

    ax.set_title(
        f"Distribusi Kelas Target ({TARGET_COL})",
        fontsize=14,
        fontweight="bold",
        loc="left",
        pad=14,
    )
    ax.set_xlabel("Kelas target", fontsize=11)
    ax.set_ylabel("Jumlah sampel", fontsize=11)
    ax.set_ylim(0, max_count * 1.18)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    ax.grid(axis="x", visible=False)
    sns.despine(ax=ax)

    fig.tight_layout()
    fig.savefig(
        plots_dir / "01_target_distribution.png",
        dpi=170,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

    correlations = (
        _target_correlations(X_df, y)
        .sort_values(key=lambda values: values.abs(), ascending=False)
        .head(12)
    )
    plot_correlations = correlations.iloc[::-1]
    bar_colors = [
        "#DC2626" if value < 0 else "#2563EB"
        for value in plot_correlations.to_numpy()
    ]

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    x_limit = max(float(plot_correlations.abs().max()), 0.05) * 1.28
    bars = ax.barh(
        plot_correlations.index.astype(str),
        plot_correlations.to_numpy(),
        height=0.62,
        color=bar_colors,
        edgecolor="none",
        zorder=3,
    )
    ax.axvline(0.0, color="#6B7280", linewidth=1.0, zorder=4)

    label_offset = x_limit * 0.02
    for bar, value in zip(bars, plot_correlations.to_numpy()):
        if value >= 0:
            text_x = value + label_offset
            horizontal_alignment = "left"
        else:
            text_x = value - label_offset
            horizontal_alignment = "right"
        ax.text(
            text_x,
            bar.get_y() + bar.get_height() / 2,
            f"{value:+.3f}",
            ha=horizontal_alignment,
            va="center",
            fontsize=10,
            fontweight="semibold",
            color="#111827",
        )

    ax.set_xlim(-x_limit, x_limit)
    ax.set_title(
        f"Top 12 Korelasi Fitur terhadap Target ({TARGET_COL})",
        fontsize=14,
        fontweight="bold",
        loc="left",
        pad=14,
    )
    ax.set_xlabel("Koefisien korelasi Pearson", fontsize=11)
    ax.set_ylabel("Fitur", fontsize=11)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E5E7EB", linewidth=0.8)
    ax.grid(axis="y", visible=False)
    sns.despine(ax=ax)

    fig.tight_layout()
    fig.savefig(
        plots_dir / "02_top_correlations.png",
        dpi=170,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def split_and_scale(X_df: pd.DataFrame, y: pd.Series, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_names = list(X_df.columns)

    X_train_raw, X_rest_raw, y_train_raw, y_rest = train_test_split(
        X_df,
        y,
        test_size=0.30,
        stratify=y,
        random_state=SEED,
    )
    X_val_raw, X_test_raw, y_val_raw, y_test_raw = train_test_split(
        X_rest_raw,
        y_rest,
        test_size=0.50,
        stratify=y_rest,
        random_state=SEED,
    )

    scaler = StandardScaler()
    scaler.fit(X_train_raw)

    X_train = scaler.transform(X_train_raw).astype(np.float32)
    X_val = scaler.transform(X_val_raw).astype(np.float32)
    X_test = scaler.transform(X_test_raw).astype(np.float32)

    y_train = y_train_raw.to_numpy(dtype=int)
    y_val = y_val_raw.to_numpy(dtype=int)
    y_test = y_test_raw.to_numpy(dtype=int)

    joblib.dump(scaler, out_dir / "scaler.pkl")
    joblib.dump(feature_names, out_dir / "feature_names.pkl")

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "feature_names": feature_names,
        "split_sizes": {
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
    }
