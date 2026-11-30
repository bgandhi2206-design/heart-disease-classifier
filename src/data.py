"""Data loading, cleaning, and editorial-styled EDA visualization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from src.config import (
    CLASS_LABELS,
    CP_CATEGORIES,
    CP_LABELS,
    FIGURES_DIR,
    NUMERIC_FEATURES,
    PALETTE,
    RAW_CSV_PATH,
    RAW_TARGET_COL,
    SELECTED_FEATURES,
    TARGET_COL,
    UCI_HEART_DATASET_ID,
)


def apply_editorial_plot_style() -> None:
    """Configure matplotlib to match the warm-paper editorial palette."""
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["paper"],
            "axes.facecolor": PALETTE["paper"],
            "savefig.facecolor": PALETTE["paper"],
            "savefig.edgecolor": PALETTE["paper"],
            "text.color": PALETTE["ink"],
            "axes.labelcolor": PALETTE["ink"],
            "axes.titlecolor": PALETTE["ink"],
            "xtick.color": PALETTE["ink_muted"],
            "ytick.color": PALETTE["ink_muted"],
            "axes.edgecolor": PALETTE["rule"],
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": PALETTE["rule"],
            "grid.linestyle": ":",
            "grid.linewidth": 0.8,
            "grid.alpha": 0.75,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial"],
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.frameon": True,
            "legend.facecolor": PALETTE["paper_alt"],
            "legend.edgecolor": PALETTE["rule"],
            "legend.fontsize": 9.5,
        }
    )


def load_raw_data(
    csv_path: Path = RAW_CSV_PATH,
    dataset_id: int = UCI_HEART_DATASET_ID,
) -> tuple[pd.DataFrame, str]:
    """Load UCI Cleveland Heart Disease dataset via ucimlrepo, falling back to CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from ucimlrepo import fetch_ucirepo

        dataset = fetch_ucirepo(id=dataset_id)
        df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
        if not csv_path.exists():
            df.to_csv(csv_path, index=False)
        return df, f"ucimlrepo (id={dataset_id})"
    except Exception as exc:
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            return (
                df,
                f"local CSV fallback ({csv_path.name}; remote unavailable: {type(exc).__name__})",
            )
        raise RuntimeError(
            f"Failed to fetch UCI dataset id={dataset_id} and fallback file {csv_path} was not found."
        ) from exc


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw records, validate bounds, remove duplicates, and binarize target."""
    required = SELECTED_FEATURES + [RAW_TARGET_COL]
    missing_cols = [col for col in required if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    initial_rows = int(len(df))
    full_missing = {
        col: int(df[col].isna().sum()) for col in df.columns if df[col].isna().sum() > 0
    }

    # Drop exact full-record duplicates first so genuine distinct patients sharing
    # only the 4 subset features are preserved.
    deduped_full = df.drop_duplicates().copy()
    full_duplicates_removed = initial_rows - int(len(deduped_full))

    subset = deduped_full[required].copy()
    for col in required:
        subset[col] = pd.to_numeric(subset[col], errors="coerce")

    selected_missing_before = {col: int(subset[col].isna().sum()) for col in required}

    # Flag physiologically impossible values as missing so they are excluded cleanly.
    impossible_counts = {
        "age_invalid": int(((subset["age"] <= 0) | (subset["age"] > 120)).sum()),
        "chol_invalid": int(((subset["chol"] <= 0) | (subset["chol"] > 1000)).sum()),
        "trestbps_invalid": int(((subset["trestbps"] <= 0) | (subset["trestbps"] > 300)).sum()),
        "cp_invalid": int((~subset["cp"].isin(CP_CATEGORIES)).sum()),
        "num_invalid": int(((subset[RAW_TARGET_COL] < 0) | (subset[RAW_TARGET_COL] > 4)).sum()),
    }

    subset.loc[(subset["age"] <= 0) | (subset["age"] > 120), "age"] = np.nan
    subset.loc[(subset["chol"] <= 0) | (subset["chol"] > 1000), "chol"] = np.nan
    subset.loc[(subset["trestbps"] <= 0) | (subset["trestbps"] > 300), "trestbps"] = np.nan
    subset.loc[~subset["cp"].isin(CP_CATEGORIES), "cp"] = np.nan
    subset.loc[(subset[RAW_TARGET_COL] < 0) | (subset[RAW_TARGET_COL] > 4), RAW_TARGET_COL] = np.nan

    rows_before_dropna = int(len(subset))
    cleaned = subset.dropna(subset=required).copy()
    rows_dropped_invalid_or_missing = rows_before_dropna - int(len(cleaned))

    cleaned["age"] = cleaned["age"].astype(float)
    cleaned["chol"] = cleaned["chol"].astype(float)
    cleaned["trestbps"] = cleaned["trestbps"].astype(float)
    cleaned["cp"] = cleaned["cp"].astype(int)
    cleaned[RAW_TARGET_COL] = cleaned[RAW_TARGET_COL].astype(int)
    cleaned[TARGET_COL] = (cleaned[RAW_TARGET_COL] > 0).astype(int)

    class_counts = cleaned[TARGET_COL].value_counts().sort_index().to_dict()
    audit: dict[str, Any] = {
        "initial_rows": initial_rows,
        "full_dataset_missing_columns": full_missing,
        "full_duplicates_removed": full_duplicates_removed,
        "selected_missing_before": selected_missing_before,
        "impossible_values_flagged": impossible_counts,
        "rows_dropped_invalid_or_missing": rows_dropped_invalid_or_missing,
        "final_rows": int(len(cleaned)),
        "class_distribution": {CLASS_LABELS[int(k)]: int(v) for k, v in class_counts.items()},
        "raw_num_distribution": {
            int(k): int(v) for k, v in cleaned[RAW_TARGET_COL].value_counts().sort_index().items()
        },
    }
    return cleaned.reset_index(drop=True), audit


def _save_figure(fig: plt.Figure, path: Path) -> Path:
    """Save figure with tight layout and close it to free memory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor=PALETTE["paper"])
    plt.close(fig)
    return path


def plot_class_balance(df: pd.DataFrame, figures_dir: Path = FIGURES_DIR) -> Path:
    """Plot binary class balance alongside original angiographic severity grades."""
    apply_editorial_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), gridspec_kw={"width_ratios": [1.1, 1.2]})
    fig.suptitle(
        f"Cohort Target Balance (Cleveland Heart Disease, n = {len(df)})",
        fontsize=13.5,
        fontweight="bold",
        fontfamily="serif",
        y=1.02,
    )

    counts = df[TARGET_COL].value_counts().sort_index()
    labels = [CLASS_LABELS[i] for i in counts.index]
    colors = [PALETTE["teal"], PALETTE["soft_red"]]
    bars = axes[0].bar(
        labels, counts.values, color=colors, width=0.52, edgecolor=PALETTE["ink"], linewidth=0.6
    )
    axes[0].set_title("Binarized Classification Target", fontfamily="serif", pad=10)
    axes[0].set_ylabel("Patients")
    axes[0].set_ylim(0, max(counts.values) * 1.2)
    axes[0].xaxis.grid(False)
    for bar, count in zip(bars, counts.values, strict=True):
        pct = 100.0 * count / len(df)
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 4,
            f"{count} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=PALETTE["ink"],
        )

    raw_counts = df[RAW_TARGET_COL].value_counts().sort_index()
    raw_colors = [PALETTE["teal"]] + [PALETTE["soft_red"]] * (len(raw_counts) - 1)
    raw_alphas = [0.95, 0.55, 0.70, 0.85, 1.0][: len(raw_counts)]
    raw_bars = axes[1].bar(
        [f"Grade {i}" for i in raw_counts.index],
        raw_counts.values,
        color=raw_colors,
        edgecolor=PALETTE["ink"],
        linewidth=0.6,
        width=0.56,
    )
    for bar, alpha in zip(raw_bars, raw_alphas, strict=True):
        bar.set_alpha(alpha)
    axes[1].set_title("Original UCI Severity Grade (num 0-4)", fontfamily="serif", pad=10)
    axes[1].set_ylabel("Patients")
    axes[1].set_ylim(0, max(raw_counts.values) * 1.18)
    axes[1].xaxis.grid(False)
    for bar, count in zip(raw_bars, raw_counts.values, strict=True):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 3,
            f"{count}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            color=PALETTE["ink"],
        )

    fig.tight_layout()
    return _save_figure(fig, figures_dir / "eda_class_balance.png")


def plot_distributions_by_class(df: pd.DataFrame, figures_dir: Path = FIGURES_DIR) -> Path:
    """Plot KDE and histogram distributions of numeric features split by target class."""
    apply_editorial_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    fig.suptitle(
        "Clinical Feature Distributions by Heart Disease Status",
        fontsize=13.5,
        fontweight="bold",
        fontfamily="serif",
        y=1.03,
    )

    feature_titles = {
        "age": ("Age", "Years"),
        "chol": ("Serum Cholesterol", "mg/dL"),
        "trestbps": ("Resting Blood Pressure", "mm Hg"),
    }

    for ax, col in zip(axes, NUMERIC_FEATURES, strict=True):
        title, unit = feature_titles[col]
        for cls_val, color in [(0, PALETTE["teal"]), (1, PALETTE["soft_red"])]:
            subset = df.loc[df[TARGET_COL] == cls_val, col]
            sns.histplot(
                subset,
                ax=ax,
                stat="density",
                bins=15,
                color=color,
                alpha=0.22,
                edgecolor=color,
                linewidth=0.5,
            )
            sns.kdeplot(
                subset,
                ax=ax,
                color=color,
                linewidth=2.0,
                label=f"{CLASS_LABELS[cls_val]} (mean {subset.mean():.1f})",
            )
            ax.axvline(subset.mean(), color=color, linestyle="--", linewidth=1.1, alpha=0.85)

        ax.set_title(title, fontfamily="serif", pad=8)
        ax.set_xlabel(unit)
        ax.set_ylabel("Density" if ax is axes[0] else "")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
        ax.legend(loc="upper right", fontsize=8.3)

    fig.tight_layout()
    return _save_figure(fig, figures_dir / "eda_distributions_by_class.png")


def plot_correlation_heatmap(df: pd.DataFrame, figures_dir: Path = FIGURES_DIR) -> Path:
    """Plot feature-target Pearson correlation matrix with editorial diverging palette."""
    apply_editorial_plot_style()
    cols = ["age", "chol", "trestbps", "cp", TARGET_COL]
    display_names = {
        "age": "Age",
        "chol": "Cholesterol",
        "trestbps": "Resting BP",
        "cp": "Chest Pain (1-4)",
        TARGET_COL: "Heart Disease",
    }
    corr = df[cols].corr()
    corr.index = [display_names[c] for c in corr.index]
    corr.columns = [display_names[c] for c in corr.columns]

    cmap = LinearSegmentedColormap.from_list(
        "editorial_diverging",
        [PALETTE["teal"], PALETTE["paper"], PALETTE["soft_red"]],
    )

    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    sns.heatmap(
        corr,
        ax=ax,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        center=0.0,
        vmin=-0.6,
        vmax=0.6,
        square=True,
        linewidths=1.0,
        linecolor=PALETTE["paper"],
        cbar_kws={"shrink": 0.82, "label": "Pearson r"},
        annot_kws={"fontsize": 10, "color": PALETTE["ink"]},
    )
    ax.grid(False)
    ax.set_title(
        "Pairwise Correlation Matrix\n(Note: cp is coded 1-4; model uses one-hot encoding)",
        fontfamily="serif",
        pad=12,
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    return _save_figure(fig, figures_dir / "eda_correlation_heatmap.png")


def plot_cp_vs_target(df: pd.DataFrame, figures_dir: Path = FIGURES_DIR) -> Path:
    """Plot chest pain category counts and heart disease prevalence."""
    apply_editorial_plot_style()
    ct = pd.crosstab(df["cp"], df[TARGET_COL]).reindex(CP_CATEGORIES, fill_value=0)
    totals = ct.sum(axis=1)
    disease_rate = 100.0 * ct[1] / totals.replace(0, np.nan)
    labels = [f"{CP_LABELS[c]}\n(cp={c})" for c in CP_CATEGORIES]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    fig.suptitle(
        "Chest Pain Presentation vs. Heart Disease Diagnosis",
        fontsize=13.5,
        fontweight="bold",
        fontfamily="serif",
        y=1.02,
    )

    x = np.arange(len(CP_CATEGORIES))
    width = 0.36
    b0 = axes[0].bar(
        x - width / 2,
        ct[0].values,
        width=width,
        color=PALETTE["teal"],
        edgecolor=PALETTE["ink"],
        linewidth=0.6,
        label=CLASS_LABELS[0],
    )
    b1 = axes[0].bar(
        x + width / 2,
        ct[1].values,
        width=width,
        color=PALETTE["soft_red"],
        edgecolor=PALETTE["ink"],
        linewidth=0.6,
        label=CLASS_LABELS[1],
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_ylabel("Patients")
    axes[0].set_title("Patient Counts by Chest Pain Type", fontfamily="serif", pad=10)
    axes[0].set_ylim(0, max(ct.values.max(), 1) * 1.18)
    axes[0].xaxis.grid(False)
    axes[0].legend(loc="upper left")
    for bar in list(b0) + list(b1):
        h = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.8,
            f"{int(h)}",
            ha="center",
            va="bottom",
            fontsize=8.8,
        )

    rate_bars = axes[1].bar(
        x,
        disease_rate.values,
        width=0.52,
        color=[PALETTE["slate"], PALETTE["teal"], PALETTE["ochre"], PALETTE["soft_red"]],
        edgecolor=PALETTE["ink"],
        linewidth=0.6,
    )
    cohort_rate = 100.0 * float(df[TARGET_COL].mean())
    axes[1].axhline(
        cohort_rate,
        color=PALETTE["ink_muted"],
        linestyle="--",
        linewidth=1.1,
        label=f"Cohort average ({cohort_rate:.1f}%)",
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=9)
    axes[1].set_ylabel("Heart Disease Rate (%)")
    axes[1].set_ylim(0, 92)
    axes[1].set_title("Observed Heart Disease Prevalence (%)", fontfamily="serif", pad=10)
    axes[1].xaxis.grid(False)
    axes[1].legend(loc="upper left")
    for bar, rate, n_tot in zip(rate_bars, disease_rate.values, totals.values, strict=True):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2.2,
            f"{rate:.1f}%\n(n={n_tot})",
            ha="center",
            va="bottom",
            fontsize=8.8,
            color=PALETTE["ink"],
        )

    fig.tight_layout()
    return _save_figure(fig, figures_dir / "eda_cp_vs_target.png")


def generate_eda_plots(df: pd.DataFrame, figures_dir: Path = FIGURES_DIR) -> list[Path]:
    """Generate and save all four exploratory analysis figures."""
    return [
        plot_class_balance(df, figures_dir),
        plot_distributions_by_class(df, figures_dir),
        plot_correlation_heatmap(df, figures_dir),
        plot_cp_vs_target(df, figures_dir),
    ]
