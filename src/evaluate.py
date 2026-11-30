"""Test-set evaluation, screening-first model selection, plots, and model persistence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import (
    BEST_MODEL_PATH,
    CLASS_LABELS,
    COMPARISON_CSV_PATH,
    CP_CATEGORIES,
    CP_LABELS,
    FIGURES_DIR,
    METADATA_JSON_PATH,
    MODEL_COLORS,
    MODEL_FILE_MAP,
    MODELS_DIR,
    NUMERIC_FEATURES,
    PALETTE,
    TARGET_COL,
)
from src.data import apply_editorial_plot_style
from src.train import TrainedModelResult


def evaluate_models(
    trained_results: list[TrainedModelResult],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Compute test-set classification metrics and ROC curves for all five models."""
    rows: list[dict[str, Any]] = []
    artifacts: dict[str, dict[str, Any]] = {}

    for item in trained_results:
        y_pred = item.pipeline.predict(X_test)
        y_prob = item.pipeline.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        tn, fp, fn, tp = (int(v) for v in cm.ravel())
        fpr, tpr, _ = roc_curve(y_test, y_prob)

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        roc_auc = float(roc_auc_score(y_test, y_prob))
        # Balanced screening score giving slightly higher weight to recall than precision/F1.
        screening_score = 0.55 * rec + 0.45 * f1

        rows.append(
            {
                "model": item.name,
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "roc_auc": round(roc_auc, 4),
                "cv_f1_mean": round(item.cv_f1_mean, 4),
                "cv_f1_std": round(item.cv_f1_std, 4),
                "cv_recall_mean": round(item.cv_recall_mean, 4),
                "cv_recall_std": round(item.cv_recall_std, 4),
                "cv_mean_std": f"{item.cv_f1_mean:.3f} ± {item.cv_f1_std:.3f}",
                "cv_recall_mean_std": f"{item.cv_recall_mean:.3f} ± {item.cv_recall_std:.3f}",
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "training_time_sec": round(item.training_time_sec, 3),
                "screening_score": round(screening_score, 4),
                "best_params": json.dumps(item.best_params),
            }
        )
        artifacts[item.name] = {
            "result": item,
            "cm": cm,
            "fpr": fpr,
            "tpr": tpr,
            "roc_auc": roc_auc,
        }

    comparison_df = (
        pd.DataFrame(rows)
        .sort_values(
            by=["recall", "f1", "roc_auc", "accuracy"], ascending=[False, False, False, False]
        )
        .reset_index(drop=True)
    )
    return comparison_df, artifacts


def select_best_model(comparison_df: pd.DataFrame) -> tuple[str, str]:
    """Select the top screening model prioritizing recall alongside F1, and explain why."""
    # Prefer models with strong recall without sacrificing balanced F1 performance.
    top_row = comparison_df.iloc[0]
    best_name = str(top_row["model"])
    runner_up = comparison_df.iloc[1] if len(comparison_df) > 1 else None

    rationale = (
        f"{best_name} was selected as the primary screening model because it achieved the highest "
        f"test recall ({top_row['recall']:.1%}, catching {int(top_row['tp'])} of "
        f"{int(top_row['tp'] + top_row['fn'])} positive cases with {int(top_row['fn'])} false negatives) "
        f"alongside an F1 score of {top_row['f1']:.3f} and ROC-AUC of {top_row['roc_auc']:.3f}."
    )
    if runner_up is not None:
        rationale += (
            f" Compared with {runner_up['model']} (recall {runner_up['recall']:.1%}, "
            f"F1 {runner_up['f1']:.3f}), it balances sensitivity against false alarms for an "
            f"early educational screening context where missed positive cases are costlier than follow-up checks."
        )
    return best_name, rationale


def plot_roc_curves(
    comparison_df: pd.DataFrame,
    artifacts: dict[str, dict[str, Any]],
    best_name: str,
    figures_dir: Path = FIGURES_DIR,
) -> Path:
    """Plot overlaid ROC curves for all five models on warm paper styling."""
    apply_editorial_plot_style()
    fig, ax = plt.subplots(figsize=(7.6, 5.6))

    for _, row in comparison_df.iterrows():
        name = str(row["model"])
        art = artifacts[name]
        is_best = name == best_name
        ax.plot(
            art["fpr"],
            art["tpr"],
            color=MODEL_COLORS.get(name, PALETTE["ink"]),
            linewidth=2.7 if is_best else 1.8,
            alpha=0.98 if is_best else 0.78,
            linestyle="-",
            label=f"{name} (AUC = {art['roc_auc']:.3f})" + (" · Selected" if is_best else ""),
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1.1,
        color=PALETTE["ink_muted"],
        alpha=0.8,
        label="Chance baseline (AUC = 0.500)",
    )
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("False Positive Rate (1 − Specificity)")
    ax.set_ylabel("True Positive Rate (Recall / Sensitivity)")
    ax.set_title("Test-Set ROC Curves Across All Five Classifiers", fontfamily="serif", pad=12)
    ax.legend(loc="lower right", fontsize=9)

    fig.tight_layout()
    figures_dir.mkdir(parents=True, exist_ok=True)
    out_path = figures_dir / "roc_curves.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=PALETTE["paper"])
    plt.close(fig)
    return out_path


def plot_confusion_matrices(
    comparison_df: pd.DataFrame,
    artifacts: dict[str, dict[str, Any]],
    best_name: str,
    figures_dir: Path = FIGURES_DIR,
) -> Path:
    """Plot a clean 2x3 confusion matrix grid for the five classifiers."""
    apply_editorial_plot_style()
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.6))
    holdout_n = int(next(iter(artifacts.values()))["cm"].sum()) if artifacts else 0
    fig.suptitle(
        f"Test-Set Confusion Matrices (n = {holdout_n} Stratified Holdout)",
        fontsize=14,
        fontweight="bold",
        fontfamily="serif",
        y=1.01,
    )

    cmap = LinearSegmentedColormap.from_list(
        "paper_to_teal",
        [PALETTE["paper"], "#C8D7D4", PALETTE["teal"]],
    )

    flat_axes = axes.ravel()
    for idx, (_, row) in enumerate(comparison_df.iterrows()):
        name = str(row["model"])
        ax = flat_axes[idx]
        cm = artifacts[name]["cm"]
        ax.imshow(cm, cmap=cmap, vmin=0, vmax=max(int(cm.max()), 1))
        ax.grid(False)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["No Disease", "Heart Disease"], fontsize=9)
        ax.set_yticklabels(["No Disease", "Heart Disease"], fontsize=9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual" if idx % 3 == 0 else "")

        title_suffix = " (Selected)" if name == best_name else ""
        ax.set_title(
            f"{name}{title_suffix}\nRecall {row['recall']:.1%} · F1 {row['f1']:.3f}",
            fontfamily="serif",
            fontsize=11,
            pad=8,
        )

        cell_labels = [["TN", "FP"], ["FN", "TP"]]
        for r in range(2):
            for c in range(2):
                val = int(cm[r, c])
                text_color = PALETTE["paper"] if val > cm.max() * 0.62 else PALETTE["ink"]
                ax.text(
                    c,
                    r,
                    f"{val}\n({cell_labels[r][c]})",
                    ha="center",
                    va="center",
                    fontsize=10.5,
                    fontweight="bold",
                    color=text_color,
                )

    # Use the 6th panel for a calm reading guide on screening trade-offs.
    guide_ax = flat_axes[5]
    guide_ax.axis("off")
    guide_text = (
        "Reading these matrices\n\n"
        "• TP (bottom-right): Heart disease\n  correctly flagged.\n"
        "• FN (bottom-left): Missed cases —\n  costliest error in screening.\n"
        "• FP (top-right): Flagged for a\n  follow-up check when clear.\n"
        "• TN (top-left): Correctly cleared.\n\n"
        "Selection prioritizes high recall\n"
        "alongside solid F1 balance."
    )
    guide_ax.text(
        0.08,
        0.5,
        guide_text,
        va="center",
        ha="left",
        fontsize=9.6,
        color=PALETTE["ink_muted"],
        linespacing=1.45,
        bbox={
            "boxstyle": "round,pad=0.8",
            "facecolor": PALETTE["paper_alt"],
            "edgecolor": PALETTE["rule"],
        },
    )

    fig.tight_layout()
    out_path = figures_dir / "confusion_matrices.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=PALETTE["paper"])
    plt.close(fig)
    return out_path


def plot_metric_comparison(
    comparison_df: pd.DataFrame,
    best_name: str,
    figures_dir: Path = FIGURES_DIR,
) -> Path:
    """Plot grouped bar chart comparing Accuracy, Precision, Recall, F1, and ROC-AUC."""
    apply_editorial_plot_style()
    metrics = ["recall", "f1", "roc_auc", "precision", "accuracy"]
    metric_labels = {
        "recall": "Recall",
        "f1": "F1 Score",
        "roc_auc": "ROC-AUC",
        "precision": "Precision",
        "accuracy": "Accuracy",
    }
    metric_colors = {
        "recall": PALETTE["soft_red"],
        "f1": PALETTE["teal"],
        "roc_auc": PALETTE["terracotta"],
        "precision": PALETTE["ochre"],
        "accuracy": PALETTE["slate"],
    }

    fig, ax = plt.subplots(figsize=(11.4, 5.1))
    x = np.arange(len(comparison_df))
    bar_width = 0.15

    for idx, metric in enumerate(metrics):
        offset = (idx - 2) * bar_width
        values = comparison_df[metric].values
        bars = ax.bar(
            x + offset,
            values,
            width=bar_width,
            color=metric_colors[metric],
            edgecolor=PALETTE["ink"],
            linewidth=0.45,
            label=metric_labels[metric],
        )
        for bar, val in zip(bars, values, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color=PALETTE["ink_muted"],
                rotation=90,
            )

    tick_labels = [
        f"{name}\n[Selected]" if name == best_name else name for name in comparison_df["model"]
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels, fontsize=9.8)
    ax.set_ylim(0.0, 1.06)
    ax.set_ylabel("Score (Test Set)")
    ax.set_title(
        "Model Performance Comparison Across Five Evaluation Metrics", fontfamily="serif", pad=12
    )
    ax.xaxis.grid(False)
    ax.legend(loc="upper right", ncol=5, fontsize=8.8)

    fig.tight_layout()
    out_path = figures_dir / "metric_comparison.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=PALETTE["paper"])
    plt.close(fig)
    return out_path


def _compute_feature_context(df: pd.DataFrame) -> dict[str, Any]:
    """Compute cohort summary statistics used for validation and plain-English notes."""
    numeric_stats: dict[str, dict[str, float]] = {}
    for col in NUMERIC_FEATURES:
        s0 = df.loc[df[TARGET_COL] == 0, col]
        s1 = df.loc[df[TARGET_COL] == 1, col]
        numeric_stats[col] = {
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "mean": float(df[col].mean()),
            "median": float(df[col].median()),
            "std": float(df[col].std()),
            "no_disease_mean": float(s0.mean()),
            "heart_disease_mean": float(s1.mean()),
        }

    cp_rates: dict[str, dict[str, Any]] = {}
    for cp_val in CP_CATEGORIES:
        sub = df[df["cp"] == cp_val]
        cp_rates[str(cp_val)] = {
            "label": CP_LABELS[cp_val],
            "count": int(len(sub)),
            "heart_disease_rate": round(float(sub[TARGET_COL].mean()), 4) if len(sub) else 0.0,
        }

    return {"numeric": numeric_stats, "cp_rates": cp_rates}


def save_artifacts(
    comparison_df: pd.DataFrame,
    artifacts: dict[str, dict[str, Any]],
    best_name: str,
    rationale: str,
    cleaned_df: pd.DataFrame,
    cleaning_audit: dict[str, Any],
    data_source: str,
    train_size: int,
    test_size: int,
) -> dict[str, Any]:
    """Save all models via joblib, comparison CSV, evaluation charts, and metadata JSON."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    comparison_df.to_csv(COMPARISON_CSV_PATH, index=False)

    for name, art in artifacts.items():
        filename = MODEL_FILE_MAP[name]
        joblib.dump(art["result"].pipeline, MODELS_DIR / filename)
        if name == best_name:
            joblib.dump(art["result"].pipeline, BEST_MODEL_PATH)

    plot_roc_curves(comparison_df, artifacts, best_name, FIGURES_DIR)
    plot_confusion_matrices(comparison_df, artifacts, best_name, FIGURES_DIR)
    plot_metric_comparison(comparison_df, best_name, FIGURES_DIR)

    metadata: dict[str, Any] = {
        "project": "Heart Disease Risk Classification",
        "data_source": data_source,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "total_rows": int(len(cleaned_df)),
            "train_rows": int(train_size),
            "test_rows": int(test_size),
            "features": ["age", "chol", "trestbps", "cp"],
            "class_labels": {str(k): v for k, v in CLASS_LABELS.items()},
            "cleaning_audit": cleaning_audit,
            "feature_context": _compute_feature_context(cleaned_df),
        },
        "best_model": {
            "name": best_name,
            "file": MODEL_FILE_MAP[best_name],
            "rationale": rationale,
            "selection_criterion": "Prioritize Recall alongside F1 score for medical screening",
        },
        "models": comparison_df.to_dict(orient="records"),
    }
    METADATA_JSON_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    metrics_payload: dict[str, Any] = {
        "project": metadata["project"],
        "generated_at": metadata["generated_at"],
        "dataset": {
            "total_rows": metadata["dataset"]["total_rows"],
            "train_rows": metadata["dataset"]["train_rows"],
            "test_rows": metadata["dataset"]["test_rows"],
            "features": metadata["dataset"]["features"],
            "class_labels": metadata["dataset"]["class_labels"],
        },
        "best_model": metadata["best_model"],
        "models": metadata["models"],
        "figures": {
            "roc_curves": "/figures/roc_curves.png",
            "confusion_matrices": "/figures/confusion_matrices.png",
            "metric_comparison": "/figures/metric_comparison.png",
            "eda_class_balance": "/figures/eda_class_balance.png",
            "eda_distributions": "/figures/eda_distributions_by_class.png",
            "eda_correlation": "/figures/eda_correlation_heatmap.png",
            "eda_cp_vs_target": "/figures/eda_cp_vs_target.png",
        },
    }
    (MODELS_DIR / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    return metadata
