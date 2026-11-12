"""Academic figures for the LFW face verification benchmark.

Files produced (under figures/):
    - roc_curves.png            : ROC curves of all models (panel includes log-x)
    - score_distributions.png   : genuine vs impostor histogram
    - accuracy_per_fold.png     : 10-fold accuracy + CI95 (boxplot + points)
    - threshold_sweep.png       : accuracy against the cosine threshold (each model)
    - summary_table.png         : metric summary table (PNG)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from utils.face_metrics import (  # noqa: E402
    LFWPair,
    VerificationReport,
    auc_trapezoid,
    best_accuracy_threshold,
    equal_error_rate,
    roc_curve,
)


_COLORS = {
    "arcface": "#1f77b4",
    "facenet": "#d62728",
    "deepface": "#2ca02c",
}


def _color(name: str) -> str:
    return _COLORS.get(name.lower().split("[")[0], "#444444")


# ---------------------------------------------------------------------------
# 1) ROC curves
# ---------------------------------------------------------------------------

def plot_roc_curves(
    score_matrix: Dict[str, np.ndarray],
    labels: np.ndarray,
    out_path: Path,
) -> None:
    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(12, 5))

    for name, scores in score_matrix.items():
        valid = ~np.isnan(scores)
        s = scores[valid]
        y = labels[valid]
        fpr, tpr, _ = roc_curve(s, y)
        auc = auc_trapezoid(fpr, tpr)
        for ax in (ax_lin, ax_log):
            ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.4f})",
                    color=_color(name), linewidth=2)

    for ax in (ax_lin, ax_log):
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--", alpha=0.5,
                label="random")
        ax.set_xlabel("False Positive Rate (FAR)")
        ax.set_ylabel("True Positive Rate (TAR)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")

    ax_lin.set_title("ROC — linear axis")
    ax_log.set_title("ROC — log axis (focus on low FAR)")
    ax_log.set_xscale("log")
    ax_log.set_xlim(1e-4, 1.0)
    ax_lin.set_xlim(0, 1)
    ax_lin.set_ylim(0, 1.01)
    ax_log.set_ylim(0, 1.01)

    fig.suptitle("LFW (View 2) — ROC curves", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2) Score distributions (genuine vs impostor)
# ---------------------------------------------------------------------------

def plot_score_distributions(
    score_matrix: Dict[str, np.ndarray],
    labels: np.ndarray,
    out_path: Path,
) -> None:
    n = len(score_matrix)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), squeeze=False)

    for ax, (name, scores) in zip(axes[0], score_matrix.items()):
        valid = ~np.isnan(scores)
        s = scores[valid]
        y = labels[valid]
        gen = s[y == 1]
        imp = s[y == 0]
        bins = np.linspace(min(s.min(), -0.2), max(s.max(), 1.0), 50)
        ax.hist(imp, bins=bins, alpha=0.55, label=f"impostor (n={imp.size})",
                color="#d62728", density=True)
        ax.hist(gen, bins=bins, alpha=0.55, label=f"genuine (n={gen.size})",
                color="#1f77b4", density=True)
        # EER threshold
        fpr, tpr, thr = roc_curve(s, y)
        eer, eer_thr = equal_error_rate(fpr, tpr, thr)
        ax.axvline(eer_thr, color="black", linestyle="--", linewidth=1.2,
                   label=f"EER threshold ({eer_thr:.3f})")
        ax.set_title(f"{name}\nEER={eer:.4f}")
        ax.set_xlabel("Cosine similarity")
        ax.set_ylabel("Density")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Score distributions (genuine vs impostor)", fontsize=14,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3) Per-fold accuracy
# ---------------------------------------------------------------------------

def plot_accuracy_per_fold(
    reports: Sequence[VerificationReport], out_path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(reports))
    width = 0.6 / max(len(reports), 1)

    for i, rep in enumerate(reports):
        accs = [fr.accuracy for fr in rep.fold_results]
        thrs = [fr.threshold for fr in rep.fold_results]
        # Boxplot
        bp = ax.boxplot(
            [accs],
            positions=[i],
            widths=0.5,
            patch_artist=True,
            boxprops=dict(facecolor=_color(rep.model), alpha=0.4,
                          edgecolor="black"),
            medianprops=dict(color="black", linewidth=1.5),
        )
        # Fold points
        ax.scatter([i] * len(accs), accs, color=_color(rep.model),
                   edgecolor="black", zorder=3)
        ax.errorbar(
            i, rep.mean_accuracy, yerr=rep.ci95,
            fmt="D", color="black", markersize=6,
            label=f"{rep.model} mean={rep.mean_accuracy:.4f}±{rep.ci95:.4f}",
            capsize=4,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([r.model for r in reports])
    ax.set_ylabel("Per-fold accuracy")
    ax.set_title("LFW View 2 — 10-fold accuracy distribution")
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4) Threshold sweep
# ---------------------------------------------------------------------------

def plot_threshold_sweep(
    score_matrix: Dict[str, np.ndarray],
    labels: np.ndarray,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))

    for name, scores in score_matrix.items():
        valid = ~np.isnan(scores)
        s = scores[valid]
        y = labels[valid].astype(bool)
        thr_grid = np.linspace(-0.2, 1.0, 200)
        accs = []
        for thr in thr_grid:
            preds = s >= thr
            accs.append(float((preds == y).mean()))
        accs = np.array(accs)
        ax.plot(thr_grid, accs, label=name, color=_color(name), linewidth=2)
        best_thr, best_acc = best_accuracy_threshold(s, y.astype(int))
        ax.scatter([best_thr], [best_acc], color=_color(name),
                   edgecolor="black", s=80, zorder=4,
                   label=f"  → best thr={best_thr:.3f}, acc={best_acc:.4f}")

    ax.set_xlabel("Cosine similarity threshold")
    ax.set_ylabel("Accuracy")
    ax.set_title("Threshold sweep (global, single-threshold reference)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower center", fontsize=9, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5) Summary table (PNG)
# ---------------------------------------------------------------------------

def plot_summary_table(
    reports: Sequence[VerificationReport], out_path: Path
) -> None:
    columns = ["Model", "Accuracy ± CI95", "AUC", "EER", "TAR@FAR=1e-3",
               "Failed", "Inference (ms)"]
    rows = []
    for r in reports:
        rows.append([
            r.model,
            f"{r.mean_accuracy*100:.2f}% ± {r.ci95*100:.2f}",
            f"{r.auc:.4f}",
            f"{r.eer*100:.2f}%",
            f"{r.tar_at_far_1e_3*100:.2f}%",
            f"{r.n_failed}",
            f"{r.inference_ms_per_image:.1f}",
        ])

    fig, ax = plt.subplots(figsize=(11, 0.7 + 0.5 * len(rows)))
    ax.axis("off")
    table = ax.table(
        cellText=rows, colLabels=columns,
        cellLoc="center", loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.6)

    # Header color
    for j in range(len(columns)):
        cell = table[0, j]
        cell.set_facecolor("#1f77b4")
        cell.set_text_props(color="white", fontweight="bold")

    # Row coloring
    for i, r in enumerate(reports, 1):
        bg = _color(r.model)
        for j in range(len(columns)):
            table[i, j].set_facecolor(bg + "33")  # #RRGGBBaa = ~20% alpha

    fig.suptitle("LFW View 2 — summary table", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def make_all_figures(
    reports: Sequence[VerificationReport],
    pairs: Sequence[LFWPair],
    score_matrix: Dict[str, np.ndarray],
    labels: np.ndarray,
    out_dir: Path,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_roc_curves(score_matrix, labels, out_dir / "roc_curves.png")
    plot_score_distributions(score_matrix, labels, out_dir / "score_distributions.png")
    plot_accuracy_per_fold(reports, out_dir / "accuracy_per_fold.png")
    plot_threshold_sweep(score_matrix, labels, out_dir / "threshold_sweep.png")
    plot_summary_table(reports, out_dir / "summary_table.png")
