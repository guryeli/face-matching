"""Official protocol and metric utilities for LFW face verification.

Implements the academic-standard "View 2" evaluation protocol:
    - 10 folds (600 pairs each: 300 same + 300 different) = 6000 pairs
    - For each fold the threshold is chosen on the OTHER 9
      folds so that it yields the best accuracy (prevents data leakage).
    - Overall accuracy = mean of the 10 folds ± 95% confidence interval.
    - ROC, AUC, EER, and TAR@FAR are computed globally over all pairs.

Reference:
    Huang, G. B., Mattar, M., Berg, T., & Learned-Miller, E. (2008).
    Labeled Faces in the Wild: A Database for Studying Face Recognition in
    Unconstrained Environments. Tech. Report 07-49, Univ. of Massachusetts.
"""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# LFW pairs.txt parser (official protocol)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LFWPair:
    """A single line from LFW pairs.txt.

    is_same=True means two different images of the same person (genuine).
    is_same=False means images of different people (impostor).
    """
    fold: int
    is_same: bool
    name1: str
    img1: int
    name2: str
    img2: int

    def path1(self, lfw_root: Path) -> Path:
        return lfw_root / self.name1 / f"{self.name1}_{self.img1:04d}.jpg"

    def path2(self, lfw_root: Path) -> Path:
        return lfw_root / self.name2 / f"{self.name2}_{self.img2:04d}.jpg"


def load_lfw_pairs(pairs_file: str | Path) -> Tuple[List[LFWPair], int, int]:
    """Parse the official LFW pairs.txt file.

    Format (View 2, 10 folds):
        First line: <n_folds>\t<n_pairs_per_class_per_fold>
        Then, for each fold:
            <n_pairs> "same" lines (name, idx1, idx2)
            <n_pairs> "different" lines (name1, idx1, name2, idx2)

    Returns:
        (pairs, n_folds, n_pairs_per_class_per_fold)
    """
    pairs_file = Path(pairs_file)
    if not pairs_file.exists():
        raise FileNotFoundError(f"LFW pairs.txt not found: {pairs_file}")

    with pairs_file.open("r", encoding="utf-8") as f:
        header = f.readline().strip().split()
        if len(header) != 2:
            raise ValueError(
                f"Invalid pairs.txt header: {header!r}. Expected: 'n_folds n_pairs'"
            )
        n_folds, n_per_class = int(header[0]), int(header[1])

        pairs: List[LFWPair] = []
        for fold_idx in range(n_folds):
            # same pairs
            for _ in range(n_per_class):
                parts = f.readline().strip().split()
                if len(parts) != 3:
                    raise ValueError(
                        f"Invalid same-pair line (fold {fold_idx}): {parts!r}"
                    )
                name, i1, i2 = parts[0], int(parts[1]), int(parts[2])
                pairs.append(LFWPair(fold_idx, True, name, i1, name, i2))
            # different pairs
            for _ in range(n_per_class):
                parts = f.readline().strip().split()
                if len(parts) != 4:
                    raise ValueError(
                        f"Invalid different-pair line (fold {fold_idx}): {parts!r}"
                    )
                n1, i1, n2, i2 = parts[0], int(parts[1]), parts[2], int(parts[3])
                pairs.append(LFWPair(fold_idx, False, n1, i1, n2, i2))

    return pairs, n_folds, n_per_class


# ---------------------------------------------------------------------------
# Metric calculations (pure NumPy — not tied to sklearn)
# ---------------------------------------------------------------------------

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity for two vectors that are not L2-normalized.

    Range: [-1, 1]; 1 = same direction (identity), -1 = opposite.
    """
    if a is None or b is None:
        return float("nan")
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def best_accuracy_threshold(
    scores: np.ndarray, labels: np.ndarray, n_steps: int = 400
) -> Tuple[float, float]:
    """Find the threshold that maximizes the "scores >= thr" decision rule.

    Returns:
        (best_threshold, best_accuracy)
    """
    if scores.size == 0:
        return 0.0, 0.0
    lo, hi = float(scores.min()), float(scores.max())
    if hi - lo < 1e-9:
        # All scores are identical; the decision threshold does not matter.
        preds = np.ones_like(labels, dtype=bool)
        acc = float((preds == labels.astype(bool)).mean())
        return lo, acc
    thr_grid = np.linspace(lo, hi, n_steps)
    best_thr, best_acc = lo, 0.0
    labels_b = labels.astype(bool)
    for thr in thr_grid:
        preds = scores >= thr
        acc = float((preds == labels_b).mean())
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)
    return best_thr, best_acc


def roc_curve(
    scores: np.ndarray, labels: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the ROC curve by hand (without depending on sklearn).

    Returns:
        fpr, tpr, thresholds (in descending order)
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if scores.size == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([np.inf, -np.inf])

    desc = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[desc]
    y_sorted = labels[desc]

    P = max(int(labels.sum()), 1)
    N = max(int(labels.size - labels.sum()), 1)

    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)

    # Keep a single value at tied scores
    distinct = np.r_[np.where(np.diff(s_sorted))[0], s_sorted.size - 1]
    tps = tps[distinct]
    fps = fps[distinct]
    thr = s_sorted[distinct]

    tpr = np.r_[0.0, tps / P]
    fpr = np.r_[0.0, fps / N]
    thr = np.r_[np.inf, thr]
    return fpr, tpr, thr


def auc_trapezoid(fpr: np.ndarray, tpr: np.ndarray) -> float:
    """Area under the ROC curve (AUC) by the trapezoidal rule."""
    order = np.argsort(fpr)
    fpr = fpr[order]
    tpr = tpr[order]
    return float(np.trapezoid(tpr, fpr))


def equal_error_rate(
    fpr: np.ndarray, tpr: np.ndarray, thr: np.ndarray
) -> Tuple[float, float]:
    """Find the point on the ROC curve (EER) that minimizes |FPR - FNR|.

    FNR = 1 - TPR.
    Returns:
        (eer, threshold_at_eer)
    """
    fnr = 1.0 - tpr
    diff = np.abs(fpr - fnr)
    idx = int(np.argmin(diff))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    return eer, float(thr[idx])


def tar_at_far(
    fpr: np.ndarray, tpr: np.ndarray, thr: np.ndarray, target_far: float
) -> Tuple[float, float]:
    """Return the TAR (TPR) and the threshold at a given target FAR.

    Common in academic reports: TAR@FAR=1e-3, and so on.
    Returns:
        (tar, threshold)
    """
    # Find the highest TAR that satisfies FAR <= target_far.
    mask = fpr <= target_far
    if not np.any(mask):
        return 0.0, float(thr.max())
    idx = int(np.argmax(tpr * mask))
    return float(tpr[idx]), float(thr[idx])


# ---------------------------------------------------------------------------
# View 2 (10-fold cross-validated accuracy)
# ---------------------------------------------------------------------------

@dataclass
class FoldResult:
    fold: int
    threshold: float
    accuracy: float
    n_pairs: int


@dataclass
class VerificationReport:
    """All View 2 results for one model."""
    model: str
    n_pairs: int
    n_failed: int
    fold_results: List[FoldResult]
    mean_accuracy: float
    std_accuracy: float
    ci95: float  # half-width of the 95% confidence interval
    auc: float
    eer: float
    eer_threshold: float
    tar_at_far_1e_1: float
    tar_at_far_1e_2: float
    tar_at_far_1e_3: float
    mean_genuine_score: float
    mean_impostor_score: float
    inference_ms_per_image: float

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["fold_results"] = [asdict(fr) for fr in self.fold_results]
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "VerificationReport":
        """Restore a report object from JSON (for the merge scenario)."""
        fold_results = [
            FoldResult(
                fold=int(fr["fold"]),
                threshold=float(fr["threshold"]),
                accuracy=float(fr["accuracy"]),
                n_pairs=int(fr["n_pairs"]),
            )
            for fr in d.get("fold_results", [])
        ]
        return cls(
            model=str(d["model"]),
            n_pairs=int(d["n_pairs"]),
            n_failed=int(d["n_failed"]),
            fold_results=fold_results,
            mean_accuracy=float(d["mean_accuracy"]),
            std_accuracy=float(d["std_accuracy"]),
            ci95=float(d["ci95"]),
            auc=float(d["auc"]),
            eer=float(d["eer"]),
            eer_threshold=float(d["eer_threshold"]),
            tar_at_far_1e_1=float(d["tar_at_far_1e_1"]),
            tar_at_far_1e_2=float(d["tar_at_far_1e_2"]),
            tar_at_far_1e_3=float(d["tar_at_far_1e_3"]),
            mean_genuine_score=float(d["mean_genuine_score"]),
            mean_impostor_score=float(d["mean_impostor_score"]),
            inference_ms_per_image=float(d["inference_ms_per_image"]),
        )


def view2_evaluation(
    pairs: Sequence[LFWPair],
    scores: np.ndarray,
    valid_mask: np.ndarray,
) -> Tuple[List[FoldResult], float, float, float]:
    """View 2 protocol: for each fold the threshold is chosen on the OTHER 9 folds.

    Args:
        pairs: all pairs (in order)
        scores: similarity score for each pair
        valid_mask: True if the pair can be evaluated (both embeddings were produced)

    Returns:
        (fold_results, mean_acc, std_acc, ci95)
    """
    folds = np.array([p.fold for p in pairs])
    labels = np.array([1 if p.is_same else 0 for p in pairs], dtype=np.int64)

    fold_ids = sorted(set(folds.tolist()))
    fold_results: List[FoldResult] = []

    for f in fold_ids:
        train_mask = (folds != f) & valid_mask
        test_mask = (folds == f) & valid_mask
        if not np.any(train_mask) or not np.any(test_mask):
            continue
        thr, _train_acc = best_accuracy_threshold(
            scores[train_mask], labels[train_mask]
        )
        preds = scores[test_mask] >= thr
        acc = float((preds == labels[test_mask].astype(bool)).mean())
        fold_results.append(
            FoldResult(
                fold=int(f),
                threshold=float(thr),
                accuracy=acc,
                n_pairs=int(test_mask.sum()),
            )
        )

    accs = np.array([fr.accuracy for fr in fold_results])
    mean_acc = float(accs.mean()) if accs.size else 0.0
    std_acc = float(accs.std(ddof=1)) if accs.size > 1 else 0.0
    # 95% CI (t-distribution, ~2.262 for df=9)
    t_crit = 2.262 if accs.size == 10 else 1.96
    ci95 = float(t_crit * std_acc / np.sqrt(max(accs.size, 1)))
    return fold_results, mean_acc, std_acc, ci95


def build_report(
    model: str,
    pairs: Sequence[LFWPair],
    scores: np.ndarray,
    valid_mask: np.ndarray,
    inference_ms_per_image: float,
) -> VerificationReport:
    labels = np.array([1 if p.is_same else 0 for p in pairs], dtype=np.int64)
    s = scores[valid_mask]
    y = labels[valid_mask]

    fold_results, mean_acc, std_acc, ci95 = view2_evaluation(
        pairs, scores, valid_mask
    )
    fpr, tpr, thr = roc_curve(s, y)
    auc = auc_trapezoid(fpr, tpr)
    eer, eer_thr = equal_error_rate(fpr, tpr, thr)
    tar1, _ = tar_at_far(fpr, tpr, thr, 1e-1)
    tar2, _ = tar_at_far(fpr, tpr, thr, 1e-2)
    tar3, _ = tar_at_far(fpr, tpr, thr, 1e-3)

    genuine = s[y == 1]
    impostor = s[y == 0]
    return VerificationReport(
        model=model,
        n_pairs=int(valid_mask.sum()),
        n_failed=int((~valid_mask).sum()),
        fold_results=fold_results,
        mean_accuracy=mean_acc,
        std_accuracy=std_acc,
        ci95=ci95,
        auc=auc,
        eer=eer,
        eer_threshold=eer_thr,
        tar_at_far_1e_1=tar1,
        tar_at_far_1e_2=tar2,
        tar_at_far_1e_3=tar3,
        mean_genuine_score=float(genuine.mean()) if genuine.size else 0.0,
        mean_impostor_score=float(impostor.mean()) if impostor.size else 0.0,
        inference_ms_per_image=float(inference_ms_per_image),
    )


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def save_reports(reports: Iterable[VerificationReport], out_dir: str | Path) -> None:
    """Save all reports as JSON and CSV."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reports = list(reports)

    json_path = out_dir / "lfw_verification_v2.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "schema_version": 2,
                "protocol": "LFW View 2 (10-fold, 6000 pairs)",
                "results": [r.to_dict() for r in reports],
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    csv_path = out_dir / "lfw_verification_v2.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "model", "n_pairs", "n_failed",
            "mean_accuracy", "std_accuracy", "ci95",
            "auc", "eer", "eer_threshold",
            "tar@far=1e-1", "tar@far=1e-2", "tar@far=1e-3",
            "mean_genuine", "mean_impostor",
            "inference_ms_per_image",
        ])
        for r in reports:
            w.writerow([
                r.model, r.n_pairs, r.n_failed,
                f"{r.mean_accuracy:.4f}", f"{r.std_accuracy:.4f}", f"{r.ci95:.4f}",
                f"{r.auc:.4f}", f"{r.eer:.4f}", f"{r.eer_threshold:.4f}",
                f"{r.tar_at_far_1e_1:.4f}", f"{r.tar_at_far_1e_2:.4f}",
                f"{r.tar_at_far_1e_3:.4f}",
                f"{r.mean_genuine_score:.4f}", f"{r.mean_impostor_score:.4f}",
                f"{r.inference_ms_per_image:.2f}",
            ])
