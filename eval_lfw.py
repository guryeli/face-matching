"""Face verification benchmark with the official LFW pairs.txt protocol.

Usage:
    # All models, all 6000 pairs (10-fold cross val):
    python eval_lfw.py --pairs pairs.txt --lfw lfw-deepfunneled

    # Quick test (only the first 2 folds = 1200 pairs):
    python eval_lfw.py --folds 2 --models arcface,facenet

    # Single model:
    python eval_lfw.py --models arcface

Outputs:
    lfw_results/
      ├── lfw_verification_v2.json   (raw metrics)
      ├── lfw_verification_v2.csv    (table)
      ├── embeddings_<model>.npz     (cache; reused on later runs)
    figures/
      ├── roc_curves.png             (all 3 models together)
      ├── score_distributions.png    (genuine vs impostor histogram)
      ├── accuracy_per_fold.png      (10-fold distribution)
      ├── threshold_sweep.png        (accuracy vs cosine threshold)
      └── summary_table.png          (PNG table)

Reproducability:
    The --seed flag fixes all randomness.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from utils.aligner import aligned_face  # noqa: E402
from utils.face_metrics import (  # noqa: E402
    LFWPair,
    VerificationReport,
    build_report,
    cosine_similarity,
    load_lfw_pairs,
    save_reports,
)


logger = logging.getLogger("eval_lfw")
logger.setLevel(logging.INFO)
if not logger.handlers:
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(h)


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

_MODEL_REGISTRY: Dict[str, Tuple[str, str, int]] = {
    # alias: (module, class_name, model input size)
    "arcface": ("ArcFace", "ArcFaceRecognizer", 112),
    "facenet": ("FaceNet", "FaceNetRecognizer", 160),
    "deepface": ("DeepFace", "FaceTransformerRecognizer", 224),
}


def load_recognizer(alias: str):
    """Load the recognizer class by alias (lazy import)."""
    if alias not in _MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {alias!r}. "
                         f"Options: {list(_MODEL_REGISTRY)}")
    mod_name, cls_name, _ = _MODEL_REGISTRY[alias]
    module = importlib.import_module(mod_name)
    return getattr(module, cls_name)()


def model_input_size(alias: str) -> int:
    return _MODEL_REGISTRY[alias][2]


# ---------------------------------------------------------------------------
# Embedding pipeline (cached)
# ---------------------------------------------------------------------------

def _unique_image_paths(pairs: Sequence[LFWPair], lfw_root: Path) -> List[Path]:
    seen = set()
    out: List[Path] = []
    for p in pairs:
        for path in (p.path1(lfw_root), p.path2(lfw_root)):
            key = str(path)
            if key not in seen:
                seen.add(key)
                out.append(path)
    return out


def _save_cache(cache_path: Path, embeddings: Dict[str, np.ndarray]) -> None:
    """Write the embedding dictionary to a .npz file (atomic: .tmp.npz first, then rename).

    Note: np.savez_compressed appends .npz automatically if the filename
    does not end in .npz. That is why tmp_path is given as .tmp.npz;
    otherwise the rename would be wrong.
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    keys = np.array(list(embeddings.keys()))
    good_dim = next((v.size for v in embeddings.values() if v.size > 1), 0)
    if good_dim == 0:
        return
    mat = np.zeros((len(keys), good_dim), dtype=np.float32)
    for i, k in enumerate(keys):
        v = embeddings[k]
        mat[i] = v if v.size == good_dim else np.nan
    tmp_path = cache_path.parent / (cache_path.stem + ".tmp.npz")
    np.savez_compressed(str(tmp_path), keys=keys, vecs=mat)
    tmp_path.replace(cache_path)


def compute_embeddings(
    recognizer,
    image_paths: Sequence[Path],
    out_size: int,
    cache_path: Optional[Path] = None,
    progress_every: int = 100,
    checkpoint_every: int = 500,
) -> Tuple[Dict[str, np.ndarray], float]:
    """Compute embeddings for every unique image.

    Reused if a cache exists and contains the same paths.
    An atomic cache write is made every `checkpoint_every` newly computed
    embeddings, so progress is not lost on OOM/kill.

    Returns:
        (path_str -> embedding | NaN-vector) dict, mean inference (ms)
    """
    cached: Dict[str, np.ndarray] = {}
    if cache_path and cache_path.exists():
        try:
            data = np.load(cache_path, allow_pickle=False)
            keys = data["keys"].astype(str)
            vecs = data["vecs"]
            for k, v in zip(keys, vecs):
                cached[str(k)] = v
            logger.info("Cache loaded: %s (%d embeddings)", cache_path, len(cached))
        except Exception as e:
            logger.warning("Cache could not be read (%s): %s", cache_path, e)

    embeddings: Dict[str, np.ndarray] = {}
    times: List[float] = []
    n_total = len(image_paths)
    n_new = 0  # how many real computations were done in this run
    for i, path in enumerate(image_paths, 1):
        key = str(path)
        if key in cached:
            embeddings[key] = cached[key]
            continue
        try:
            face = aligned_face(path, out_size=out_size)
        except Exception as e:
            logger.warning("Image skipped (%s): %s", path, e)
            embeddings[key] = np.full(1, np.nan, dtype=np.float32)
            continue

        t0 = time.perf_counter()
        emb = recognizer.extract_embedding(face)
        elapsed = (time.perf_counter() - t0) * 1000.0
        times.append(elapsed)
        embeddings[key] = emb if emb is not None else np.full(1, np.nan, dtype=np.float32)
        n_new += 1

        if i % progress_every == 0 or i == n_total:
            success = sum(1 for v in embeddings.values() if v.size > 1)
            logger.info("  %d/%d embeddings computed (successful=%d)",
                        i, n_total, success)

        # Periodic atomic checkpoint — protection against OOM/kill
        if cache_path is not None and n_new > 0 and n_new % checkpoint_every == 0:
            try:
                _save_cache(cache_path, embeddings)
                logger.info("  [checkpoint] cache written (%d embeddings)",
                            len(embeddings))
            except Exception as e:
                logger.warning("  [checkpoint] could not be written: %s", e)

    if cache_path is not None:
        try:
            _save_cache(cache_path, embeddings)
            logger.info("Cache written: %s (%d embeddings)", cache_path, len(embeddings))
        except Exception as e:
            logger.warning("Final cache write failed: %s", e)

    mean_ms = float(np.mean(times)) if times else 0.0
    return embeddings, mean_ms


def score_pairs(
    pairs: Sequence[LFWPair],
    embeddings: Dict[str, np.ndarray],
    lfw_root: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute cosine similarity for each pair.

    Returns:
        (scores, valid_mask) — valid_mask=False when extraction failed
    """
    scores = np.zeros(len(pairs), dtype=np.float64)
    valid = np.zeros(len(pairs), dtype=bool)
    for i, p in enumerate(pairs):
        e1 = embeddings.get(str(p.path1(lfw_root)))
        e2 = embeddings.get(str(p.path2(lfw_root)))
        if e1 is None or e2 is None or e1.size <= 1 or e2.size <= 1:
            scores[i] = 0.0
            valid[i] = False
            continue
        if np.any(np.isnan(e1)) or np.any(np.isnan(e2)):
            scores[i] = 0.0
            valid[i] = False
            continue
        scores[i] = cosine_similarity(e1, e2)
        valid[i] = True
    return scores, valid


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="LFW face verification benchmark (official pairs.txt protocol)."
    )
    p.add_argument("--lfw", type=str, default=str(PROJECT_ROOT / "lfw-deepfunneled"),
                   help="LFW image directory (one subdirectory per person).")
    p.add_argument("--pairs", type=str, default=str(PROJECT_ROOT / "pairs.txt"),
                   help="Path to the official LFW pairs.txt.")
    p.add_argument("--models", type=str, default="arcface,facenet,deepface",
                   help="Models to compare (comma-separated).")
    p.add_argument("--folds", type=int, default=10,
                   help="Only the first N folds (default 10 = full protocol).")
    p.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "lfw_results"),
                   help="Results directory.")
    p.add_argument("--cache-dir", type=str, default=str(PROJECT_ROOT / "lfw_results"),
                   help="Embedding cache directory.")
    p.add_argument("--no-cache", action="store_true",
                   help="Disable reading and writing the embedding cache.")
    p.add_argument("--seed", type=int, default=42,
                   help="Global seed for randomness.")
    p.add_argument("--quiet-tf", action="store_true",
                   help="Silence TensorFlow warnings.")
    p.add_argument("--make-figures", action="store_true",
                   help="Generate figures at the end of the run (matplotlib required).")
    return p.parse_args()


def _preserve_previous_inference_ms(
    reports: List[VerificationReport], out_dir: Path
) -> None:
    """On a full cache hit, inference_ms is 0; restore the value from the previous JSON.

    Typical use: the first run measures the real speed and writes it to JSON.
    Later figure-only runs are kept from resetting that value.
    """
    json_path = Path(out_dir) / "lfw_verification_v2.json"
    if not json_path.exists():
        return
    try:
        with json_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        logger.warning("Previous JSON could not be read (%s); inference_ms preservation skipped.", e)
        return
    prev = {r["model"]: r.get("inference_ms_per_image", 0.0)
            for r in data.get("results", [])}
    for rep in reports:
        if rep.inference_ms_per_image <= 1e-6 and rep.model in prev and prev[rep.model] > 0:
            rep.inference_ms_per_image = float(prev[rep.model])


def _merge_with_previous_reports(
    reports: List[VerificationReport], out_dir: Path
) -> List[VerificationReport]:
    """Merge while keeping the other models' reports from the previous JSON.

    So that single-model runs do not wipe the whole report each time.
    Models from this run override the previous reports.
    """
    json_path = Path(out_dir) / "lfw_verification_v2.json"
    if not json_path.exists():
        return reports
    try:
        with json_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        logger.warning("Previous JSON could not be read (%s); merge skipped.", e)
        return reports

    current_models = {r.model for r in reports}
    merged = list(reports)
    kept = 0
    for r in data.get("results", []):
        model = r.get("model")
        if model and model not in current_models:
            try:
                merged.append(VerificationReport.from_dict(r))
                kept += 1
            except Exception as e:
                logger.warning("Previous %s report could not be loaded: %s", model, e)
    if kept:
        logger.info("Kept %d additional model(s) from the previous report (%s)",
                    kept,
                    ", ".join(sorted(m for m in
                                     {r["model"] for r in data.get("results", [])}
                                     - current_models)))
    return merged


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def main() -> int:
    args = parse_args()

    if args.quiet_tf:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

    set_global_seed(args.seed)

    lfw_root = Path(args.lfw).resolve()
    pairs_file = Path(args.pairs).resolve()
    out_dir = Path(args.out_dir).resolve()
    cache_dir = Path(args.cache_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not lfw_root.exists():
        logger.error("LFW directory not found: %s", lfw_root)
        return 2
    if not pairs_file.exists():
        logger.error("pairs.txt not found: %s", pairs_file)
        return 2

    all_pairs, n_folds_total, n_per_class = load_lfw_pairs(pairs_file)
    logger.info("Loaded: %d pairs, %d folds, %d same/diff per class",
                len(all_pairs), n_folds_total, n_per_class)

    if args.folds < n_folds_total:
        all_pairs = [p for p in all_pairs if p.fold < args.folds]
        logger.info("Fold filter: first %d folds = %d pairs",
                    args.folds, len(all_pairs))

    requested = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    bad = [m for m in requested if m not in _MODEL_REGISTRY]
    if bad:
        logger.error("Unknown models: %s. Supported: %s",
                     bad, list(_MODEL_REGISTRY))
        return 2

    unique_paths = _unique_image_paths(all_pairs, lfw_root)
    logger.info("Unique images: %d", len(unique_paths))

    reports: List[VerificationReport] = []
    score_matrix: Dict[str, np.ndarray] = {}
    label_arr = np.array([1 if p.is_same else 0 for p in all_pairs], dtype=np.int64)

    for alias in requested:
        logger.info("=" * 70)
        logger.info("Model: %s", alias)
        logger.info("=" * 70)
        recognizer = load_recognizer(alias)
        if not getattr(recognizer, "model", None) and not getattr(recognizer, "app", None) \
                and not getattr(recognizer, "deepface", None):
            logger.error("Model could not be loaded, skipping: %s", alias)
            continue

        cache_path = None if args.no_cache else cache_dir / f"embeddings_{alias}.npz"
        emb_dict, mean_ms = compute_embeddings(
            recognizer,
            unique_paths,
            out_size=model_input_size(alias),
            cache_path=cache_path,
        )
        scores, valid = score_pairs(all_pairs, emb_dict, lfw_root)
        score_matrix[alias] = scores

        rep = build_report(
            model=alias,
            pairs=all_pairs,
            scores=scores,
            valid_mask=valid,
            inference_ms_per_image=mean_ms,
        )
        reports.append(rep)
        logger.info(
            "%s: acc=%.4f ± %.4f (CI95) | AUC=%.4f | EER=%.4f | "
            "TAR@FAR=1e-3=%.4f | inference=%.1fms",
            alias, rep.mean_accuracy, rep.ci95, rep.auc, rep.eer,
            rep.tar_at_far_1e_3, rep.inference_ms_per_image,
        )

        # Free memory: clear ONNX/TF state before the next model is loaded.
        # Lowers the OOM risk on Apple Silicon with 16 GB of RAM.
        try:
            del recognizer
        except Exception:
            pass
        try:
            del emb_dict
        except Exception:
            pass
        gc.collect()
        try:
            import torch
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass

    # If inference_ms could not be measured because of a cache hit, keep it from the previous report.
    _preserve_previous_inference_ms(reports, out_dir)

    # Merge so single-model runs do not lose the previous models' reports.
    reports = _merge_with_previous_reports(reports, out_dir)

    save_reports(reports, out_dir)
    logger.info("Report saved: %s", out_dir)

    if args.make_figures:
        try:
            from eval_figures import make_all_figures  # local module
            make_all_figures(
                reports=reports,
                pairs=all_pairs,
                score_matrix=score_matrix,
                labels=label_arr,
                out_dir=PROJECT_ROOT / "figures",
            )
            logger.info("Figures generated: %s", PROJECT_ROOT / "figures")
        except Exception as e:  # pragma: no cover
            logger.error("Figure generation failed: %s", e)

    return 0


if __name__ == "__main__":
    sys.exit(main())
