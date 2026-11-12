"""ArcFace face-recognition wrapper (InsightFace `buffalo_l`).

Contract (shared by every recognizer):
    extract_embedding(face_bgr) -> np.ndarray | None
    calculate_similarity(emb1, emb2) -> float (cosine, [-1, 1])
    match_face(crop, original, threshold) -> (is_match: bool, score: float)
"""

from __future__ import annotations

import logging
import sys
from typing import Optional, Tuple

import cv2
import numpy as np
import torch

logger = logging.getLogger("yuzeslestirme.arcface")
if not logger.handlers:
    h = logging.StreamHandler(sys.stderr)
    h.setFormatter(logging.Formatter("[%(name)s] %(levelname)s: %(message)s"))
    logger.addHandler(h)
    logger.setLevel(logging.INFO)


class ArcFaceRecognizer:
    """ArcFace (InsightFace `buffalo_l`) wrapper.

    Notes:
        - The `buffalo_l` pack contains RetinaFace + ArcFace-r100 (glint360k).
        - Apple Silicon has no CoreML/MPS support; ONNX runs on CPU.
    """

    EMBED_DIM = 512
    INPUT_SIZE = 112  # ArcFace standard input

    def __init__(self, model_path: Optional[str] = None,
                 det_size: Tuple[int, int] = (320, 320)) -> None:
        self.model_name = "ArcFace"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.app = None
        self._rec_model = None

        try:
            from insightface.app import FaceAnalysis
        except ImportError as e:
            logger.error(
                "insightface not found (%s). Install: pip install insightface onnxruntime",
                e,
            )
            return

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        # Load only detection + recognition to save RAM.
        # buffalo_l loads 5 modules by default (landmark_3d_68, landmark_2d_106,
        # detection, genderage, recognition) — about 1.5 GB total. Verification
        # only needs det+rec (~600 MB).
        try:
            self.app = FaceAnalysis(
                name="buffalo_l",
                providers=providers,
                allowed_modules=["detection", "recognition"],
            )
            self.app.prepare(
                ctx_id=0 if torch.cuda.is_available() else -1, det_size=det_size
            )
        except TypeError:
            # Older insightface versions have no allowed_modules — fall back.
            logger.warning(
                "insightface does not support allowed_modules; the full buffalo_l pack will be loaded"
            )
            try:
                self.app = FaceAnalysis(name="buffalo_l", providers=providers)
                self.app.prepare(
                    ctx_id=0 if torch.cuda.is_available() else -1, det_size=det_size
                )
            except Exception as e:  # pragma: no cover
                logger.error("ArcFace model could not be loaded: %s", e)
                self.app = None
                return
        except Exception as e:  # pragma: no cover (runtime / model file)
            logger.error("ArcFace model could not be loaded: %s", e)
            self.app = None
            return

        for _, m in self.app.models.items():
            if hasattr(m, "taskname") and m.taskname == "recognition":
                self._rec_model = m
                break
        logger.info("✓ %s model loaded (modules: %s)",
                    self.model_name, list(self.app.models.keys()))

    # ---------------------------- public API ---------------------------- #

    def extract_embedding(self, face_image: np.ndarray) -> Optional[np.ndarray]:
        """Produce a 512-D L2-normalized embedding from a BGR face image.

        Two strategies are tried:
            1) `app.get()` — RetinaFace + Recognition together (full pipeline)
            2) the crop is fed directly to the recognition model (if detect fails)
        """
        if self.app is None:
            return None
        try:
            face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)

            faces = self.app.get(face_rgb)
            if len(faces) > 0:
                emb = np.asarray(faces[0].embedding, dtype=np.float32)
                n = np.linalg.norm(emb)
                return emb / n if n > 1e-9 else None

            if self._rec_model is None:
                return None

            # Full preprocessing (resize + normalize) is done by the recognition
            # model's own blob function.
            blob = cv2.dnn.blobFromImage(
                face_image,
                1.0 / 127.5,
                (self.INPUT_SIZE, self.INPUT_SIZE),
                (127.5, 127.5, 127.5),
                swapRB=True,
            )
            outputs = self._rec_model.session.run(
                self._rec_model.output_names,
                {self._rec_model.input_name: blob},
            )
            emb = np.asarray(outputs[0][0], dtype=np.float32)
            n = np.linalg.norm(emb)
            return emb / n if n > 1e-9 else None
        except Exception as e:
            logger.warning("Embedding could not be extracted: %s", e)
            return None

    @staticmethod
    def calculate_similarity(
        embedding1: Optional[np.ndarray], embedding2: Optional[np.ndarray]
    ) -> float:
        """Cosine similarity (dot product of L2-normalized embeddings)."""
        if embedding1 is None or embedding2 is None:
            return 0.0
        a = np.asarray(embedding1, dtype=np.float64).ravel()
        b = np.asarray(embedding2, dtype=np.float64).ravel()
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-12 or nb < 1e-12:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    def match_face(
        self,
        crop_image: np.ndarray,
        original_image: np.ndarray,
        threshold: float = 0.5,
    ) -> Tuple[bool, float]:
        """Compare similarity between two images against a threshold."""
        e1 = self.extract_embedding(crop_image)
        e2 = self.extract_embedding(original_image)
        if e1 is None or e2 is None:
            return False, 0.0
        s = self.calculate_similarity(e1, e2)
        return s >= threshold, s


if __name__ == "__main__":  # pragma: no cover
    rec = ArcFaceRecognizer()
    if rec.app is not None:
        dummy = np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8)
        emb = rec.extract_embedding(dummy)
        if emb is not None:
            print(f"Embedding shape: {emb.shape}")
