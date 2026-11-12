"""FaceNet (Inception-ResNet-V1, `keras-facenet`) wrapper.

Contract: same as ArcFace.py (extract_embedding / calculate_similarity / match_face).

Important note (academic/ethical):
    The previous version assigned
    `ssl._create_default_https_context = _create_unverified_context`.
    That disables certificate verification for the **entire Python process**
    and leaves it open to MITM attacks. That behavior has been removed.

    If you get an SSL error while downloading the model for the first time:

        # Correct path on macOS:
        /Applications/Python\\ 3.13/Install\\ Certificates.command

    or run `pip install --upgrade certifi`.
"""

from __future__ import annotations

import logging
import sys
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("yuzeslestirme.facenet")
if not logger.handlers:
    h = logging.StreamHandler(sys.stderr)
    h.setFormatter(logging.Formatter("[%(name)s] %(levelname)s: %(message)s"))
    logger.addHandler(h)
    logger.setLevel(logging.INFO)


class FaceNetRecognizer:
    """FaceNet (Inception-ResNet-V1, MS-Celeb-1M) wrapper.

    The keras-facenet package downloads the model on the first call; a
    `keras_facenet.FaceNet` object produces a 128-D unnormalized embedding
    on a 160×160 RGB input.
    """

    EMBED_DIM = 128
    INPUT_SIZE = 160

    def __init__(self, model_path: Optional[str] = None) -> None:
        self.model_name = "FaceNet"
        self.model = None
        try:
            from keras_facenet import FaceNet as KerasFaceNet
        except ImportError as e:
            logger.error(
                "keras-facenet not found (%s). Install: pip install keras-facenet tensorflow",
                e,
            )
            return
        try:
            self.model = KerasFaceNet()
            logger.info("✓ %s model loaded", self.model_name)
        except Exception as e:  # pragma: no cover
            logger.error("FaceNet model could not be loaded: %s", e)
            self.model = None

    # ---------------------------- public API ---------------------------- #

    def extract_embedding(self, face_image: np.ndarray) -> Optional[np.ndarray]:
        if self.model is None:
            return None
        try:
            face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
            face_resized = cv2.resize(
                face_rgb, (self.INPUT_SIZE, self.INPUT_SIZE), interpolation=cv2.INTER_AREA
            )
            batch = np.expand_dims(face_resized, axis=0)
            emb = self.model.embeddings(batch)[0]
            n = np.linalg.norm(emb)
            return (emb / n).astype(np.float32) if n > 1e-9 else None
        except Exception as e:
            logger.warning("Embedding could not be extracted: %s", e)
            return None

    @staticmethod
    def calculate_similarity(
        embedding1: Optional[np.ndarray], embedding2: Optional[np.ndarray]
    ) -> float:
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
        e1 = self.extract_embedding(crop_image)
        e2 = self.extract_embedding(original_image)
        if e1 is None or e2 is None:
            return False, 0.0
        s = self.calculate_similarity(e1, e2)
        return s >= threshold, s


if __name__ == "__main__":  # pragma: no cover
    rec = FaceNetRecognizer()
    if rec.model is not None:
        dummy = np.random.randint(0, 255, (160, 160, 3), dtype=np.uint8)
        emb = rec.extract_embedding(dummy)
        if emb is not None:
            print(f"Embedding shape: {emb.shape}")
