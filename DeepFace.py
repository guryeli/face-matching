"""Recognizer wrapping the VGG-Face backbone of the DeepFace library.

Contract: same as ArcFace.py.

Naming note (academic honesty):
    The class name `FaceTransformerRecognizer` and the file name `DeepFace.py`
    are kept for historical reasons. `model_name`, however, always shows the
    backbone's real name ("DeepFace[VGG-Face]"); that name should be used in
    reports. "DeepFace" here is a library name, not a model.

The backbone can be selected from the CLI:
    DeepFace_VGGFace, DeepFace_Facenet, DeepFace_ArcFace, ...
"""

from __future__ import annotations

import logging
import sys
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("yuzeslestirme.deepface")
if not logger.handlers:
    h = logging.StreamHandler(sys.stderr)
    h.setFormatter(logging.Formatter("[%(name)s] %(levelname)s: %(message)s"))
    logger.addHandler(h)
    logger.setLevel(logging.INFO)


# DeepFace backbone -> input size
_BACKBONE_INPUT_SIZE = {
    "VGG-Face": 224,
    "Facenet": 160,
    "Facenet512": 160,
    "ArcFace": 112,
    "DeepFace": 152,
    "DeepID": 47,
    "OpenFace": 96,
    "Dlib": 150,
    "SFace": 112,
}


class FaceTransformerRecognizer:
    """Produces a face embedding with the backbone selected through the DeepFace library."""

    def __init__(self, model_path: Optional[str] = None,
                 backbone: str = "VGG-Face") -> None:
        self.model_backend = backbone
        self.model_name = f"DeepFace[{backbone}]"
        self.deepface = None
        try:
            from deepface import DeepFace
        except ImportError as e:
            logger.error(
                "deepface not found (%s). Install: pip install deepface", e
            )
            return
        self.deepface = DeepFace
        logger.info("✓ %s loaded", self.model_name)

    # ---------------------------- public API ---------------------------- #

    def extract_embedding(self, face_image: np.ndarray) -> Optional[np.ndarray]:
        if self.deepface is None:
            return None
        try:
            face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
            objs = self.deepface.represent(
                img_path=face_rgb,
                model_name=self.model_backend,
                enforce_detection=False,
                detector_backend="skip",
            )
            if not objs:
                return None
            emb = np.asarray(objs[0]["embedding"], dtype=np.float32)
            n = np.linalg.norm(emb)
            return emb / n if n > 1e-9 else None
        except Exception as e:
            logger.warning("Embedding could not be extracted (%s): %s", self.model_name, e)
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
    rec = FaceTransformerRecognizer()
    if rec.deepface is not None:
        dummy = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        emb = rec.extract_embedding(dummy)
        if emb is not None:
            print(f"Embedding shape: {emb.shape}")
