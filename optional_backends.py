"""
optional_backends.py
--------------------
Pluggable local-only detector/segmenter extension interfaces for BJD Touch Studio.

By default, the app uses `SIFTDollBackend` from `doll_registry.py`, which runs
100% offline with zero downloads using the OpenCV already installed locally.

If you later download local open-source weights (NEVER fetched automatically by
this app to guarantee strict offline privacy), you can drop them into
`./models/` and implement/enable one of the optional local backends below:

1. Local Anime Face Cascade (`./models/lbpcascade_animeface.xml`)
   - Classic lightweight Haar/LBP detector that handles anime-style eyes/faces.
2. Local ONNX Object Detector (e.g. YOLOv8/11-ONNX, RT-DETR-ONNX)
   - Works for detecting multiple dolls in complex scenes, paired with local
     DINOv2/CLIP ONNX embeddings to distinguish Doll A vs Doll B.
3. Local Segmentation (e.g. MobileSAM / SAM 2 ONNX)
   - Generates pixel-accurate masks around each BJD so pinching/patting never
     warps the wall, hair stand, or desk behind the doll.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np

MODELS_DIR = Path(__file__).parent / "models"


@dataclass
class DetectionBox:
    doll_id: str
    name: str
    bbox: Tuple[int, int, int, int]  # (x, y, w, h) in frame pixel coordinates
    confidence: float
    color_bgr: Tuple[int, int, int]
    mask: Optional[np.ndarray] = None  # optional uint8 mask matching bbox or full frame


class LocalDetectorBackend:
    """Base interface for 100% offline doll recognition backends."""

    backend_name: str = "Base"

    def is_available(self) -> bool:
        return False

    def detect_dolls(
        self, frame_bgr: np.ndarray, profiles: list
    ) -> List[DetectionBox]:
        raise NotImplementedError


class LocalAnimeCascadeBackend(LocalDetectorBackend):
    """
    Optional local anime face detector using `models/lbpcascade_animeface.xml`.
    Only activates if the user manually places that file in `./models/`.
    """

    backend_name = "Local Anime Face Cascade"

    def __init__(self, xml_path: Optional[Path] = None):
        self.xml_path = xml_path or (MODELS_DIR / "lbpcascade_animeface.xml")
        self._cascade = None
        if self.xml_path.exists():
            import cv2
            cascade = cv2.CascadeClassifier(str(self.xml_path))
            if not cascade.empty():
                self._cascade = cascade

    def is_available(self) -> bool:
        return self._cascade is not None

    def detect_dolls(
        self, frame_bgr: np.ndarray, profiles: list
    ) -> List[DetectionBox]:
        if self._cascade is None:
            return []
        import cv2

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self._cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48)
        )
        results: List[DetectionBox] = []
        for idx, (x, y, w, h) in enumerate(faces):
            results.append(
                DetectionBox(
                    doll_id=f"anime_face_{idx}",
                    name=f"动漫脸 #{idx + 1}",
                    bbox=(int(x), int(y), int(w), int(h)),
                    confidence=0.7,
                    color_bgr=(240, 160, 220),
                )
            )
        return results
