"""
humanoid_engine.py
------------------
100% offline local AI humanoid recognition engine (GPU-accelerated on RTX 3060).

Combines three complementary local models (stored strictly inside `./models/`):
1. YOLO11-seg  : Auto-detects multiple humanoid figures + pixel-accurate body masks
2. YOLO11-pose : Extracts 17 anatomical keypoints (eyes/ears/nose/shoulders/etc.)
3. Anime Face  : YOLOv8 anime face detector (optional local weight) + LBP anime
                 cascade fallback, crucial for stylized BJD close-ups and eyes

All inference runs strictly offline on local hardware (CUDA if available, CPU
fallback otherwise). Zero frames or features ever leave this machine.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from doll_registry import DollProfile, DollRegistry, compute_hsv_hist
from optional_backends import DetectionBox

APP_DIR = Path(__file__).parent
MODELS_DIR = APP_DIR / "models"
CACHE_DIR = APP_DIR / ".cache"

# Keep all PyTorch / Ultralytics caches off C: drive
os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(CACHE_DIR / "ultralytics"))
os.environ.setdefault("ULTRALYTICS_TELEMETRY", "False")

# COCO 17 keypoint skeleton edges for visualization
COCO_SKELETON_EDGES: List[Tuple[int, int]] = [
    (0, 1), (0, 2), (1, 3), (2, 4),        # face
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # arms
    (5, 11), (6, 12), (11, 12),            # torso
    (11, 13), (13, 15), (12, 14), (14, 16),  # legs
]

AUTO_PALETTE_BGR: List[Tuple[int, int, int]] = [
    (215, 155, 255),  # lavender pink
    (255, 195, 125),  # sky blue
    (155, 232, 180),  # mint
    (145, 198, 255),  # peach
    (245, 165, 225),  # lilac
    (130, 228, 248),  # lemon
]


@dataclass
class HumanoidDetection:
    """Rich structured result for a single detected humanoid / BJD figure."""

    track_id: int
    doll_id: str                # matched profile doll_id, or f"auto_{track_id}"
    name: str                   # bound doll name, or f"人形 #{track_id}"
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    confidence: float
    color_bgr: Tuple[int, int, int]
    source: str                 # "pose+seg" | "seg" | "pose" | "anime_face"
    # Pixel mask cropped to bbox (uint8, 0..255), same size (h, w) as bbox
    crop_mask: Optional[np.ndarray] = None
    # COCO 17 keypoints: shape (17, 3) -> (x, y, conf) in frame coordinates
    keypoints: Optional[np.ndarray] = None
    # Anime face bbox in frame coordinates if detected
    anime_face_bbox: Optional[Tuple[int, int, int, int]] = None
    # Derived semantic interaction zones in frame coordinates
    head_bbox: Optional[Tuple[int, int, int, int]] = None
    cheeks: List[Tuple[float, float, float]] = field(default_factory=list)  # (cx, cy, r)
    shoulder_bbox: Optional[Tuple[int, int, int, int]] = None

    def to_detection_box(self) -> DetectionBox:
        return DetectionBox(
            doll_id=self.doll_id,
            name=self.name,
            bbox=self.bbox,
            confidence=self.confidence,
            color_bgr=self.color_bgr,
            mask=self.crop_mask,
        )


def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    union = float(aw * ah + bw * bh - inter)
    return inter / max(1.0, union)


def _center_inside(inner: Tuple[int, int, int, int], outer: Tuple[int, int, int, int]) -> bool:
    ix, iy, iw, ih = inner
    cx = ix + iw * 0.5
    cy = iy + ih * 0.5
    ox, oy, ow, oh = outer
    return (ox <= cx <= ox + ow) and (oy <= cy <= oy + oh)


def _clamp_box(box: Tuple[float, float, float, float], fw: int, fh: int) -> Tuple[int, int, int, int]:
    x1 = max(0, min(fw - 1, int(round(box[0]))))
    y1 = max(0, min(fh - 1, int(round(box[1]))))
    x2 = max(x1 + 1, min(fw, int(round(box[0] + box[2]))))
    y2 = max(y1 + 1, min(fh, int(round(box[1] + box[3]))))
    return (x1, y1, x2 - x1, y2 - y1)


def derive_semantic_zones(
    bbox: Tuple[int, int, int, int],
    keypoints: Optional[np.ndarray],
    anime_face_bbox: Optional[Tuple[int, int, int, int]],
    fw: int,
    fh: int,
) -> Tuple[Tuple[int, int, int, int], List[Tuple[float, float, float]], Optional[Tuple[int, int, int, int]]]:
    """
    Compute anatomical head/pat zone, left/right cheek blush centers, and
    shoulder zone from pose keypoints and/or anime face detections.
    """
    bx, by, bw, bh = bbox
    head_bbox: Optional[Tuple[int, int, int, int]] = None
    cheeks: List[Tuple[float, float, float]] = []
    shoulder_bbox: Optional[Tuple[int, int, int, int]] = None

    # 1. Shoulder zone from keypoints (5=L shoulder, 6=R shoulder)
    if keypoints is not None and keypoints.shape == (17, 3):
        ls, rs = keypoints[5], keypoints[6]
        if ls[2] > 0.30 and rs[2] > 0.30:
            sx1 = min(ls[0], rs[0]) - abs(rs[0] - ls[0]) * 0.20
            sx2 = max(ls[0], rs[0]) + abs(rs[0] - ls[0]) * 0.20
            sy_mid = (ls[1] + rs[1]) * 0.5
            sh_h = max(24.0, abs(rs[0] - ls[0]) * 0.42)
            shoulder_bbox = _clamp_box((sx1, sy_mid - sh_h * 0.35, sx2 - sx1, sh_h), fw, fh)

    # 2. Prefer anime face box for BJD facial features (more accurate on big anime eyes!)
    if anime_face_bbox is not None:
        fx, fy, fw_b, fh_b = anime_face_bbox
        # Extend headpat zone comfortably upward to cover wig/crown/ears
        head_bbox = _clamp_box((fx - fw_b * 0.20, fy - fh_b * 0.55, fw_b * 1.40, fh_b * 1.25), fw, fh)
        cheeks = [
            (fx + fw_b * 0.24, fy + fh_b * 0.68, max(10.0, fw_b * 0.17)),
            (fx + fw_b * 0.76, fy + fh_b * 0.68, max(10.0, fw_b * 0.17)),
        ]
        return head_bbox, cheeks, shoulder_bbox

    # 3. Otherwise derive head & cheeks from YOLO11-pose facial keypoints (0..4)
    if keypoints is not None and keypoints.shape == (17, 3):
        face_kps = [keypoints[i] for i in range(5) if keypoints[i, 2] > 0.28]
        if len(face_kps) >= 2:
            arr = np.array(face_kps, dtype=np.float32)
            cx = float(arr[:, 0].mean())
            cy = float(arr[:, 1].mean())
            # Estimate face span from ear/eye distance or shoulder width
            span_x = float(arr[:, 0].max() - arr[:, 0].min())
            if shoulder_bbox is not None:
                span = max(span_x * 1.35, shoulder_bbox[2] * 0.48)
            else:
                span = max(span_x * 1.6, bw * 0.42)
            span = max(36.0, min(bw * 0.95, span))
            head_bbox = _clamp_box((cx - span * 0.62, cy - span * 0.85, span * 1.24, span * 1.20), fw, fh)

            # Cheek positions slightly below eyes/nose
            nose = keypoints[0]
            l_eye, r_eye = keypoints[1], keypoints[2]
            if l_eye[2] > 0.28 and r_eye[2] > 0.28:
                eye_dx = abs(r_eye[0] - l_eye[0])
                eye_mid_y = (l_eye[1] + r_eye[1]) * 0.5
                cheek_y = eye_mid_y + max(10.0, eye_dx * 0.72)
                cheek_off = max(12.0, eye_dx * 0.68)
                cheek_r = max(10.0, eye_dx * 0.44)
                cheeks = [(cx - cheek_off, cheek_y, cheek_r), (cx + cheek_off, cheek_y, cheek_r)]
            else:
                ny = float(nose[1]) if nose[2] > 0.28 else cy
                cheeks = [
                    (cx - span * 0.26, ny + span * 0.14, max(10.0, span * 0.15)),
                    (cx + span * 0.26, ny + span * 0.14, max(10.0, span * 0.15)),
                ]
            return head_bbox, cheeks, shoulder_bbox

    # 4. Graceful geometric fallback from bounding box
    head_bbox = _clamp_box((bx + bw * 0.14, by, bw * 0.72, bh * 0.36), fw, fh)
    hx, hy, hw, hh = head_bbox
    cheeks = [
        (hx + hw * 0.32, hy + hh * 0.66, max(10.0, min(hw, hh) * 0.16)),
        (hx + hw * 0.68, hy + hh * 0.66, max(10.0, min(hw, hh) * 0.16)),
    ]
    return head_bbox, cheeks, shoulder_bbox


@dataclass
class _TrackState:
    track_id: int
    bbox: Tuple[float, float, float, float]
    keypoints: Optional[np.ndarray]
    last_seen: float
    matched_doll_id: Optional[str] = None


class HumanoidAIEngine:
    """
    GPU-accelerated local humanoid detector combining YOLO11-seg, YOLO11-pose,
    and an anime-face detector fallback, with smooth multi-doll tracking and
    masked appearance identity binding.
    """

    def __init__(self, registry: DollRegistry, model_dir: Path = MODELS_DIR):
        self.registry = registry
        self.model_dir = model_dir
        self.device_label = "正在初始化..."
        self.use_cuda = False
        self.use_half = False
        self.available = False
        self.last_inference_ms = 0.0

        self.conf_threshold = 0.28
        self.enable_seg = True
        self.enable_pose = True
        self.enable_anime_face = True

        self._seg_model = None
        self._pose_model = None
        self._anime_yolo = None
        self._anime_cascade = None
        self._sift = cv2.SIFT_create(nfeatures=500)
        self._matcher = cv2.BFMatcher(cv2.NORM_L2)
        self._profile_sig_cache: Dict[str, tuple] = {}
        self._profile_feat_cache: Dict[str, tuple] = {}

        self._tracks: Dict[int, _TrackState] = {}
        self._next_track_id = 1
        self._init_models()

    def _find_weight(self, candidates: List[str]) -> Optional[Path]:
        for name in candidates:
            p = self.model_dir / name
            if p.exists() and p.stat().st_size > 10_000:
                return p
        return None

    def _init_models(self) -> None:
        try:
            import torch
            from ultralytics import YOLO

            self.use_cuda = bool(torch.cuda.is_available())
            if self.use_cuda:
                gpu_name = torch.cuda.get_device_name(0)
                self.device_label = f"CUDA · {gpu_name}"
                self.use_half = True
            else:
                self.device_label = "CPU 本地推理"
                self.use_half = False

            seg_path = self._find_weight(["yolo11s-seg.pt", "yolo11n-seg.pt", "yolov8s-seg.pt", "yolov8n-seg.pt"])
            pose_path = self._find_weight(["yolo11s-pose.pt", "yolo11n-pose.pt", "yolov8s-pose.pt", "yolov8n-pose.pt"])
            anime_path = self._find_weight(["anime_face_yolov8.pt", "yolov8x6_animeface.pt", "yolov8n_animeface.pt"])

            loaded = []
            if seg_path is not None:
                self._seg_model = YOLO(str(seg_path))
                loaded.append(seg_path.stem)
            if pose_path is not None:
                self._pose_model = YOLO(str(pose_path))
                loaded.append(pose_path.stem)
            if anime_path is not None:
                self._anime_yolo = YOLO(str(anime_path))
                loaded.append("anime_face")

            self.available = (self._seg_model is not None) or (self._pose_model is not None)
            if loaded:
                self.device_label = f"{self.device_label} ({', '.join(loaded)})"
        except Exception as exc:
            self.available = False
            self.device_label = f"AI 未加载 ({type(exc).__name__})"

        # Lightweight LBP anime face cascade (always available if XML is present)
        xml_path = self.model_dir / "lbpcascade_animeface.xml"
        if xml_path.exists():
            cas = cv2.CascadeClassifier(str(xml_path))
            if not cas.empty():
                self._anime_cascade = cas

    def has_anime_face_model(self) -> bool:
        return (self._anime_yolo is not None) or (self._anime_cascade is not None)

    def invalidate_profile_cache(self, doll_id: Optional[str] = None) -> None:
        if doll_id is None:
            self._profile_sig_cache.clear()
            self._profile_feat_cache.clear()
        else:
            self._profile_sig_cache.pop(doll_id, None)
            self._profile_feat_cache.pop(doll_id, None)

    def _get_profile_features(self, prof: DollProfile):
        ref = self.registry.get_ref_image(prof)
        if ref is None or ref.size == 0:
            return None
        sig = (prof.created_at, ref.shape[1], ref.shape[0], prof.has_mask)
        if self._profile_sig_cache.get(prof.doll_id) == sig and prof.doll_id in self._profile_feat_cache:
            return self._profile_feat_cache[prof.doll_id]

        mask = self.registry.get_mask_image(prof)
        kp_mask = None
        if mask is not None and mask.shape[:2] == ref.shape[:2]:
            kp_mask = (mask > 60).astype(np.uint8) * 255
        gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
        kp, des = self._sift.detectAndCompute(gray, kp_mask)
        hist = compute_hsv_hist(ref, kp_mask)
        feat = (hist, kp, des)
        self._profile_sig_cache[prof.doll_id] = sig
        self._profile_feat_cache[prof.doll_id] = feat
        return feat

    def _match_profile_identity(
        self,
        frame_bgr: np.ndarray,
        bbox: Tuple[int, int, int, int],
        crop_mask: Optional[np.ndarray],
        profiles: List[DollProfile],
        already_used: set,
    ) -> Optional[DollProfile]:
        if not profiles:
            return None
        x, y, w, h = bbox
        crop = frame_bgr[y : y + h, x : x + w]
        if crop.size == 0:
            return None
        m = None
        if crop_mask is not None and crop_mask.shape[:2] == crop.shape[:2]:
            m = (crop_mask > 60).astype(np.uint8) * 255
        cand_hist = compute_hsv_hist(crop, m)
        cand_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        _, cand_des = self._sift.detectAndCompute(cand_gray, m)

        best_prof = None
        best_score = 0.42
        for prof in profiles:
            if prof.doll_id in already_used:
                continue
            feat = self._get_profile_features(prof)
            if feat is None:
                continue
            ref_hist, _, ref_des = feat
            color_score = max(0.0, float(cv2.compareHist(ref_hist, cand_hist, cv2.HISTCMP_CORREL)))
            sift_score = 0.0
            if ref_des is not None and cand_des is not None and len(ref_des) >= 6 and len(cand_des) >= 6:
                matches = self._matcher.knnMatch(ref_des, cand_des, k=2)
                good = sum(1 for pair in matches if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance)
                sift_score = min(1.0, good / 18.0)
            score = 0.55 * color_score + 0.45 * sift_score
            if score > best_score:
                best_score = score
                best_prof = prof
        return best_prof

    def _detect_anime_faces(self, frame_bgr: np.ndarray) -> List[Tuple[Tuple[int, int, int, int], float]]:
        fh, fw = frame_bgr.shape[:2]
        out: List[Tuple[Tuple[int, int, int, int], float]] = []

        if self._anime_yolo is not None:
            device = 0 if self.use_cuda else "cpu"
            results = self._anime_yolo.predict(
                frame_bgr,
                conf=max(0.25, self.conf_threshold),
                imgsz=640,
                device=device,
                half=self.use_half,
                verbose=False,
            )
            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                for b, c in zip(xyxy, confs):
                    box = _clamp_box((b[0], b[1], b[2] - b[0], b[3] - b[1]), fw, fh)
                    out.append((box, float(c)))
            if out:
                return out

        if self._anime_cascade is not None:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            min_sz = max(36, int(min(fh, fw) * 0.06))
            faces = self._anime_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_sz, min_sz)
            )
            for (x, y, w, h) in faces:
                out.append((_clamp_box((x, y, w, h), fw, fh), 0.65))
        return out

    def _assign_track_id(
        self, bbox: Tuple[int, int, int, int], keypoints: Optional[np.ndarray], now: float
    ) -> Tuple[int, Tuple[int, int, int, int], Optional[np.ndarray]]:
        best_id = None
        best_iou = 0.25
        for tid, st in self._tracks.items():
            ov = _iou(bbox, tuple(int(v) for v in st.bbox))
            if ov > best_iou:
                best_iou = ov
                best_id = tid

        if best_id is None:
            tid = self._next_track_id
            self._next_track_id += 1
            self._tracks[tid] = _TrackState(
                track_id=tid,
                bbox=tuple(float(v) for v in bbox),
                keypoints=keypoints.copy() if keypoints is not None else None,
                last_seen=now,
            )
            return tid, bbox, keypoints

        st = self._tracks[best_id]
        # Smooth box & keypoints gently so static BJD overlays don't flicker
        dist = abs(st.bbox[0] - bbox[0]) + abs(st.bbox[1] - bbox[1])
        alpha = 0.65 if dist > 35 else 0.28
        if dist < 4:
            sm_box = tuple(int(round(v)) for v in st.bbox)
        else:
            st.bbox = tuple(st.bbox[i] * (1.0 - alpha) + bbox[i] * alpha for i in range(4))
            sm_box = tuple(int(round(v)) for v in st.bbox)

        sm_kp = keypoints
        if keypoints is not None:
            if st.keypoints is not None and st.keypoints.shape == keypoints.shape:
                sm_kp = st.keypoints.copy()
                kp_dist = np.abs(st.keypoints[:, :2] - keypoints[:, :2])
                kp_alpha = np.where(kp_dist > 14.0, 0.70, 0.30).astype(np.float32)
                sm_kp[:, :2] = st.keypoints[:, :2] * (1.0 - kp_alpha) + keypoints[:, :2] * kp_alpha
                sm_kp[:, 2] = keypoints[:, 2]
            st.keypoints = sm_kp.copy()
        st.last_seen = now
        return best_id, sm_box, sm_kp

    def detect(
        self, frame_bgr: np.ndarray, profiles: List[DollProfile]
    ) -> List[HumanoidDetection]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        t0 = time.perf_counter()
        fh, fw = frame_bgr.shape[:2]
        device = 0 if self.use_cuda else "cpu"

        # 1. Run YOLO11-seg (class 0 = person)
        seg_items: List[dict] = []
        if self.enable_seg and self._seg_model is not None:
            res_list = self._seg_model.predict(
                frame_bgr,
                classes=[0],
                conf=self.conf_threshold,
                imgsz=640,
                device=device,
                half=self.use_half,
                retina_masks=True,
                verbose=False,
            )
            if res_list and res_list[0].boxes is not None:
                res = res_list[0]
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                masks_data = res.masks.data.cpu().numpy() if res.masks is not None else None
                for idx, (b, c) in enumerate(zip(xyxy, confs)):
                    box = _clamp_box((b[0], b[1], b[2] - b[0], b[3] - b[1]), fw, fh)
                    crop_mask = None
                    if masks_data is not None and idx < len(masks_data):
                        full_m = masks_data[idx]
                        if full_m.shape[:2] != (fh, fw):
                            full_m = cv2.resize(full_m, (fw, fh), interpolation=cv2.INTER_LINEAR)
                        x, y, bw, bh = box
                        cm = (full_m[y : y + bh, x : x + bw] > 0.45).astype(np.uint8) * 255
                        cm = cv2.GaussianBlur(cm, (5, 5), 0)
                        crop_mask = cm
                    seg_items.append({"bbox": box, "conf": float(c), "mask": crop_mask})

        # 2. Run YOLO11-pose (17 humanoid keypoints)
        pose_items: List[dict] = []
        if self.enable_pose and self._pose_model is not None:
            res_list = self._pose_model.predict(
                frame_bgr,
                classes=[0],
                conf=self.conf_threshold,
                imgsz=640,
                device=device,
                half=self.use_half,
                verbose=False,
            )
            if res_list and res_list[0].boxes is not None:
                res = res_list[0]
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                kps_xy = res.keypoints.xy.cpu().numpy() if res.keypoints is not None else None
                kps_cf = res.keypoints.conf.cpu().numpy() if (res.keypoints is not None and res.keypoints.conf is not None) else None
                for idx, (b, c) in enumerate(zip(xyxy, confs)):
                    box = _clamp_box((b[0], b[1], b[2] - b[0], b[3] - b[1]), fw, fh)
                    kps = None
                    if kps_xy is not None and idx < len(kps_xy):
                        cf = kps_cf[idx][:, None] if kps_cf is not None else np.ones((17, 1), dtype=np.float32)
                        kps = np.concatenate([kps_xy[idx], cf], axis=1).astype(np.float32)
                    pose_items.append({"bbox": box, "conf": float(c), "kps": kps})

        # 3. Merge seg + pose detections cleanly by IoU
        merged: List[dict] = []
        used_pose = set()
        for s in seg_items:
            best_p_idx = None
            best_ov = 0.35
            for pi, p in enumerate(pose_items):
                if pi in used_pose:
                    continue
                ov = _iou(s["bbox"], p["bbox"])
                if ov > best_ov:
                    best_ov = ov
                    best_p_idx = pi
            if best_p_idx is not None:
                used_pose.add(best_p_idx)
                p = pose_items[best_p_idx]
                merged.append(
                    {
                        "bbox": s["bbox"],
                        "conf": max(s["conf"], p["conf"]),
                        "mask": s["mask"],
                        "kps": p["kps"],
                        "source": "pose+seg",
                        "anime_face": None,
                    }
                )
            else:
                merged.append(
                    {
                        "bbox": s["bbox"],
                        "conf": s["conf"],
                        "mask": s["mask"],
                        "kps": None,
                        "source": "seg",
                        "anime_face": None,
                    }
                )

        for pi, p in enumerate(pose_items):
            if pi not in used_pose:
                merged.append(
                    {
                        "bbox": p["bbox"],
                        "conf": p["conf"],
                        "mask": None,
                        "kps": p["kps"],
                        "source": "pose",
                        "anime_face": None,
                    }
                )

        # 4. Run anime face detector & fuse (or add standalone bust fallback!)
        if self.enable_anime_face and self.has_anime_face_model():
            faces = self._detect_anime_faces(frame_bgr)
            for fbox, fconf in faces:
                matched = False
                for m in merged:
                    if _center_inside(fbox, m["bbox"]) or _iou(fbox, m["bbox"]) > 0.25:
                        if m["anime_face"] is None:
                            m["anime_face"] = fbox
                        matched = True
                        break
                if not matched:
                    # Expand face box into a reasonable upper-body bust box for BJD close-ups
                    fx, fy, fbw, fbh = fbox
                    bust = _clamp_box((fx - fbw * 0.55, fy - fbh * 0.55, fbw * 2.1, fbh * 3.1), fw, fh)
                    merged.append(
                        {
                            "bbox": bust,
                            "conf": fconf,
                            "mask": None,
                            "kps": None,
                            "source": "anime_face",
                            "anime_face": fbox,
                        }
                    )

        # 5. Stabilize tracking IDs, match bound doll profiles, derive semantic zones
        now = time.time()
        self._tracks = {tid: st for tid, st in self._tracks.items() if now - st.last_seen < 3.5}
        used_profile_ids = set()
        outputs: List[HumanoidDetection] = []

        # Sort left-to-right for deterministic labeling
        merged.sort(key=lambda item: item["bbox"][0])
        for m in merged:
            tid, sm_box, sm_kp = self._assign_track_id(m["bbox"], m["kps"], now)
            prof = self._match_profile_identity(frame_bgr, sm_box, m["mask"], profiles, used_profile_ids)
            if prof is not None:
                used_profile_ids.add(prof.doll_id)
                doll_id = prof.doll_id
                name = prof.name
                color_bgr = prof.color_bgr
            else:
                doll_id = f"auto_{tid}"
                name = f"人形 #{tid}"
                color_bgr = AUTO_PALETTE_BGR[(tid - 1) % len(AUTO_PALETTE_BGR)]

            head_bbox, cheeks, shoulder_bbox = derive_semantic_zones(
                sm_box, sm_kp, m["anime_face"], fw, fh
            )
            outputs.append(
                HumanoidDetection(
                    track_id=tid,
                    doll_id=doll_id,
                    name=name,
                    bbox=sm_box,
                    confidence=m["conf"],
                    color_bgr=color_bgr,
                    source=m["source"],
                    crop_mask=m["mask"],
                    keypoints=sm_kp,
                    anime_face_bbox=m["anime_face"],
                    head_bbox=head_bbox,
                    cheeks=cheeks,
                    shoulder_bbox=shoulder_bbox,
                )
            )

        self.last_inference_ms = (time.perf_counter() - t0) * 1000.0
        return outputs
