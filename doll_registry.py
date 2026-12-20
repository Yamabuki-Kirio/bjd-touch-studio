"""
doll_registry.py
----------------
100% offline multi-doll profile storage and local recognition engine.

Designed specifically for anime BJDs / dolls in a mostly static webcam view:
- Uses SIFT feature matching + RANSAC homography + HSV color verification so
  anime eyes, wigs, face-ups, and outfits are recognized reliably (unlike human
  face detectors, which fail on stylized BJD proportions).
- Falls back to normalized template matching for ultra-smooth/low-texture crops
  in nearly static scenes.
- Handles Windows Unicode paths (e.g. Chinese usernames/folders) safely via
  numpy file I/O instead of cv2.imread/imwrite.
"""

from __future__ import annotations

import json
import shutil
import time
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from optional_backends import DetectionBox, LocalDetectorBackend

DATA_DIR = Path(__file__).parent / "dolls_data"
MANIFEST_PATH = DATA_DIR / "dolls.json"

PALETTE_BGR: List[Tuple[int, int, int]] = [
    (200, 150, 255),  # soft lavender-pink
    (255, 195, 130),  # sky blue
    (160, 225, 175),  # mint green
    (145, 200, 255),  # peach
    (240, 165, 225),  # lilac
    (130, 225, 245),  # butter yellow
]


def imread_unicode(path: Path) -> Optional[np.ndarray]:
    """Read an image safely from a path containing non-ASCII characters."""
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    except OSError:
        return None


def imwrite_unicode(path: Path, img: np.ndarray) -> bool:
    """Write an image safely to a path containing non-ASCII characters."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        ext = path.suffix if path.suffix else ".png"
        ok, buf = cv2.imencode(ext, img)
        if not ok:
            return False
        buf.tofile(str(path))
        return True
    except OSError:
        return False


def clamp_bbox(
    bbox: Tuple[int, int, int, int], frame_w: int, frame_h: int
) -> Tuple[int, int, int, int]:
    x, y, w, h = bbox
    x = max(0, min(int(x), frame_w - 1))
    y = max(0, min(int(y), frame_h - 1))
    w = max(1, min(int(w), frame_w - x))
    h = max(1, min(int(h), frame_h - y))
    return (x, y, w, h)


@dataclass
class DollProfile:
    doll_id: str
    name: str
    color_bgr: Tuple[int, int, int] = (200, 150, 255)
    # Normalized head zone (x, y, w, h) inside the doll's bounding box
    head_zone: Tuple[float, float, float, float] = (0.12, 0.0, 0.76, 0.52)
    # Normalized cheek centers & radius (cx, cy, r) inside the doll's bounding box
    cheek_left: Tuple[float, float, float] = (0.34, 0.34, 0.10)
    cheek_right: Tuple[float, float, float] = (0.66, 0.34, 0.10)
    # Original pixel bbox when registered (useful for fallback in static view)
    anchor_bbox: Optional[Tuple[int, int, int, int]] = None
    anchor_frame_size: Optional[Tuple[int, int]] = None
    created_at: float = field(default_factory=time.time)
    has_mask: bool = False

    @property
    def dir_path(self) -> Path:
        return DATA_DIR / self.doll_id

    @property
    def ref_path(self) -> Path:
        return self.dir_path / "ref.png"

    @property
    def mask_path(self) -> Path:
        return self.dir_path / "mask.png"

    def head_bbox_in(self, doll_bbox: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        dx, dy, dw, dh = doll_bbox
        hx, hy, hw, hh = self.head_zone
        return (
            int(dx + hx * dw),
            int(dy + hy * dh),
            max(1, int(hw * dw)),
            max(1, int(hh * dh)),
        )

    def cheeks_in(
        self, doll_bbox: Tuple[int, int, int, int]
    ) -> List[Tuple[float, float, float]]:
        dx, dy, dw, dh = doll_bbox
        scale = min(dw, dh)
        out = []
        for cx, cy, r in (self.cheek_left, self.cheek_right):
            out.append((dx + cx * dw, dy + cy * dh, max(8.0, r * scale)))
        return out

    def to_dict(self) -> dict:
        d = asdict(self)
        d["color_bgr"] = list(self.color_bgr)
        d["head_zone"] = list(self.head_zone)
        d["cheek_left"] = list(self.cheek_left)
        d["cheek_right"] = list(self.cheek_right)
        d["anchor_bbox"] = list(self.anchor_bbox) if self.anchor_bbox else None
        d["anchor_frame_size"] = list(self.anchor_frame_size) if self.anchor_frame_size else None
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "DollProfile":
        return cls(
            doll_id=d["doll_id"],
            name=d["name"],
            color_bgr=tuple(d.get("color_bgr", [200, 150, 255])),
            head_zone=tuple(d.get("head_zone", [0.12, 0.0, 0.76, 0.52])),
            cheek_left=tuple(d.get("cheek_left", [0.34, 0.34, 0.10])),
            cheek_right=tuple(d.get("cheek_right", [0.66, 0.34, 0.10])),
            anchor_bbox=tuple(d["anchor_bbox"]) if d.get("anchor_bbox") else None,
            anchor_frame_size=tuple(d["anchor_frame_size"]) if d.get("anchor_frame_size") else None,
            created_at=float(d.get("created_at", time.time())),
            has_mask=bool(d.get("has_mask", False)),
        )


def compute_hsv_hist(bgr_img: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], mask, [24, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist


def generate_soft_grabcut_mask(crop_bgr: np.ndarray) -> np.ndarray:
    """
    Generate a soft foreground silhouette mask (uint8, 0..255) locally using GrabCut.
    Falls back cleanly to a feathered ellipse if GrabCut cannot separate cleanly.
    """
    h, w = crop_bgr.shape[:2]
    if h < 24 or w < 24:
        return np.full((h, w), 255, dtype=np.uint8)

    try:
        # Downscale for snappy offline segmentation
        scale = 1.0
        max_side = max(h, w)
        if max_side > 260:
            scale = 260.0 / max_side
        small = cv2.resize(
            crop_bgr, (max(16, int(w * scale)), max(16, int(h * scale)))
        )
        sh, sw = small.shape[:2]
        margin_x = max(2, int(sw * 0.06))
        margin_y = max(2, int(sh * 0.05))
        rect = (margin_x, margin_y, sw - 2 * margin_x, sh - 2 * margin_y)

        gc_mask = np.zeros((sh, sw), dtype=np.uint8)
        bg_model = np.zeros((1, 65), np.float64)
        fg_model = np.zeros((1, 65), np.float64)
        cv2.grabCut(small, gc_mask, rect, bg_model, fg_model, 4, cv2.GC_INIT_WITH_RECT)

        fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        fg_ratio = float(np.count_nonzero(fg)) / float(sh * sw)
        if 0.12 <= fg_ratio <= 0.94:
            # Smooth edges nicely
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
            fg = cv2.GaussianBlur(fg, (9, 9), 0)
            return cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR)
    except cv2.error:
        pass

    # Clean feathered oval fallback
    yy, xx = np.ogrid[:h, :w]
    nx = (xx - w / 2.0) / max(1.0, w * 0.46)
    ny = (yy - h / 2.0) / max(1.0, h * 0.48)
    dist = np.sqrt(nx * nx + ny * ny)
    alpha = np.clip((1.05 - dist) / 0.25, 0.0, 1.0)
    return (alpha * 255.0).astype(np.uint8)


class DollRegistry:
    """Manages local doll profiles strictly inside `./dolls_data/`."""

    def __init__(self, data_dir: Path = DATA_DIR):
        self.data_dir = data_dir
        self.manifest_path = data_dir / "dolls.json"
        self.profiles: List[DollProfile] = []
        self._ref_cache: Dict[str, np.ndarray] = {}
        self._mask_cache: Dict[str, np.ndarray] = {}
        self.load()

    def load(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.profiles.clear()
        self._ref_cache.clear()
        self._mask_cache.clear()
        if not self.manifest_path.exists():
            return
        try:
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            for item in raw.get("dolls", []):
                p = DollProfile.from_dict(item)
                if p.ref_path.exists():
                    self.profiles.append(p)
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            self.profiles = []

    def save(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "dolls": [p.to_dict() for p in self.profiles]}
        self.manifest_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def get_by_id(self, doll_id: str) -> Optional[DollProfile]:
        for p in self.profiles:
            if p.doll_id == doll_id:
                return p
        return None

    def get_ref_image(self, profile: DollProfile) -> Optional[np.ndarray]:
        if profile.doll_id not in self._ref_cache:
            img = imread_unicode(profile.ref_path)
            if img is None:
                return None
            if img.ndim == 3 and img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            self._ref_cache[profile.doll_id] = img
        return self._ref_cache[profile.doll_id]

    def get_mask_image(self, profile: DollProfile) -> Optional[np.ndarray]:
        if not profile.has_mask or not profile.mask_path.exists():
            return None
        if profile.doll_id not in self._mask_cache:
            m = imread_unicode(profile.mask_path)
            if m is None:
                return None
            if m.ndim == 3:
                m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
            self._mask_cache[profile.doll_id] = m
        return self._mask_cache[profile.doll_id]

    def add_doll(
        self,
        name: str,
        frame_bgr: np.ndarray,
        bbox: Tuple[int, int, int, int],
        auto_mask: bool = True,
        provided_mask: Optional[np.ndarray] = None,
    ) -> DollProfile:
        fh, fw = frame_bgr.shape[:2]
        x, y, w, h = clamp_bbox(bbox, fw, fh)
        crop = frame_bgr[y : y + h, x : x + w].copy()

        doll_id = f"doll_{uuid.uuid4().hex[:8]}"
        color = PALETTE_BGR[len(self.profiles) % len(PALETTE_BGR)]
        profile = DollProfile(
            doll_id=doll_id,
            name=name.strip() or f"娃娃 #{len(self.profiles) + 1}",
            color_bgr=color,
            anchor_bbox=(x, y, w, h),
            anchor_frame_size=(fw, fh),
            has_mask=False,
        )
        profile.dir_path.mkdir(parents=True, exist_ok=True)
        imwrite_unicode(profile.ref_path, crop)
        self._ref_cache[doll_id] = crop

        mask = None
        if provided_mask is not None and provided_mask.size > 0:
            if provided_mask.shape[:2] != (h, w):
                mask = cv2.resize(provided_mask, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                mask = provided_mask.copy()
        elif auto_mask:
            mask = generate_soft_grabcut_mask(crop)

        if mask is not None:
            imwrite_unicode(profile.mask_path, mask)
            self._mask_cache[doll_id] = mask
            profile.has_mask = True

        self.profiles.append(profile)
        self.save()
        return profile

    def update_reference(
        self,
        doll_id: str,
        frame_bgr: np.ndarray,
        bbox: Tuple[int, int, int, int],
        auto_mask: bool = True,
    ) -> Optional[DollProfile]:
        profile = self.get_by_id(doll_id)
        if profile is None:
            return None
        fh, fw = frame_bgr.shape[:2]
        x, y, w, h = clamp_bbox(bbox, fw, fh)
        crop = frame_bgr[y : y + h, x : x + w].copy()

        imwrite_unicode(profile.ref_path, crop)
        self._ref_cache[doll_id] = crop
        profile.anchor_bbox = (x, y, w, h)
        profile.anchor_frame_size = (fw, fh)

        if auto_mask:
            mask = generate_soft_grabcut_mask(crop)
            imwrite_unicode(profile.mask_path, mask)
            self._mask_cache[doll_id] = mask
            profile.has_mask = True
        self.save()
        return profile

    def regenerate_mask(self, doll_id: str) -> bool:
        profile = self.get_by_id(doll_id)
        if profile is None:
            return False
        ref = self.get_ref_image(profile)
        if ref is None:
            return False
        mask = generate_soft_grabcut_mask(ref)
        imwrite_unicode(profile.mask_path, mask)
        self._mask_cache[doll_id] = mask
        profile.has_mask = True
        self.save()
        return True

    def update_head_zone(
        self,
        doll_id: str,
        head_zone: Tuple[float, float, float, float],
    ) -> None:
        profile = self.get_by_id(doll_id)
        if profile is None:
            return
        hx, hy, hw, hh = head_zone
        hx = max(0.0, min(0.9, float(hx)))
        hy = max(0.0, min(0.9, float(hy)))
        hw = max(0.1, min(1.0 - hx, float(hw)))
        hh = max(0.1, min(1.0 - hy, float(hh)))
        profile.head_zone = (hx, hy, hw, hh)
        # Keep cheek centers nicely nested inside the lower-middle of the head box
        profile.cheek_left = (hx + hw * 0.28, hy + hh * 0.65, min(hw, hh) * 0.16)
        profile.cheek_right = (hx + hw * 0.72, hy + hh * 0.65, min(hw, hh) * 0.16)
        self.save()

    def rename_doll(self, doll_id: str, new_name: str) -> None:
        profile = self.get_by_id(doll_id)
        if profile is not None and new_name.strip():
            profile.name = new_name.strip()
            self.save()

    def delete_doll(self, doll_id: str) -> None:
        profile = self.get_by_id(doll_id)
        if profile is None:
            return
        self.profiles = [p for p in self.profiles if p.doll_id != doll_id]
        self._ref_cache.pop(doll_id, None)
        self._mask_cache.pop(doll_id, None)
        if profile.dir_path.exists():
            shutil.rmtree(profile.dir_path, ignore_errors=True)
        self.save()

    def clear_all(self) -> None:
        self.profiles.clear()
        self._ref_cache.clear()
        self._mask_cache.clear()
        if self.data_dir.exists():
            shutil.rmtree(self.data_dir, ignore_errors=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.save()


class _CachedFeatures:
    __slots__ = ("ref_bgr", "ref_gray", "kp", "des", "hist", "size", "sig")

    def __init__(
        self,
        ref_bgr: np.ndarray,
        ref_gray: np.ndarray,
        kp,
        des,
        hist: np.ndarray,
        sig: Tuple[float, Tuple[int, int]],
    ):
        self.ref_bgr = ref_bgr
        self.ref_gray = ref_gray
        self.kp = kp
        self.des = des
        self.hist = hist
        self.size = (ref_bgr.shape[1], ref_bgr.shape[0])
        self.sig = sig


class SIFTDollBackend(LocalDetectorBackend):
    """
    Fast, 100% offline multi-doll recognizer combining:
    1. SIFT feature matching + Lowe ratio test + RANSAC homography
    2. HSV color histogram similarity verification (separates different wigs/outfits)
    3. Multi-scale normalized template matching fallback for low-texture dolls
    4. Anchor-bbox smoothing for rock-steady boxes in static webcam views
    """

    backend_name = "本地 SIFT + 颜色特征（离线）"

    def __init__(self, registry: DollRegistry):
        self.registry = registry
        self._sift = cv2.SIFT_create(nfeatures=900)
        self._matcher = cv2.BFMatcher(cv2.NORM_L2)
        self._feat_cache: Dict[str, _CachedFeatures] = {}
        self._smoothed_boxes: Dict[str, Tuple[float, float, float, float]] = {}

    def invalidate_cache(self, doll_id: Optional[str] = None) -> None:
        if doll_id is None:
            self._feat_cache.clear()
            self._smoothed_boxes.clear()
        else:
            self._feat_cache.pop(doll_id, None)
            self._smoothed_boxes.pop(doll_id, None)

    def _get_features(self, profile: DollProfile) -> Optional[_CachedFeatures]:
        ref = self.registry.get_ref_image(profile)
        if ref is None or ref.size == 0:
            return None
        sig = (profile.created_at, (ref.shape[1], ref.shape[0]))
        cached = self._feat_cache.get(profile.doll_id)
        if cached is not None and cached.sig == sig:
            return cached

        gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
        mask = self.registry.get_mask_image(profile)
        kp_mask = None
        if mask is not None and mask.shape[:2] == gray.shape[:2]:
            kp_mask = (mask > 40).astype(np.uint8) * 255
        kp, des = self._sift.detectAndCompute(gray, kp_mask)
        hist = compute_hsv_hist(ref, kp_mask)
        feat = _CachedFeatures(ref, gray, kp, des, hist, sig)
        self._feat_cache[profile.doll_id] = feat
        return feat

    def _smooth_box(
        self, doll_id: str, new_box: Tuple[int, int, int, int], alpha: float = 0.35
    ) -> Tuple[int, int, int, int]:
        prev = self._smoothed_boxes.get(doll_id)
        if prev is None:
            self._smoothed_boxes[doll_id] = tuple(float(v) for v in new_box)
            return new_box
        # If moved a lot, snap faster; if nearly static, keep rock-steady
        dist = abs(prev[0] - new_box[0]) + abs(prev[1] - new_box[1])
        use_alpha = 0.72 if dist > 45 else alpha
        if dist < 4:
            return tuple(int(round(v)) for v in prev)
        smoothed = tuple(prev[i] * (1.0 - use_alpha) + new_box[i] * use_alpha for i in range(4))
        self._smoothed_boxes[doll_id] = smoothed
        return tuple(int(round(v)) for v in smoothed)

    def _match_via_sift(
        self,
        feat: _CachedFeatures,
        frame_bgr: np.ndarray,
        frame_kp,
        frame_des,
        det_scale: float,
    ) -> Optional[Tuple[Tuple[int, int, int, int], float]]:
        if feat.des is None or frame_des is None or len(feat.des) < 8 or len(frame_des) < 8:
            return None

        matches = self._matcher.knnMatch(feat.des, frame_des, k=2)
        good = []
        for pair in matches:
            if len(pair) == 2 and pair[0].distance < 0.74 * pair[1].distance:
                good.append(pair[0])

        if len(good) < 8:
            return None

        src_pts = np.float32([feat.kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([frame_kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        homography, inliers = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        if homography is None or inliers is None:
            return None

        inlier_count = int(inliers.sum())
        if inlier_count < 7:
            return None

        rw, rh = feat.size
        corners = np.float32([[0, 0], [rw, 0], [rw, rh], [0, rh]]).reshape(-1, 1, 2)
        projected = cv2.perspectiveTransform(corners, homography) / det_scale
        pts = projected.reshape(-1, 2)

        fh, fw = frame_bgr.shape[:2]
        if not cv2.isContourConvex(pts.astype(np.int32)):
            return None

        area = abs(cv2.contourArea(pts.astype(np.float32)))
        ref_area = float(rw * rh)
        if area < ref_area * 0.12 or area > ref_area * 4.5:
            return None

        x1 = int(np.floor(pts[:, 0].min()))
        y1 = int(np.floor(pts[:, 1].min()))
        x2 = int(np.ceil(pts[:, 0].max()))
        y2 = int(np.ceil(pts[:, 1].max()))
        x1, y1, bw, bh = clamp_bbox((x1, y1, x2 - x1, y2 - y1), fw, fh)
        if bw < 28 or bh < 28:
            return None

        # Verify color consistency so similarly textured dolls aren't swapped
        cand_crop = frame_bgr[y1 : y1 + bh, x1 : x1 + bw]
        cand_hist = compute_hsv_hist(cand_crop)
        color_corr = float(cv2.compareHist(feat.hist, cand_hist, cv2.HISTCMP_CORREL))
        if color_corr < 0.22:
            return None

        inlier_ratio = inlier_count / max(1.0, float(len(good)))
        conf = min(0.99, 0.45 * min(1.0, inlier_count / 26.0) + 0.30 * inlier_ratio + 0.25 * max(0.0, color_corr))
        return (x1, y1, bw, bh), conf

    def _match_via_template(
        self,
        feat: _CachedFeatures,
        frame_gray: np.ndarray,
        det_scale: float,
        frame_bgr: np.ndarray,
    ) -> Optional[Tuple[Tuple[int, int, int, int], float]]:
        fh, fw = frame_bgr.shape[:2]
        best_val = -1.0
        best_box = None
        for rel_scale in (0.88, 1.0, 1.12):
            tw = int(round(feat.size[0] * det_scale * rel_scale))
            th = int(round(feat.size[1] * det_scale * rel_scale))
            if tw < 24 or th < 24 or tw >= frame_gray.shape[1] or th >= frame_gray.shape[0]:
                continue
            tpl = cv2.resize(feat.ref_gray, (tw, th), interpolation=cv2.INTER_AREA)
            res = cv2.matchTemplate(frame_gray, tpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val > best_val:
                best_val = max_val
                bx = int(round(max_loc[0] / det_scale))
                by = int(round(max_loc[1] / det_scale))
                bw = int(round(tw / det_scale))
                bh = int(round(th / det_scale))
                best_box = clamp_bbox((bx, by, bw, bh), fw, fh)

        if best_box is None or best_val < 0.62:
            return None
        return best_box, float(min(0.92, best_val))

    def detect_dolls(
        self, frame_bgr: np.ndarray, profiles: List[DollProfile]
    ) -> List[DetectionBox]:
        if not profiles or frame_bgr is None or frame_bgr.size == 0:
            return []

        fh, fw = frame_bgr.shape[:2]
        # Downscale frame only for feature detection speed
        det_scale = 1.0
        if fw > 720:
            det_scale = 720.0 / float(fw)
        if det_scale < 1.0:
            det_bgr = cv2.resize(frame_bgr, (int(fw * det_scale), int(fh * det_scale)))
        else:
            det_bgr = frame_bgr
        det_gray = cv2.cvtColor(det_bgr, cv2.COLOR_BGR2GRAY)
        frame_kp, frame_des = self._sift.detectAndCompute(det_gray, None)

        results: List[DetectionBox] = []
        for profile in profiles:
            feat = self._get_features(profile)
            if feat is None:
                continue

            match = self._match_via_sift(feat, frame_bgr, frame_kp, frame_des, det_scale)
            if match is None:
                match = self._match_via_template(feat, det_gray, det_scale, frame_bgr)

            if match is not None:
                bbox, conf = match
                bbox = self._smooth_box(profile.doll_id, bbox)
                mask = self.registry.get_mask_image(profile)
                results.append(
                    DetectionBox(
                        doll_id=profile.doll_id,
                        name=profile.name,
                        bbox=bbox,
                        confidence=conf,
                        color_bgr=profile.color_bgr,
                        mask=mask,
                    )
                )
        return results
