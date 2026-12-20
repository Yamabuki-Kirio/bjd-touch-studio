"""
camera_worker.py
----------------
Local-only webcam capture thread + synthetic offline demo generator.
Zero networking. Releases webcam cleanly on close or camera switch.
"""

from __future__ import annotations

import math
import sys
import threading
import time
from typing import Optional

import cv2
import numpy as np


def generate_synthetic_demo_frame(w: int = 800, h: int = 560, t: float = 0.0) -> np.ndarray:
    """
    Generate a clean synthetic two-doll studio scene purely in memory.
    Used only when launching with `--demo` or when the user chooses Demo Mode
    (no webcam access at all).
    """
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    # Soft pastel wall gradient (BGR)
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    bg[:, :, 0] = np.clip(62 + yy * 20, 0, 255).astype(np.uint8)
    bg[:, :, 1] = np.clip(50 + yy * 18, 0, 255).astype(np.uint8)
    bg[:, :, 2] = np.clip(58 + yy * 26, 0, 255).astype(np.uint8)

    # Cozy desk surface
    desk_y = int(h * 0.78)
    cv2.rectangle(bg, (0, desk_y), (w, h), (92, 82, 98), -1)
    cv2.line(bg, (0, desk_y), (w, desk_y), (140, 128, 148), 2)

    # Subtle decorative dots on wall (static reference markers)
    for px in range(60, w, 120):
        for py in range(55, desk_y - 30, 110):
            cv2.circle(bg, (px, py), 3, (88, 76, 92), -1, cv2.LINE_AA)

    def draw_chibi_bjd(
        cx: int,
        cy: int,
        scale: float,
        hair_bgr: tuple[int, int, int],
        eye_bgr: tuple[int, int, int],
        dress_bgr: tuple[int, int, int],
        ribbon_bgr: tuple[int, int, int],
        label: str,
    ) -> None:
        s = scale
        # Subtle breathing sway (tiny, simulating static-ish doll)
        ox = int(math.sin(t * 0.8 + cx * 0.01) * 1.5)
        cx += ox

        # Back hair silhouette
        cv2.ellipse(bg, (cx, cy + int(22 * s)), (int(82 * s), int(102 * s)), 0, 0, 360, hair_bgr, -1, cv2.LINE_AA)
        # Side hair locks with subtle highlights
        dark_hair = tuple(max(0, c - 35) for c in hair_bgr)
        hi_hair = tuple(min(255, c + 45) for c in hair_bgr)
        cv2.ellipse(bg, (cx - int(68 * s), cy + int(56 * s)), (int(22 * s), int(62 * s)), 8, 0, 360, dark_hair, -1, cv2.LINE_AA)
        cv2.ellipse(bg, (cx + int(68 * s), cy + int(56 * s)), (int(22 * s), int(62 * s)), -8, 0, 360, dark_hair, -1, cv2.LINE_AA)

        # Dress body
        pts = np.array(
            [
                [cx - int(32 * s), cy + int(76 * s)],
                [cx + int(32 * s), cy + int(76 * s)],
                [cx + int(70 * s), cy + int(196 * s)],
                [cx - int(70 * s), cy + int(196 * s)],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(bg, [pts], dress_bgr, cv2.LINE_AA)
        # Lace hem pattern (adds rich local texture for SIFT testing)
        for lx in range(cx - int(60 * s), cx + int(61 * s), max(8, int(18 * s))):
            cv2.circle(bg, (lx, cy + int(194 * s)), max(3, int(9 * s)), (242, 238, 248), -1, cv2.LINE_AA)
        # Ribbon bow at collar
        cv2.ellipse(bg, (cx - int(18 * s), cy + int(86 * s)), (int(16 * s), int(9 * s)), -18, 0, 360, ribbon_bgr, -1, cv2.LINE_AA)
        cv2.ellipse(bg, (cx + int(18 * s), cy + int(86 * s)), (int(16 * s), int(9 * s)), 18, 0, 360, ribbon_bgr, -1, cv2.LINE_AA)
        cv2.circle(bg, (cx, cy + int(86 * s)), max(3, int(7 * s)), (250, 240, 255), -1, cv2.LINE_AA)

        # BJD resin face (soft porcelain skin)
        cv2.ellipse(bg, (cx, cy + int(10 * s)), (int(62 * s), int(68 * s)), 0, 0, 360, (226, 234, 252), -1, cv2.LINE_AA)

        # Soft rosy blush
        cv2.ellipse(bg, (cx - int(34 * s), cy + int(34 * s)), (int(14 * s), int(8 * s)), 0, 0, 360, (192, 194, 255), -1, cv2.LINE_AA)
        cv2.ellipse(bg, (cx + int(34 * s), cy + int(34 * s)), (int(14 * s), int(8 * s)), 0, 0, 360, (192, 194, 255), -1, cv2.LINE_AA)

        # Large anime BJD glass eyes
        for side in (-1, 1):
            ex = cx + side * int(26 * s)
            ey = cy + int(14 * s)
            cv2.ellipse(bg, (ex, ey), (int(16 * s), int(20 * s)), 0, 0, 360, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.ellipse(bg, (ex, ey + int(2 * s)), (int(13 * s), int(16 * s)), 0, 0, 360, eye_bgr, -1, cv2.LINE_AA)
            dark_eye = tuple(max(0, c - 70) for c in eye_bgr)
            cv2.ellipse(bg, (ex, ey - int(2 * s)), (int(7 * s), int(9 * s)), 0, 0, 360, dark_eye, -1, cv2.LINE_AA)
            # Crisp catchlights
            cv2.circle(bg, (ex - int(5 * s), ey - int(7 * s)), max(2, int(5 * s)), (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(bg, (ex + int(5 * s), ey + int(7 * s)), max(1, int(3 * s)), (255, 245, 250), -1, cv2.LINE_AA)
            # Eyelash arch
            cv2.ellipse(bg, (ex, ey - int(6 * s)), (int(17 * s), int(13 * s)), 0, 200, 340, (48, 38, 60), max(2, int(4 * s)), cv2.LINE_AA)

        # Tiny cat-like smile
        cv2.ellipse(bg, (cx - int(5 * s), cy + int(45 * s)), (int(6 * s), int(4 * s)), 0, 10, 170, (125, 110, 175), 2, cv2.LINE_AA)
        cv2.ellipse(bg, (cx + int(5 * s), cy + int(45 * s)), (int(6 * s), int(4 * s)), 0, 10, 170, (125, 110, 175), 2, cv2.LINE_AA)

        # Bangs + halo highlight
        cv2.ellipse(bg, (cx, cy - int(36 * s)), (int(70 * s), int(40 * s)), 0, 175, 365, hair_bgr, -1, cv2.LINE_AA)
        for bx_off in (-38, -16, 4, 24, 42):
            tri = np.array(
                [
                    [cx + int((bx_off - 14) * s), cy - int(32 * s)],
                    [cx + int((bx_off + 14) * s), cy - int(32 * s)],
                    [cx + int((bx_off + 2) * s), cy - int(2 * s)],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(bg, [tri], hair_bgr, cv2.LINE_AA)
        cv2.ellipse(bg, (cx, cy - int(42 * s)), (int(48 * s), int(8 * s)), 0, 195, 345, hi_hair, max(2, int(4 * s)), cv2.LINE_AA)

        # Cute cat-ear hairclip / head accessory for texture distinction
        ear_l = np.array([[cx - int(52 * s), cy - int(54 * s)], [cx - int(26 * s), cy - int(66 * s)], [cx - int(44 * s), cy - int(94 * s)]], dtype=np.int32)
        ear_r = np.array([[cx + int(52 * s), cy - int(54 * s)], [cx + int(26 * s), cy - int(66 * s)], [cx + int(44 * s), cy - int(94 * s)]], dtype=np.int32)
        cv2.fillPoly(bg, [ear_l], ribbon_bgr, cv2.LINE_AA)
        cv2.fillPoly(bg, [ear_r], ribbon_bgr, cv2.LINE_AA)
        cv2.putText(bg, label, (cx - int(36 * s), cy + int(226 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (215, 205, 225), 1, cv2.LINE_AA)

    draw_chibi_bjd(
        int(w * 0.30),
        int(h * 0.42),
        1.02,
        hair_bgr=(215, 185, 245),
        eye_bgr=(230, 140, 185),
        dress_bgr=(210, 195, 242),
        ribbon_bgr=(190, 120, 235),
        label="Demo A",
    )
    draw_chibi_bjd(
        int(w * 0.72),
        int(h * 0.44),
        0.96,
        hair_bgr=(245, 210, 165),
        eye_bgr=(165, 215, 130),
        dress_bgr=(235, 205, 175),
        ribbon_bgr=(235, 165, 115),
        label="Demo B",
    )
    cv2.putText(bg, "OFFLINE DEMO SCENE (No Camera)", (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (190, 180, 205), 1, cv2.LINE_AA)
    return bg


class CameraCapture:
    """Thread-safe local webcam reader with pause/mirror and offline demo fallback."""

    def __init__(self, camera_index: int = 0, demo_mode: bool = False):
        self.camera_index = camera_index
        self.demo_mode = demo_mode
        self.mirror = True
        self.paused = False

        self._cap: Optional[cv2.VideoCapture] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._paused_frame: Optional[np.ndarray] = None
        self._error: Optional[str] = None
        self._start_time = time.time()

    @property
    def last_error(self) -> Optional[str]:
        return self._error

    def start(self) -> None:
        self.stop()
        self._error = None
        self._running = True
        self._start_time = time.time()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        self._release_cap()

    def switch_source(self, camera_index: int, demo_mode: bool = False) -> None:
        self.camera_index = int(camera_index)
        self.demo_mode = bool(demo_mode)
        self._paused_frame = None
        self.start()

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self.paused = paused
            if paused and self._latest_frame is not None:
                self._paused_frame = self._latest_frame.copy()
            elif not paused:
                self._paused_frame = None

    def get_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            if self.paused and self._paused_frame is not None:
                return self._paused_frame.copy()
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def _release_cap(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def _open_cap(self) -> Optional[cv2.VideoCapture]:
        if sys.platform == "win32":
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
            cap.release()
        cap = cv2.VideoCapture(self.camera_index)
        if cap.isOpened():
            return cap
        cap.release()
        return None

    def _loop(self) -> None:
        if not self.demo_mode:
            cap = self._open_cap()
            if cap is None:
                self._error = (
                    f"未检测到本地摄像头 #{self.camera_index}（可能被占用或无设备）。"
                    "可切换到「离线演示画面」先体验互动效果。"
                )
                self._running = False
                return
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._cap = cap

        while self._running:
            if self.demo_mode:
                frame = generate_synthetic_demo_frame(800, 560, time.time() - self._start_time)
                with self._lock:
                    self._latest_frame = frame
                time.sleep(0.03)
                continue

            if self._cap is None:
                break
            ok, frame = self._cap.read()
            if not ok or frame is None:
                self._error = "读取摄像头画面失败，请检查设备连接。"
                time.sleep(0.1)
                continue

            # Keep display size comfortable & snappy for CPU physics
            fh, fw = frame.shape[:2]
            if fw > 960:
                scale = 960.0 / float(fw)
                frame = cv2.resize(frame, (960, int(round(fh * scale))), interpolation=cv2.INTER_AREA)

            if self.mirror:
                frame = cv2.flip(frame, 1)

            with self._lock:
                self._latest_frame = frame

        self._release_cap()
