"""
main_window.py
--------------
PyQt5 desktop GUI for BJD Touch Studio AI (100% offline, GPU humanoid edition).

Features:
- Real-time local AI humanoid detection (YOLO11-seg + YOLO11-pose + Anime Face)
- Pixel-accurate body silhouette masks (background stays frozen while pinching!)
- 17-keypoint skeleton & semantic body zones (headpat / cheek pinch / shoulder pat)
- Multi-doll automatic tracking + one-click masked identity binding
- Zero networking; all data stays strictly inside the local Z: project folder.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QPointF, QRectF, QTimer, pyqtSignal
from PyQt5.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
)
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from camera_worker import CameraCapture
from doll_registry import DollProfile, DollRegistry, SIFTDollBackend, clamp_bbox
from humanoid_engine import (
    COCO_SKELETON_EDGES,
    HumanoidAIEngine,
    HumanoidDetection,
    MODELS_DIR,
)
from physics_canvas import Particle, PhysicsEngine
from sound_fx import SoundFX

ALL_DOLLS_KEY = "__ALL__"


class InteractiveCanvas(QWidget):
    """Aspect-preserving live video canvas with AI humanoid overlays & physics."""

    bbox_selected = pyqtSignal(str, int, int, int, int)
    status_hint = pyqtSignal(str)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(640, 440)
        self.setStyleSheet("background-color: #1a1622;")

        self._qimage: Optional[QImage] = None
        self._frame_w = 800
        self._frame_h = 560
        self._draw_rect = QRectF(0, 0, 800, 560)

        self.detections: List[HumanoidDetection] = []
        self.profiles_map: Dict[str, DollProfile] = {}
        self.target_doll_id: str = ALL_DOLLS_KEY
        self.show_boxes: bool = False
        self.show_skeleton: bool = False
        self.show_masks: bool = False
        self.show_anime_face: bool = False
        self.show_head_zones: bool = False
        self.show_cursor_ring: bool = True
        self.brush_radius: float = 40.0
        self.particles: List[Particle] = []
        self.error_text: Optional[str] = None

        self.mode: str = "smart"  # smart | pinch | headpat | pat
        self.box_purpose: Optional[str] = None  # None | register | update_ref | edit_head

        self.on_pinch_start = None
        self.on_pinch_move = None
        self.on_pinch_end = None
        self.on_pat = None
        self.on_headpat = None

        self._pressed = False
        self._press_pos = (0.0, 0.0)
        self._press_time = 0.0
        self._last_pos = (0.0, 0.0)
        self._cur_pos = (0.0, 0.0)
        self._hover_in_frame = False
        self._hover_part_label: str = ""
        self._drag_moved = False
        self._drag_box_start: Optional[Tuple[float, float]] = None
        self._drag_box_end: Optional[Tuple[float, float]] = None
        self._last_headpat_fx = 0.0

    def set_frame_bgr(self, frame_bgr: np.ndarray) -> None:
        h, w = frame_bgr.shape[:2]
        self._frame_w = w
        self._frame_h = h
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        self._qimage = QImage(
            rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888
        ).copy()
        self._compute_draw_rect()
        self.update()

    def _compute_draw_rect(self) -> None:
        ww = max(1, self.width())
        wh = max(1, self.height())
        scale = min(ww / float(self._frame_w), wh / float(self._frame_h))
        dw = self._frame_w * scale
        dh = self._frame_h * scale
        self._draw_rect = QRectF((ww - dw) * 0.5, (wh - dh) * 0.5, dw, dh)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._compute_draw_rect()

    def _widget_to_frame(self, wx: float, wy: float) -> Tuple[float, float]:
        r = self._draw_rect
        if r.width() <= 1 or r.height() <= 1:
            return 0.0, 0.0
        fx = (wx - r.x()) * (self._frame_w / r.width())
        fy = (wy - r.y()) * (self._frame_h / r.height())
        return (
            max(0.0, min(self._frame_w - 1.0, fx)),
            max(0.0, min(self._frame_h - 1.0, fy)),
        )

    def _frame_to_widget(self, fx: float, fy: float) -> Tuple[float, float]:
        r = self._draw_rect
        return (
            r.x() + fx * (r.width() / float(self._frame_w)),
            r.y() + fy * (r.height() / float(self._frame_h)),
        )

    def _active_detections(self) -> List[HumanoidDetection]:
        if self.target_doll_id == ALL_DOLLS_KEY:
            return self.detections
        return [d for d in self.detections if d.doll_id == self.target_doll_id]

    def _hit_test_doll(
        self, fx: float, fy: float
    ) -> Tuple[Optional[HumanoidDetection], str]:
        """Return (detection, body_part: 'head' | 'cheek' | 'shoulder' | 'body' | '')."""
        for det in reversed(self._active_detections()):
            x, y, w, h = det.bbox
            if not (x <= fx <= x + w and y <= fy <= y + h):
                continue
            # Check cheek proximity first for pinch hint
            for cx, cy, cr in det.cheeks:
                if math.hypot(fx - cx, fy - cy) <= cr * 1.45:
                    return det, "cheek"
            if det.head_bbox is not None:
                hx, hy, hw, hh = det.head_bbox
                if hx <= fx <= hx + hw and hy <= fy <= hy + hh:
                    return det, "head"
            if det.shoulder_bbox is not None:
                sx, sy, sw, sh = det.shoulder_bbox
                if sx <= fx <= sx + sw and sy <= fy <= sy + sh:
                    return det, "shoulder"
            return det, "body"
        return None, ""

    def start_box_select(self, purpose: str) -> None:
        self.box_purpose = purpose
        self._drag_box_start = None
        self._drag_box_end = None
        self.setCursor(Qt.CrossCursor)
        self.update()

    def cancel_box_select(self) -> None:
        self.box_purpose = None
        self._drag_box_start = None
        self._drag_box_end = None
        self.setCursor(Qt.ArrowCursor)
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.LeftButton:
            return
        fx, fy = self._widget_to_frame(event.x(), event.y())
        if self.box_purpose is not None:
            self._drag_box_start = (fx, fy)
            self._drag_box_end = (fx, fy)
            self.update()
            return

        self._pressed = True
        self._press_pos = (fx, fy)
        self._last_pos = (fx, fy)
        self._cur_pos = (fx, fy)
        self._press_time = time.time()
        self._drag_moved = False

        det, part = self._hit_test_doll(fx, fy)
        if self.mode == "pinch" and self.on_pinch_start:
            self.on_pinch_start(fx, fy, det)
        elif self.mode == "smart" and part != "head" and self.on_pinch_start:
            self.on_pinch_start(fx, fy, det)
        if self.mode == "pat" and self.on_pat:
            self.on_pat(fx, fy, det, part)

    def mouseMoveEvent(self, event) -> None:
        fx, fy = self._widget_to_frame(event.x(), event.y())
        self._hover_in_frame = self._draw_rect.contains(event.pos())
        prev_x, prev_y = self._last_pos
        vx = fx - prev_x
        vy = fy - prev_y
        self._cur_pos = (fx, fy)

        if self.box_purpose is not None:
            if self._drag_box_start is not None:
                self._drag_box_end = (fx, fy)
            self.update()
            return

        det, part = self._hit_test_doll(fx, fy)
        label_map = {
            "head": "摸头 ♥",
            "cheek": "捏脸 ~",
            "shoulder": "拍肩 ✦",
            "body": "拍拍 / 捏捏",
        }
        self._hover_part_label = label_map.get(part, "") if det is not None else ""

        if self._pressed:
            if math.hypot(fx - self._press_pos[0], fy - self._press_pos[1]) > 5.0:
                self._drag_moved = True
            if self._drag_moved:
                if self.mode == "pinch" and self.on_pinch_move:
                    self.on_pinch_move(fx, fy, prev_x, prev_y, det)
                elif self.mode == "smart":
                    if part == "head" and det is not None and self.on_headpat:
                        self.on_headpat(fx, fy, vx, vy, det)
                    elif self.on_pinch_move:
                        self.on_pinch_move(fx, fy, prev_x, prev_y, det)
            elif self.mode == "headpat":
                if math.hypot(vx, vy) > 1.8 and self.on_headpat:
                    self.on_headpat(fx, fy, vx, vy, det)
        else:
            if self._hover_in_frame and math.hypot(vx, vy) > 2.2:
                should_pat = (
                    (self.mode == "headpat")
                    or (self.mode == "smart" and part == "head" and det is not None)
                )
                if should_pat and self.on_headpat:
                    now = time.time()
                    if now - self._last_headpat_fx > 0.02:
                        self._last_headpat_fx = now
                        self.on_headpat(fx, fy, vx, vy, det)

        self._last_pos = (fx, fy)
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() != Qt.LeftButton:
            return
        fx, fy = self._widget_to_frame(event.x(), event.y())

        if self.box_purpose is not None and self._drag_box_start is not None:
            sx, sy = self._drag_box_start
            x1, y1 = int(min(sx, fx)), int(min(sy, fy))
            w, h = int(abs(fx - sx)), int(abs(fy - sy))
            purpose = self.box_purpose
            self.cancel_box_select()
            if w >= 24 and h >= 24:
                self.bbox_selected.emit(purpose, x1, y1, w, h)
            else:
                self.status_hint.emit("框选范围太小，已取消。")
            return

        if self._pressed:
            elapsed = time.time() - self._press_time
            det, part = self._hit_test_doll(fx, fy)
            if self.mode == "smart" and not self._drag_moved and elapsed < 0.35:
                if self.on_pat:
                    self.on_pat(fx, fy, det, part)
            if self.on_pinch_end:
                self.on_pinch_end()
        self._pressed = False
        self.update()

    def leaveEvent(self, event) -> None:
        super().leaveEvent(event)
        self._hover_in_frame = False
        self._hover_part_label = ""
        self.update()

    def _draw_heart(self, painter: QPainter, cx: float, cy: float, size: float, color: QColor) -> None:
        path = QPainterPath()
        s = size * 0.5
        path.moveTo(cx, cy + s * 0.75)
        path.cubicTo(cx - s * 1.45, cy - s * 0.25, cx - s * 0.85, cy - s * 1.35, cx, cy - s * 0.45)
        path.cubicTo(cx + s * 0.85, cy - s * 1.35, cx + s * 1.45, cy - s * 0.25, cx, cy + s * 0.75)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(color))
        painter.drawPath(path)

    def _draw_sparkle(self, painter: QPainter, cx: float, cy: float, size: float, color: QColor) -> None:
        path = QPainterPath()
        inner = size * 0.24
        for i in range(8):
            ang = i * math.pi / 4.0
            rad = size if i % 2 == 0 else inner
            px, py = cx + math.cos(ang) * rad, cy + math.sin(ang) * rad
            path.moveTo(px, py) if i == 0 else path.lineTo(px, py)
        path.closeSubpath()
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(color))
        painter.drawPath(path)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)

        painter.fillRect(self.rect(), QColor("#18141f"))

        if self._qimage is not None:
            painter.drawImage(self._draw_rect, self._qimage)
        elif self.error_text:
            painter.setPen(QColor("#e8c8d8"))
            painter.setFont(QFont("Microsoft YaHei UI", 11))
            painter.drawText(self.rect().adjusted(40, 40, -40, -40), Qt.AlignCenter | Qt.TextWordWrap, self.error_text)
        else:
            painter.setPen(QColor("#c8bcd8"))
            painter.setFont(QFont("Microsoft YaHei UI", 11))
            painter.drawText(self.rect(), Qt.AlignCenter, "正在启动本地摄像头与 RTX 3060 AI 模型…")

        if self._qimage is not None:
            scale_x = self._draw_rect.width() / float(self._frame_w)
            scale_y = self._draw_rect.height() / float(self._frame_h)

            for det in self.detections:
                is_target = (self.target_doll_id == ALL_DOLLS_KEY or det.doll_id == self.target_doll_id)
                b, g, r = det.color_bgr
                qcol = QColor(r, g, b, 230 if is_target else 95)

                # Bounding box + badge
                if self.show_boxes:
                    wx, wy = self._frame_to_widget(det.bbox[0], det.bbox[1])
                    rect = QRectF(wx, wy, det.bbox[2] * scale_x, det.bbox[3] * scale_y)
                    pen = QPen(qcol, 2.0 if is_target else 1.1)
                    pen.setStyle(Qt.SolidLine if is_target else Qt.DashLine)
                    painter.setPen(pen)
                    painter.setBrush(Qt.NoBrush)
                    painter.drawRoundedRect(rect, 10, 10)

                    badge_text = f"{det.name} · {int(det.confidence * 100)}% [{det.source}]"
                    painter.setFont(QFont("Microsoft YaHei UI", 9, QFont.Bold))
                    fm = painter.fontMetrics()
                    bw, bh = fm.horizontalAdvance(badge_text) + 14, fm.height() + 6
                    badge_rect = QRectF(rect.x(), max(self._draw_rect.y(), rect.y() - bh - 3), bw, bh)
                    painter.setPen(Qt.NoPen)
                    painter.setBrush(QBrush(QColor(30, 22, 40, 205 if is_target else 120)))
                    painter.drawRoundedRect(badge_rect, 6, 6)
                    painter.setPen(QColor(250, 238, 250, 242 if is_target else 150))
                    painter.drawText(badge_rect, Qt.AlignCenter, badge_text)

                # Anime face sub-box
                if self.show_anime_face and det.anime_face_bbox is not None and is_target:
                    fx, fy, fbw, fbh = det.anime_face_bbox
                    wfx, wfy = self._frame_to_widget(fx, fy)
                    frect = QRectF(wfx, wfy, fbw * scale_x, fbh * scale_y)
                    painter.setPen(QPen(QColor(255, 220, 130, 210), 1.8, Qt.DashDotLine))
                    painter.setBrush(Qt.NoBrush)
                    painter.drawRoundedRect(frect, 7, 7)

                # Semantic head/cheek/shoulder heat zones
                if (self.show_head_zones or self.box_purpose == "edit_head") and is_target:
                    if det.head_bbox is not None:
                        hx, hy, hw, hh = det.head_bbox
                        whx, why = self._frame_to_widget(hx, hy)
                        hrect = QRectF(whx, why, hw * scale_x, hh * scale_y)
                        painter.setPen(QPen(QColor(255, 196, 225, 190), 1.5, Qt.DashLine))
                        painter.setBrush(QBrush(QColor(255, 175, 215, 24)))
                        painter.drawRoundedRect(hrect, 8, 8)
                        painter.setFont(QFont("Microsoft YaHei UI", 8))
                        painter.setPen(QColor(255, 222, 238, 225))
                        painter.drawText(hrect.adjusted(6, 3, -4, -4), Qt.AlignTop | Qt.AlignLeft, "摸头区")
                    for cx, cy, cr in det.cheeks:
                        wcx, wcy = self._frame_to_widget(cx, cy)
                        painter.setPen(QPen(QColor(255, 145, 185, 170), 1.2, Qt.DotLine))
                        painter.setBrush(QBrush(QColor(255, 130, 175, 32)))
                        painter.drawEllipse(QPointF(wcx, wcy), cr * scale_x, cr * scale_y)

                # 17-keypoint humanoid skeleton
                if self.show_skeleton and det.keypoints is not None and is_target:
                    kps = det.keypoints
                    painter.setPen(QPen(QColor(150, 245, 230, 195), 2.0))
                    for i, j in COCO_SKELETON_EDGES:
                        if kps[i, 2] > 0.30 and kps[j, 2] > 0.30:
                            x1, y1 = self._frame_to_widget(kps[i, 0], kps[i, 1])
                            x2, y2 = self._frame_to_widget(kps[j, 0], kps[j, 1])
                            painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))
                    for idx in range(len(kps)):
                        if kps[idx, 2] > 0.30:
                            kx, ky = self._frame_to_widget(kps[idx, 0], kps[idx, 1])
                            kc = QColor(255, 180, 220, 240) if idx < 5 else QColor(145, 250, 225, 235)
                            painter.setPen(Qt.NoPen)
                            painter.setBrush(QBrush(kc))
                            painter.drawEllipse(QPointF(kx, ky), 3.6, 3.6)

        # Manual box-selection banner
        if self.box_purpose is not None:
            msg_map = {
                "register": "拖动鼠标框选你要登记的新娃娃（按 Esc 取消）",
                "update_ref": "拖动鼠标框选当前娃娃的新参考图（按 Esc 取消）",
                "edit_head": "拖动鼠标框选该娃娃的「头部区域」（按 Esc 取消）",
            }
            banner = QRectF(self._draw_rect.x() + 16, self._draw_rect.y() + 12, self._draw_rect.width() - 32, 34)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(QColor(68, 42, 92, 220)))
            painter.drawRoundedRect(banner, 8, 8)
            painter.setPen(QColor("#ffe6f4"))
            painter.setFont(QFont("Microsoft YaHei UI", 10, QFont.Bold))
            painter.drawText(banner, Qt.AlignCenter, msg_map.get(self.box_purpose, "拖动框选"))
            if self._drag_box_start and self._drag_box_end:
                x1, y1 = self._frame_to_widget(*self._drag_box_start)
                x2, y2 = self._frame_to_widget(*self._drag_box_end)
                sel = QRectF(min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))
                painter.setPen(QPen(QColor("#ff9ad5"), 2.4, Qt.DashLine))
                painter.setBrush(QBrush(QColor(255, 154, 213, 38)))
                painter.drawRoundedRect(sel, 8, 8)

        # Floating particles
        for p in self.particles:
            progress = p.life / max(1e-4, p.max_life)
            alpha = int(max(0.0, min(1.0, 1.0 - progress ** 1.4)) * 255)
            wx, wy = self._frame_to_widget(p.x, p.y)
            r, g, b = p.color_rgb
            col = QColor(r, g, b, alpha)
            if p.kind == "heart":
                self._draw_heart(painter, wx, wy, p.size * (0.9 + 0.3 * progress), col)
            elif p.kind == "sparkle":
                self._draw_sparkle(painter, wx, wy, p.size * (1.1 - 0.3 * progress), col)
            elif p.kind == "ring":
                rad = p.size + progress * 48.0
                painter.setPen(QPen(QColor(r, g, b, int(alpha * 0.85)), 2.2 * (1.0 - progress * 0.5)))
                painter.setBrush(Qt.NoBrush)
                painter.drawEllipse(QPointF(wx, wy), rad, rad)

        # Cursor brush ring + body part hover pill
        if self.show_cursor_ring and self._hover_in_frame and self.box_purpose is None and self._qimage is not None:
            wx, wy = self._frame_to_widget(*self._cur_pos)
            scale = self._draw_rect.width() / float(self._frame_w)
            rad = self.brush_radius * scale
            color_map = {
                "smart": QColor(255, 195, 228, 120),
                "pinch": QColor(255, 150, 200, 150),
                "headpat": QColor(255, 222, 165, 150),
                "pat": QColor(175, 225, 255, 150),
            }
            painter.setPen(QPen(color_map.get(self.mode, QColor(255, 200, 230, 120)), 1.5, Qt.DashLine))
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(QPointF(wx, wy), rad, rad)
            if self._hover_part_label:
                painter.setFont(QFont("Microsoft YaHei UI", 8, QFont.Bold))
                fm = painter.fontMetrics()
                tw, th = fm.horizontalAdvance(self._hover_part_label) + 12, fm.height() + 4
                pill = QRectF(wx + 14, wy - th - 6, tw, th)
                painter.setPen(Qt.NoPen)
                painter.setBrush(QBrush(QColor(46, 30, 58, 210)))
                painter.drawRoundedRect(pill, 6, 6)
                painter.setPen(QColor("#ffe3f2"))
                painter.drawText(pill, Qt.AlignCenter, self._hover_part_label)

        painter.end()


def _overlay_mask_contours(frame_bgr: np.ndarray, dets: List[HumanoidDetection], target_id: str) -> np.ndarray:
    """Draw soft glowing AI segmentation silhouette contours directly onto frame."""
    out = frame_bgr.copy()
    for det in dets:
        if det.crop_mask is None:
            continue
        is_target = (target_id == ALL_DOLLS_KEY or det.doll_id == target_id)
        if not is_target:
            continue
        x, y, w, h = det.bbox
        m = det.crop_mask
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        binary = (m > 110).astype(np.uint8) * 255
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        shifted = [c + np.array([[[x, y]]], dtype=np.int32) for c in contours]
        # Subtle tint inside mask + crisp outline
        tint_layer = out[y : y + h, x : x + w].astype(np.float32)
        alpha = (m.astype(np.float32) / 255.0)[:, :, None] * 0.12
        col = np.array(det.color_bgr, dtype=np.float32)
        out[y : y + h, x : x + w] = np.clip(tint_layer * (1.0 - alpha) + col * alpha, 0, 255).astype(np.uint8)
        cv2.drawContours(out, shifted, -1, det.color_bgr, 2, cv2.LINE_AA)
    return out


class MainWindow(QMainWindow):
    def __init__(self, demo_mode: bool = False):
        super().__init__()
        self.setWindowTitle("BJD 捏捏互动工作台 AI · 本地人形识别版")
        self.resize(1260, 790)

        self.registry = DollRegistry()
        self.ai_engine = HumanoidAIEngine(self.registry)
        self.sift_fallback = SIFTDollBackend(self.registry)
        self.physics = PhysicsEngine()
        self.physics.apply_preset("realistic")
        self.sfx = SoundFX(enabled=False)
        self.camera = CameraCapture(camera_index=0, demo_mode=demo_mode)

        self._use_ai_engine = self.ai_engine.available
        self._det_lock = threading.Lock()
        self._latest_detections: List[HumanoidDetection] = []
        self._last_det_request = 0.0
        self._det_busy = False
        self._auto_track = True
        self._lock_to_doll = True
        self._enable_particles = True
        self._enable_blush = True
        self._last_frame_time = time.time()
        self._last_raw_frame: Optional[np.ndarray] = None
        self._last_headpat_sfx = 0.0
        self._closing = False

        self._apply_theme()
        self._build_ui(demo_mode)
        self._refresh_doll_list()

        self.canvas.on_pinch_start = self._on_pinch_start
        self.canvas.on_pinch_move = self._on_pinch_move
        self.canvas.on_pinch_end = self._on_pinch_end
        self.canvas.on_pat = self._on_pat
        self.canvas.on_headpat = self._on_headpat
        self.canvas.bbox_selected.connect(self._on_bbox_selected)
        self.canvas.status_hint.connect(self._set_status)

        self.camera.start()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(25)

    def _apply_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background-color: #1f1b28;
                color: #efe8f6;
                font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
                font-size: 12px;
            }
            QGroupBox {
                border: 1px solid #3c334d;
                border-radius: 10px;
                margin-top: 9px;
                padding: 9px 8px 7px 8px;
                font-weight: bold;
                color: #f3c8e4;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
            QPushButton {
                background-color: #342b44;
                border: 1px solid #4c3f63;
                border-radius: 7px;
                padding: 5px 9px;
                color: #f4ecf9;
            }
            QPushButton:hover {
                background-color: #463a5c;
                border-color: #e89ec8;
            }
            QPushButton:checked {
                background-color: #7c4770;
                border-color: #ffb3db;
                color: #ffffff;
                font-weight: bold;
            }
            QPushButton#accentBtn {
                background-color: #5b3a6e;
                border-color: #f0a2d4;
                font-weight: bold;
            }
            QPushButton#accentBtn:hover {
                background-color: #704987;
            }
            QPushButton#dangerBtn:hover {
                background-color: #6b2e42;
                border-color: #ff8ea4;
            }
            QListWidget {
                background-color: #17131e;
                border: 1px solid #3c334d;
                border-radius: 7px;
                padding: 3px;
            }
            QListWidget::item {
                padding: 5px 6px;
                border-radius: 5px;
            }
            QListWidget::item:selected {
                background-color: #5a385f;
                color: #fff2fa;
            }
            QComboBox {
                background-color: #2c243a;
                border: 1px solid #4c3f63;
                border-radius: 6px;
                padding: 4px 8px;
            }
            QSlider::groove:horizontal {
                height: 6px;
                background: #352c45;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #f2a7cf;
                width: 14px;
                height: 14px;
                margin: -4px 0;
                border-radius: 7px;
            }
            QCheckBox { spacing: 5px; }
            """
        )

    def _build_ui(self, demo_mode: bool) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(10, 8, 10, 8)
        outer.setSpacing(6)

        # Privacy + AI Telemetry banner
        banner = QFrame()
        banner.setStyleSheet(
            "background-color: #282136; border: 1px solid #4d3e66; border-radius: 8px;"
        )
        bl = QHBoxLayout(banner)
        bl.setContentsMargins(12, 6, 12, 6)
        privacy_lbl = QLabel("🔒 100% 本地离线 · 零联网 · 画面仅在内存中处理")
        privacy_lbl.setStyleSheet("color: #b7f0d2; font-weight: bold;")
        self.ai_stat_lbl = QLabel(f"引擎：{self.ai_engine.device_label}")
        self.ai_stat_lbl.setStyleSheet("color: #ffd8ee; font-weight: bold;")
        self.status_lbl = QLabel("自动识别人形中，直接用鼠标摸头/捏脸/拍拍即可")
        self.status_lbl.setStyleSheet("color: #d8cce6;")
        self.status_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        bl.addWidget(privacy_lbl)
        bl.addSpacing(14)
        bl.addWidget(self.ai_stat_lbl)
        bl.addWidget(self.status_lbl, 1)
        outer.addWidget(banner)

        splitter = QSplitter(Qt.Horizontal)
        outer.addWidget(splitter, 1)

        self.canvas = InteractiveCanvas()
        splitter.addWidget(self.canvas)

        panel = QWidget()
        panel.setMinimumWidth(325)
        panel.setMaximumWidth(380)
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(6, 0, 2, 0)
        pl.setSpacing(6)

        # 1) Camera box
        cam_box = QGroupBox("摄像头 / 画面源")
        cl = QVBoxLayout(cam_box)
        row1 = QHBoxLayout()
        self.cam_combo = QComboBox()
        self.cam_combo.addItem("摄像头 #0", ("cam", 0))
        self.cam_combo.addItem("摄像头 #1", ("cam", 1))
        self.cam_combo.addItem("摄像头 #2", ("cam", 2))
        self.cam_combo.addItem("离线演示画面（双人形测试）", ("demo", 0))
        if demo_mode:
            self.cam_combo.setCurrentIndex(3)
        self.cam_combo.currentIndexChanged.connect(self._on_source_changed)
        self.btn_pause = QPushButton("暂停画面")
        self.btn_pause.setCheckable(True)
        self.btn_pause.toggled.connect(self._on_pause_toggled)
        row1.addWidget(self.cam_combo, 1)
        row1.addWidget(self.btn_pause)
        cl.addLayout(row1)

        row2 = QHBoxLayout()
        self.chk_mirror = QCheckBox("镜像翻转")
        self.chk_mirror.setChecked(True)
        self.chk_mirror.toggled.connect(self._on_mirror_toggled)
        self.btn_reset_def = QPushButton("复原形变")
        self.btn_reset_def.clicked.connect(self.physics.reset_deformation)
        row2.addWidget(self.chk_mirror)
        row2.addStretch()
        row2.addWidget(self.btn_reset_def)
        cl.addLayout(row2)
        pl.addWidget(cam_box)

        # 2) AI Humanoid recognition box
        ai_box = QGroupBox("AI 人形识别（分割 + 17 关键点 + 二次元脸）")
        al = QVBoxLayout(ai_box)
        eng_row = QHBoxLayout()
        eng_row.addWidget(QLabel("识别引擎:"))
        self.engine_combo = QComboBox()
        self.engine_combo.addItem("AI 人形 (YOLO11-seg + pose + 动漫脸)", "ai")
        self.engine_combo.addItem("经典 SIFT 手动框选模式", "sift")
        if not self.ai_engine.available:
            self.engine_combo.setCurrentIndex(1)
        self.engine_combo.currentIndexChanged.connect(self._on_engine_changed)
        eng_row.addWidget(self.engine_combo, 1)
        al.addLayout(eng_row)

        g1 = QHBoxLayout()
        self.chk_seg = QCheckBox("身体分割")
        self.chk_seg.setChecked(True)
        self.chk_seg.toggled.connect(lambda c: setattr(self.ai_engine, "enable_seg", c))
        self.chk_pose = QCheckBox("17关键点")
        self.chk_pose.setChecked(True)
        self.chk_pose.toggled.connect(lambda c: setattr(self.ai_engine, "enable_pose", c))
        self.chk_anime = QCheckBox("动漫脸兜底")
        self.chk_anime.setChecked(True)
        self.chk_anime.toggled.connect(lambda c: setattr(self.ai_engine, "enable_anime_face", c))
        g1.addWidget(self.chk_seg)
        g1.addWidget(self.chk_pose)
        g1.addWidget(self.chk_anime)
        al.addLayout(g1)

        g2 = QHBoxLayout()
        self.chk_show_skel = QCheckBox("显示骨架")
        self.chk_show_skel.setChecked(False)
        self.chk_show_skel.toggled.connect(lambda c: setattr(self.canvas, "show_skeleton", c))
        self.chk_show_mask = QCheckBox("显示抠图轮廓")
        self.chk_show_mask.setChecked(False)
        self.chk_show_mask.toggled.connect(lambda c: setattr(self.canvas, "show_masks", c))
        self.chk_show_anime = QCheckBox("显示脸框")
        self.chk_show_anime.setChecked(False)
        self.chk_show_anime.toggled.connect(lambda c: setattr(self.canvas, "show_anime_face", c))
        g2.addWidget(self.chk_show_skel)
        g2.addWidget(self.chk_show_mask)
        g2.addWidget(self.chk_show_anime)
        al.addLayout(g2)

        self._add_slider(al, "识别阈值", 15, 75, int(self.ai_engine.conf_threshold * 100), lambda v: setattr(self.ai_engine, "conf_threshold", v / 100.0))

        self.chk_lock_doll = QCheckBox("仅在 AI 抠图人形内形变（背景不动）")
        self.chk_lock_doll.setChecked(True)
        self.chk_lock_doll.toggled.connect(lambda c: setattr(self, "_lock_to_doll", c))
        h_v = QHBoxLayout()
        self.chk_show_boxes = QCheckBox("显示识别框")
        self.chk_show_boxes.setChecked(False)
        self.chk_show_boxes.toggled.connect(lambda c: setattr(self.canvas, "show_boxes", c))
        self.chk_show_head = QCheckBox("显示摸头/脸颊区")
        self.chk_show_head.setChecked(False)
        self.chk_show_head.toggled.connect(lambda c: setattr(self.canvas, "show_head_zones", c))
        al.addWidget(self.chk_lock_doll)
        h_v.addWidget(self.chk_show_boxes)
        h_v.addWidget(self.chk_show_head)
        al.addLayout(h_v)
        pl.addWidget(ai_box)

        # 3) Multi-doll identity list
        doll_box = QGroupBox("多娃娃识别与身份绑定")
        dl = QVBoxLayout(doll_box)
        self.doll_list = QListWidget()
        self.doll_list.setMaximumHeight(112)
        self.doll_list.currentItemChanged.connect(self._on_doll_selection_changed)
        dl.addWidget(self.doll_list)

        drow1 = QHBoxLayout()
        self.btn_bind_ai = QPushButton("💾 记住当前人形")
        self.btn_bind_ai.setObjectName("accentBtn")
        self.btn_bind_ai.clicked.connect(self._on_bind_current_humanoid)
        self.btn_add_doll = QPushButton("手动拉框")
        self.btn_add_doll.clicked.connect(lambda: self._enter_box_mode("register"))
        drow1.addWidget(self.btn_bind_ai, 1)
        drow1.addWidget(self.btn_add_doll)
        dl.addLayout(drow1)

        drow2 = QHBoxLayout()
        self.btn_rename_doll = QPushButton("改名")
        self.btn_rename_doll.clicked.connect(self._on_rename_doll)
        self.btn_del_doll = QPushButton("删除档案")
        self.btn_del_doll.setObjectName("dangerBtn")
        self.btn_del_doll.clicked.connect(self._on_delete_doll)
        self.btn_wipe = QPushButton("清空全部")
        self.btn_wipe.setObjectName("dangerBtn")
        self.btn_wipe.clicked.connect(self._on_wipe_all)
        drow2.addWidget(self.btn_rename_doll)
        drow2.addWidget(self.btn_del_doll)
        drow2.addWidget(self.btn_wipe)
        dl.addLayout(drow2)
        pl.addWidget(doll_box)

        # 4) Interaction mode
        mode_box = QGroupBox("互动模式")
        ml = QVBoxLayout(mode_box)
        mrow = QHBoxLayout()
        self._mode_buttons: Dict[str, QPushButton] = {}
        for key, label in (("smart", "智能"), ("pinch", "捏捏"), ("headpat", "摸头"), ("pat", "拍拍")):
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.clicked.connect(lambda checked, k=key: self._set_mode(k))
            self._mode_buttons[key] = btn
            mrow.addWidget(btn)
        ml.addLayout(mrow)
        self._mode_desc = QLabel("单击=拍拍 · 按住拖=捏捏 · 头顶左右划=摸头")
        self._mode_desc.setStyleSheet("color: #c8bad8; font-size: 11px;")
        ml.addWidget(self._mode_desc)
        self._mode_buttons["smart"].setChecked(True)
        pl.addWidget(mode_box)

        # 5) Anatomy-aware Physics presets & sliders
        phys_box = QGroupBox("人形手感与特效")
        fl = QVBoxLayout(phys_box)
        prow = QHBoxLayout()
        prow.addWidget(QLabel("手感预设:"))
        self.preset_combo = QComboBox()
        self.preset_combo.addItem("写实人形（推荐·刚体+锚点）", "realistic")
        self.preset_combo.addItem("柔和治愈（微弹）", "gentle")
        self.preset_combo.addItem("轻盈灵动（稍大动作）", "lively")
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        prow.addWidget(self.preset_combo, 1)
        fl.addLayout(prow)
        self.sl_freq = self._add_slider(fl, "回弹干脆", 10, 28, int(round(self.physics.spring_freq)), lambda v: setattr(self.physics, "spring_freq", float(v)))
        self.sl_zeta = self._add_slider(fl, "阻尼稳定", 55, 115, int(round(self.physics.damping_ratio * 100)), lambda v: setattr(self.physics, "damping_ratio", v / 100.0))
        self.sl_pull = self._add_slider(fl, "捏脸上限", 8, 36, int(round(self.physics.max_cheek_pull)), lambda v: setattr(self.physics, "max_cheek_pull", float(v)))
        self.sl_motion = self._add_slider(fl, "点头幅度", 40, 160, int(round(self.physics.motion_scale * 100)), lambda v: setattr(self.physics, "motion_scale", v / 100.0))

        fx_row = QHBoxLayout()
        self.chk_particles = QCheckBox("爱心/星光")
        self.chk_particles.setChecked(True)
        self.chk_particles.toggled.connect(lambda c: setattr(self, "_enable_particles", c))
        self.chk_blush = QCheckBox("捏脸脸红")
        self.chk_blush.setChecked(True)
        self.chk_blush.toggled.connect(lambda c: setattr(self, "_enable_blush", c))
        self.chk_sfx = QCheckBox("音效")
        self.chk_sfx.setChecked(False)
        self.chk_sfx.toggled.connect(lambda c: setattr(self.sfx, "enabled", c))
        fx_row.addWidget(self.chk_particles)
        fx_row.addWidget(self.chk_blush)
        fx_row.addWidget(self.chk_sfx)
        fl.addLayout(fx_row)
        pl.addWidget(phys_box)
        pl.addStretch()

        splitter.addWidget(panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)

    def _add_slider(self, layout: QVBoxLayout, label: str, lo: int, hi: int, val: int, on_change) -> QSlider:
        row = QHBoxLayout()
        lbl = QLabel(label)
        lbl.setFixedWidth(58)
        sl = QSlider(Qt.Horizontal)
        sl.setRange(lo, hi)
        sl.setValue(val)
        v_lbl = QLabel(str(val))
        v_lbl.setFixedWidth(28)
        v_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        sl.valueChanged.connect(lambda v: (v_lbl.setText(str(v)), on_change(v)))
        row.addWidget(lbl)
        row.addWidget(sl, 1)
        row.addWidget(v_lbl)
        layout.addLayout(row)
        return sl

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Escape and self.canvas.box_purpose is not None:
            self.canvas.cancel_box_select()
            self._set_status("已取消框选。")
            return
        super().keyPressEvent(event)

    def _set_status(self, text: str) -> None:
        self.status_lbl.setText(text)

    def _on_radius_changed(self, val: int) -> None:
        self.physics.brush_radius = float(val)
        self.canvas.brush_radius = float(val)

    def _on_preset_changed(self, _idx: int) -> None:
        key = self.preset_combo.currentData()
        self.physics.apply_preset(key)
        self.canvas.brush_radius = self.physics.brush_radius
        self.sl_freq.setValue(int(round(self.physics.spring_freq)))
        self.sl_zeta.setValue(int(round(self.physics.damping_ratio * 100)))
        self.sl_pull.setValue(int(round(self.physics.max_cheek_pull)))
        self.sl_motion.setValue(int(round(self.physics.motion_scale * 100)))
        self._set_status(f"已切换手感预设：{self.preset_combo.currentText()}")

    def _on_engine_changed(self, _idx: int) -> None:
        key = self.engine_combo.currentData()
        self._use_ai_engine = (key == "ai" and self.ai_engine.available)
        if key == "ai" and not self.ai_engine.available:
            self._set_status("AI 模型尚未加载，已保持经典 SIFT 模式。")
            self.engine_combo.setCurrentIndex(1)
        else:
            self._set_status("已切换为 AI 人形识别引擎。" if self._use_ai_engine else "已切换为经典 SIFT 模式。")

    def _on_source_changed(self, _idx: int) -> None:
        kind, cam_idx = self.cam_combo.currentData()
        self.btn_pause.setChecked(False)
        self.physics.reset_deformation()
        self.camera.switch_source(cam_idx, demo_mode=(kind == "demo"))
        self.sift_fallback.invalidate_cache()
        self._set_status("已切换到离线演示画面（不调用摄像头）。" if kind == "demo" else f"已切换到本地摄像头 #{cam_idx}。")

    def _on_pause_toggled(self, paused: bool) -> None:
        self.camera.set_paused(paused)
        self.btn_pause.setText("继续实时" if paused else "暂停画面")
        self._set_status("画面已定格。" if paused else "已恢复实时画面。")

    def _on_mirror_toggled(self, mirror: bool) -> None:
        self.camera.mirror = mirror
        self.sift_fallback.invalidate_cache()

    def _set_mode(self, mode: str) -> None:
        self.canvas.mode = mode
        for k, btn in self._mode_buttons.items():
            btn.setChecked(k == mode)
        desc = {
            "smart": "单击=拍拍 · 按住拖=捏捏 · 头顶左右划=摸头",
            "pinch": "按住鼠标拖拽，像软糯麻薯一样拉扯并 Q 弹回弹",
            "headpat": "鼠标划过即可温柔摸头、摇晃并飘爱心",
            "pat": "点击任意部位触发 Q 弹拍拍波纹",
        }
        self._mode_desc.setText(desc.get(mode, ""))

    def _selected_doll_id(self) -> str:
        item = self.doll_list.currentItem()
        return (item.data(Qt.UserRole) or ALL_DOLLS_KEY) if item else ALL_DOLLS_KEY

    def _on_doll_selection_changed(self, current: Optional[QListWidgetItem], _prev) -> None:
        self.canvas.target_doll_id = (current.data(Qt.UserRole) or ALL_DOLLS_KEY) if current else ALL_DOLLS_KEY

    def _refresh_doll_list(self, select_id: Optional[str] = None) -> None:
        prev = select_id if select_id is not None else self._selected_doll_id()
        self.doll_list.blockSignals(True)
        self.doll_list.clear()

        all_item = QListWidgetItem("✦ 全部识别到的人形")
        all_item.setData(Qt.UserRole, ALL_DOLLS_KEY)
        self.doll_list.addItem(all_item)
        sel_item = all_item

        # Saved named profiles
        for p in self.registry.profiles:
            it = QListWidgetItem(f"★ {p.name}（已绑档案）")
            it.setData(Qt.UserRole, p.doll_id)
            b, g, r = p.color_bgr
            it.setForeground(QColor(r, g, b))
            self.doll_list.addItem(it)
            if p.doll_id == prev:
                sel_item = it

        self.doll_list.setCurrentItem(sel_item)
        self.canvas.target_doll_id = sel_item.data(Qt.UserRole)
        self.canvas.profiles_map = {p.doll_id: p for p in self.registry.profiles}
        self.doll_list.blockSignals(False)

    def _sync_auto_list_items(self, dets: List[HumanoidDetection]) -> None:
        """Show both bound doll profiles and live unnamed AI humanoids."""
        det_map = {d.doll_id: d for d in dets}
        existing_auto = {}
        # Update status of bound profiles
        for i in range(1, self.doll_list.count()):
            it = self.doll_list.item(i)
            did = it.data(Qt.UserRole)
            if did and not did.startswith("auto_"):
                prof = self.registry.get_by_id(did)
                if prof:
                    d = det_map.get(did)
                    it.setText(f"★ {prof.name} ({int(d.confidence*100)}%)" if d else f"☆ {prof.name} (未入镜)")
            elif did and did.startswith("auto_"):
                existing_auto[did] = i

        # Refresh unnamed auto humanoids cleanly if set changed
        cur_auto_ids = {d.doll_id for d in dets if d.doll_id.startswith("auto_")}
        if set(existing_auto.keys()) != cur_auto_ids:
            prev_sel = self._selected_doll_id()
            self.doll_list.blockSignals(True)
            for row in sorted(existing_auto.values(), reverse=True):
                self.doll_list.takeItem(row)
            for d in dets:
                if d.doll_id.startswith("auto_"):
                    it = QListWidgetItem(f"● {d.name} ({int(d.confidence*100)}%, {d.source})")
                    it.setData(Qt.UserRole, d.doll_id)
                    b, g, r = d.color_bgr
                    it.setForeground(QColor(r, g, b))
                    self.doll_list.addItem(it)
                    if d.doll_id == prev_sel:
                        self.doll_list.setCurrentItem(it)
            self.doll_list.blockSignals(False)
        else:
            for d in dets:
                if d.doll_id in existing_auto:
                    it = self.doll_list.item(existing_auto[d.doll_id])
                    if it:
                        it.setText(f"● {d.name} ({int(d.confidence*100)}%, {d.source})")

    def _on_bind_current_humanoid(self) -> None:
        """Bind an AI-detected humanoid to a custom name using its exact AI mask!"""
        frame = self._last_raw_frame
        if frame is None:
            return
        with self._det_lock:
            dets = list(self._latest_detections)
        if not dets:
            self._set_status("当前未检测到人形，请等娃娃入镜或调低「识别阈值」。")
            return
        sel_id = self._selected_doll_id()
        target = next((d for d in dets if d.doll_id == sel_id), None)
        if target is None:
            target = dets[0]

        default_name = f"娃娃 #{len(self.registry.profiles) + 1}"
        name, ok = QInputDialog.getText(
            self, "记住当前人形（纯本地保存）", f"为 {target.name} 起个专属名字：", text=default_name
        )
        if not ok:
            return
        prof = self.registry.add_doll(
            name, frame, target.bbox, auto_mask=(target.crop_mask is None), provided_mask=target.crop_mask
        )
        self.ai_engine.invalidate_profile_cache(prof.doll_id)
        self.sift_fallback.invalidate_cache(prof.doll_id)
        self._refresh_doll_list(select_id=prof.doll_id)
        self._set_status(f"已绑定「{prof.name}」的 AI 轮廓特征，下次入镜自动认出！")

    def _enter_box_mode(self, purpose: str) -> None:
        if self._last_raw_frame is None:
            self._set_status("暂无画面。")
            return
        self.canvas.start_box_select(purpose)

    def _on_bbox_selected(self, purpose: str, x: int, y: int, w: int, h: int) -> None:
        frame = self._last_raw_frame
        if frame is None:
            return
        bbox = clamp_bbox((x, y, w, h), frame.shape[1], frame.shape[0])
        if purpose == "register":
            default_name = f"娃娃 #{len(self.registry.profiles) + 1}"
            name, ok = QInputDialog.getText(self, "手动登记新娃娃", "名称：", text=default_name)
            if not ok:
                return
            prof = self.registry.add_doll(name, frame, bbox, auto_mask=True)
            self.ai_engine.invalidate_profile_cache(prof.doll_id)
            self.sift_fallback.invalidate_cache(prof.doll_id)
            self._refresh_doll_list(select_id=prof.doll_id)
            self._set_status(f"已手动登记「{prof.name}」。")

    def _on_rename_doll(self) -> None:
        did = self._selected_doll_id()
        if did == ALL_DOLLS_KEY or did.startswith("auto_"):
            self._set_status("请先点「记住当前人形」绑定档案后再改名。")
            return
        prof = self.registry.get_by_id(did)
        if prof is None:
            return
        new_name, ok = QInputDialog.getText(self, "修改娃娃名称", "新名称：", text=prof.name)
        if ok and new_name.strip():
            self.registry.rename_doll(did, new_name)
            self._refresh_doll_list(select_id=did)

    def _on_delete_doll(self) -> None:
        did = self._selected_doll_id()
        if did == ALL_DOLLS_KEY or did.startswith("auto_"):
            self._set_status("请先选中一个已绑定的娃娃档案。")
            return
        prof = self.registry.get_by_id(did)
        if prof is None:
            return
        if QMessageBox.question(self, "删除档案", f"确定删除「{prof.name}」？") == QMessageBox.Yes:
            self.registry.delete_doll(did)
            self.ai_engine.invalidate_profile_cache(did)
            self.sift_fallback.invalidate_cache(did)
            self._refresh_doll_list(select_id=ALL_DOLLS_KEY)
            self._set_status(f"已删除「{prof.name}」。")

    def _on_wipe_all(self) -> None:
        if QMessageBox.question(self, "清空全部数据", "确定清空 ./dolls_data/ 下所有娃娃档案？") == QMessageBox.Yes:
            self.registry.clear_all()
            self.ai_engine.invalidate_profile_cache()
            self.sift_fallback.invalidate_cache()
            self.physics.reset_deformation()
            self._refresh_doll_list(select_id=ALL_DOLLS_KEY)
            self._set_status("已清空全部本地档案。")

    # ------------------------------------------------------------------
    # Physics callbacks
    # ------------------------------------------------------------------
    def _on_pinch_start(self, fx: float, fy: float, det: Optional[HumanoidDetection] = None) -> None:
        self.physics.start_pinch(fx, fy, det=det)

    def _on_pinch_move(self, fx: float, fy: float, px: float, py: float, det: Optional[HumanoidDetection]) -> None:
        self.physics.update_pinch(fx, fy, px, py, doll_id=det.doll_id if det else None, spawn_fx=self._enable_particles, det=det)

    def _on_pinch_end(self) -> None:
        self.physics.end_pinch()
        self.sfx.play("squish")

    def _on_pat(self, fx: float, fy: float, det: Optional[HumanoidDetection], part: str = "body") -> None:
        self.physics.apply_pat(fx, fy, doll_bbox=det.bbox if det else None, doll_id=det.doll_id if det else None, spawn_fx=self._enable_particles, det=det, part=part)
        self.sfx.play("pat")

    def _on_headpat(self, fx: float, fy: float, vx: float, vy: float, det: Optional[HumanoidDetection]) -> None:
        self.physics.apply_headpat(fx, fy, vx, vy, doll_bbox=det.bbox if det else None, doll_id=det.doll_id if det else None, spawn_fx=self._enable_particles)
        now = time.time()
        if now - self._last_headpat_sfx > 0.35:
            self._last_headpat_sfx = now
            self.sfx.play("headpat")

    # ------------------------------------------------------------------
    # Async AI Worker & Render Loop
    # ------------------------------------------------------------------
    def _trigger_detection(self, frame_bgr: np.ndarray) -> None:
        if self._det_busy:
            return
        self._det_busy = True
        self._last_det_request = time.time()
        frame_copy = frame_bgr.copy()
        profiles_copy = list(self.registry.profiles)
        use_ai = self._use_ai_engine

        def worker() -> None:
            try:
                if use_ai:
                    dets = self.ai_engine.detect(frame_copy, profiles_copy)
                else:
                    raw = self.sift_fallback.detect_dolls(frame_copy, profiles_copy)
                    dets = []
                    for idx, b in enumerate(raw, 1):
                        prof = self.registry.get_by_id(b.doll_id)
                        hb = prof.head_bbox_in(b.bbox) if prof else None
                        ch = prof.cheeks_in(b.bbox) if prof else []
                        dets.append(
                            HumanoidDetection(
                                track_id=idx,
                                doll_id=b.doll_id,
                                name=b.name,
                                bbox=b.bbox,
                                confidence=b.confidence,
                                color_bgr=b.color_bgr,
                                source="sift",
                                crop_mask=b.mask,
                                head_bbox=hb,
                                cheeks=ch,
                            )
                        )
                with self._det_lock:
                    self._latest_detections = dets
            finally:
                self._det_busy = False

        threading.Thread(target=worker, daemon=True).start()

    def _tick(self) -> None:
        if self._closing:
            return
        now = time.time()
        dt = now - self._last_frame_time
        self._last_frame_time = now

        frame = self.camera.get_frame()
        if frame is None:
            self.canvas.error_text = self.camera.last_error
            self.canvas.update()
            return

        self.canvas.error_text = None
        self._last_raw_frame = frame

        interval = 0.08 if (self._use_ai_engine and self.ai_engine.use_cuda) else 0.35
        if self._auto_track and (not self._det_busy) and (now - self._last_det_request >= interval):
            self._trigger_detection(frame)

        with self._det_lock:
            dets = list(self._latest_detections)

        target_id = self.canvas.target_doll_id
        active_dets = dets if target_id == ALL_DOLLS_KEY else [d for d in dets if d.doll_id == target_id]
        self.physics.resize(frame.shape[1], frame.shape[0])
        self.physics.set_region_masks(
            [(d.bbox, d.crop_mask) for d in active_dets],
            enabled=(self._lock_to_doll and bool(active_dets)),
        )

        self.physics.step(dt)
        blush_targets = [(d.doll_id, d.cheeks) for d in active_dets if d.cheeks]

        display = frame
        if self.canvas.show_masks and active_dets:
            display = _overlay_mask_contours(display, dets, target_id)

        rendered = self.physics.render(display, blush_targets=blush_targets, enable_blush=self._enable_blush, detections=active_dets, lock_to_doll=self._lock_to_doll)

        self.canvas.detections = dets
        self.canvas.particles = list(self.physics.particles)
        self.canvas.set_frame_bgr(rendered)
        self._sync_auto_list_items(dets)

        if self._use_ai_engine:
            self.ai_stat_lbl.setText(
                f"CUDA · {self.ai_engine.last_inference_ms:.0f}ms · 人形 {len(dets)}"
                if self.ai_engine.use_cuda
                else f"CPU · {self.ai_engine.last_inference_ms:.0f}ms · 人形 {len(dets)}"
            )
        else:
            self.ai_stat_lbl.setText(f"经典 SIFT · 目标 {len(dets)}")

    def closeEvent(self, event) -> None:
        self._closing = True
        self._timer.stop()
        self.camera.stop()
        super().closeEvent(event)
