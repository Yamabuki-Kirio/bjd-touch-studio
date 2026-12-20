"""
physics_canvas.py
-----------------
Anatomy-aware BJD / humanoid interactive physics engine (v2).

Unlike a generic soft-body jelly/water mesh, a person / BJD has real structure:
1. Rigid Head & Body Pivot Kinematics (for headpat, pat, shoulder pat):
   - Head tilts/nods smoothly as a solid unit around the anatomical neck pivot
     (eyes, nose, mouth, and face-up stay razor-sharp — zero melting/warping!).
   - Shoulder/body pats trigger a crisp damped upper-body lean and subtle bob.
   - Near-critical damping eliminates sloppy water/pudding jiggle.
2. Anchored Cheek Pinch (for cheek squish/pull ONLY):
   - Uses a compact Wendland C2 radial bump strictly capped by a soft `tanh`
     resistance curve (feels like pinching real cheek flesh/soft silicone, never
     stretchy slime).
   - Pins eyes, nose bridge, and inner-face landmarks rigidly so pulling a
     cheek never distorts the eyes or melts the face!
3. Smooth Background Freeze:
   - Restricts rigid/local motion inside the detected AI humanoid silhouette
     mask so walls and stands stay still.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class Particle:
    kind: str  # "heart" | "sparkle" | "ring"
    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    size: float
    color_rgb: Tuple[int, int, int]


@dataclass
class _DollRigidState:
    """Critically/slightly-underdamped rigid kinematics for a single doll."""

    # Head tilt around neck pivot (radians)
    head_angle: float = 0.0
    head_angle_v: float = 0.0
    # Head vertical nod/press around neck pivot (pixels, + = down)
    head_nod: float = 0.0
    head_nod_v: float = 0.0
    # Subtle whole-body lean around bottom/hip pivot (radians)
    body_angle: float = 0.0
    body_angle_v: float = 0.0
    # Subtle body vertical bob on tap (pixels, + = down)
    body_bob: float = 0.0
    body_bob_v: float = 0.0
    # Blush level (0..1)
    blush: float = 0.0


@dataclass
class _CheekPinchState:
    """One localized elastic cheek pinch with natural resistance & snap-back."""

    active: bool = False
    doll_id: Optional[str] = None
    anchor_x: float = 0.0
    anchor_y: float = 0.0
    cur_dx: float = 0.0
    cur_dy: float = 0.0
    vel_x: float = 0.0
    vel_y: float = 0.0
    target_dx: float = 0.0
    target_dy: float = 0.0
    radius: float = 38.0
    # Feature anchor points (eyes, nose bridge) that stay rigidly pinned
    protect_points: List[Tuple[float, float, float]] = field(default_factory=list)
    # Bounding region of the active doll to keep background locked
    doll_bbox: Optional[Tuple[int, int, int, int]] = None
    head_bbox: Optional[Tuple[int, int, int, int]] = None


def _step_spring(pos: float, vel: float, target: float, freq: float, zeta: float, dt: float) -> Tuple[float, float]:
    """
    Analytical-style semi-implicit spring with natural frequency `freq` (rad/s)
    and damping ratio `zeta` (1.0 = critically damped, 0.8 = crisp tiny bounce).
    """
    acc = (freq * freq) * (target - pos) - (2.0 * zeta * freq) * vel
    vel += acc * dt
    pos += vel * dt
    if abs(pos - target) < 1e-4 and abs(vel) < 1e-3:
        return target, 0.0
    return pos, vel


def _wendland_c2(dist_norm: np.ndarray) -> np.ndarray:
    """Compactly supported C2 smooth radial kernel: 1 at center, 0 for r >= 1."""
    r = np.clip(dist_norm, 0.0, 1.0)
    t = 1.0 - r
    return (t * t * t * t) * (4.0 * r + 1.0)


def _soft_cap(dx: float, dy: float, max_pull: float) -> Tuple[float, float]:
    """Soft asymptotic tanh resistance curve — harder to pull past natural limit."""
    mag = math.hypot(dx, dy)
    if mag < 1e-5 or max_pull <= 1e-5:
        return 0.0, 0.0
    capped = max_pull * math.tanh(mag / max_pull)
    scale = capped / mag
    return dx * scale, dy * scale


def _extract_protect_points(det) -> List[Tuple[float, float, float]]:
    """
    Collect rigid facial landmarks (eyes, nose bridge, mouth center) that should
    NOT smear or stretch when pinching a cheek.
    Returns list of (x, y, protect_radius).
    """
    pts: List[Tuple[float, float, float]] = []
    if det is None:
        return pts

    # Prefer YOLO11-pose eye/nose keypoints when visible
    kps = getattr(det, "keypoints", None)
    if kps is not None and kps.shape == (17, 3):
        l_eye, r_eye, nose = kps[1], kps[2], kps[0]
        base_r = 18.0
        if l_eye[2] > 0.28 and r_eye[2] > 0.28:
            base_r = max(12.0, math.hypot(r_eye[0] - l_eye[0], r_eye[1] - l_eye[1]) * 0.42)
        if l_eye[2] > 0.28:
            pts.append((float(l_eye[0]), float(l_eye[1]), base_r))
        if r_eye[2] > 0.28:
            pts.append((float(r_eye[0]), float(r_eye[1]), base_r))
        if nose[2] > 0.28:
            pts.append((float(nose[0]), float(nose[1]), base_r * 0.68))

    # Also protect the upper-center eye/bridge band of anime_face_bbox
    af = getattr(det, "anime_face_bbox", None)
    if af is not None:
        fx, fy, fw, fh = af
        pts.append((fx + fw * 0.30, fy + fh * 0.44, max(12.0, fw * 0.22)))
        pts.append((fx + fw * 0.70, fy + fh * 0.44, max(12.0, fw * 0.22)))
        pts.append((fx + fw * 0.50, fy + fh * 0.56, max(10.0, fw * 0.16)))
        # Mouth center gently anchored so lips don't tear sideways
        pts.append((fx + fw * 0.50, fy + fh * 0.80, max(9.0, fw * 0.14)))
    return pts


def _extract_pivots(det) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    """
    Return (neck_pivot, body_pivot, head_center) in frame coordinates.
    """
    bx, by, bw, bh = det.bbox
    body_pivot = (bx + bw * 0.5, by + bh * 0.92)

    head_bbox = det.head_bbox or (bx + bw * 0.15, by, bw * 0.70, bh * 0.42)
    hx, hy, hw, hh = head_bbox
    head_center = (hx + hw * 0.5, hy + hh * 0.45)

    # Neck pivot from pose shoulders if available, otherwise bottom of head/anime face
    neck_pivot = (hx + hw * 0.5, hy + hh * 0.96)
    kps = getattr(det, "keypoints", None)
    if kps is not None and kps.shape == (17, 3):
        ls, rs = kps[5], kps[6]
        if ls[2] > 0.30 and rs[2] > 0.30:
            neck_pivot = (float(ls[0] + rs[0]) * 0.5, float(ls[1] + rs[1]) * 0.5 - max(4.0, hh * 0.04))
    af = getattr(det, "anime_face_bbox", None)
    if af is not None and (kps is None or kps[5, 2] <= 0.30 or kps[6, 2] <= 0.30):
        neck_pivot = (af[0] + af[2] * 0.5, af[1] + af[3] * 1.05)

    return neck_pivot, body_pivot, head_center


class PhysicsEngine:
    """
    Human-feeling anatomical physics engine for BJD / humanoid figures.
    Provides crisp rigid headpat/pat/shoulder-pat + anchored local cheek pinch.
    """

    def __init__(self, frame_w: int = 800, frame_h: int = 560):
        self.frame_w = 0
        self.frame_h = 0

        # Tunable anatomy-feel parameters (defaults = crisp, realistic humanoid!)
        self.spring_freq: float = 17.5      # rad/s (higher = snappier reset)
        self.damping_ratio: float = 0.86    # ~1.0 = no jelly wobble, 0.80-0.90 = natural tactile snap
        self.max_cheek_pull: float = 20.0   # pixels (natural skin/silicone cheek limit)
        self.motion_scale: float = 1.0      # multiplier for headpat/pat rigid angle & nod
        self.brush_radius: float = 42.0     # tight cheek pinch radius (NOT a giant smudge!)

        # Per-doll rigid states & localized cheek pinch
        self._rigid: Dict[str, _DollRigidState] = {}
        self._pinch = _CheekPinchState()
        self._pinch_grab_start: Tuple[float, float] = (0.0, 0.0)
        # Keep brief fading copy of recent pinch so release snaps smoothly on the doll
        self._last_pinch_mask: Optional[np.ndarray] = None

        # Precomputed pixel coordinate grids for fast single-pass remap
        self.base_x = np.zeros((1, 1), dtype=np.float32)
        self.base_y = np.zeros((1, 1), dtype=np.float32)

        # Compatibility attributes for UI reading particles/blush
        self.particles: List[Particle] = []
        self.blush_levels: Dict[str, float] = {}

        # Preset metadata
        self.preset_name = "realistic"
        self.resize(frame_w, frame_h)

    def apply_preset(self, preset: str) -> None:
        self.preset_name = preset
        if preset == "realistic":
            self.spring_freq = 18.5
            self.damping_ratio = 0.90
            self.max_cheek_pull = 18.0
            self.motion_scale = 0.95
            self.brush_radius = 40.0
        elif preset == "gentle":
            self.spring_freq = 14.5
            self.damping_ratio = 0.82
            self.max_cheek_pull = 24.0
            self.motion_scale = 1.15
            self.brush_radius = 48.0
        elif preset == "lively":
            self.spring_freq = 16.0
            self.damping_ratio = 0.68
            self.max_cheek_pull = 28.0
            self.motion_scale = 1.35
            self.brush_radius = 50.0

    def resize(self, frame_w: int, frame_h: int) -> None:
        if frame_w <= 0 or frame_h <= 0:
            return
        if frame_w == self.frame_w and frame_h == self.frame_h:
            return
        self.frame_w = int(frame_w)
        self.frame_h = int(frame_h)
        bx, by = np.meshgrid(
            np.arange(self.frame_w, dtype=np.float32),
            np.arange(self.frame_h, dtype=np.float32),
        )
        self.base_x = bx
        self.base_y = by

    def reset_deformation(self) -> None:
        self._rigid.clear()
        self._pinch = _CheekPinchState()
        self.blush_levels.clear()
        self.particles.clear()

    def _get_rigid(self, doll_id: str) -> _DollRigidState:
        st = self._rigid.get(doll_id)
        if st is None:
            st = _DollRigidState()
            self._rigid[doll_id] = st
        return st

    def boost_blush(self, doll_id: str, amount: float) -> None:
        st = self._get_rigid(doll_id)
        st.blush = min(1.0, st.blush + amount)
        self.blush_levels[doll_id] = st.blush

    # Compatibility no-op (masks are passed directly in render() per doll)
    def set_region_masks(self, boxes_and_masks, enabled: bool) -> None:
        pass

    # ------------------------------------------------------------------
    # Interactive Humanoid Gestures
    # ------------------------------------------------------------------
    def start_pinch(self, x: float, y: float, det=None) -> None:
        self._pinch_grab_start = (x, y)
        p = self._pinch
        p.active = True
        p.anchor_x = x
        p.anchor_y = y
        p.target_dx = 0.0
        p.target_dy = 0.0
        p.doll_id = det.doll_id if det is not None else None
        p.doll_bbox = det.bbox if det is not None else None
        p.head_bbox = det.head_bbox if det is not None else None

        # Auto-size cheek pinch radius tightly relative to head/face size
        if det is not None and getattr(det, "anime_face_bbox", None) is not None:
            fw = det.anime_face_bbox[2]
            p.radius = max(24.0, min(self.brush_radius * 1.15, fw * 0.42))
        elif det is not None and det.head_bbox is not None:
            hw = det.head_bbox[2]
            p.radius = max(24.0, min(self.brush_radius * 1.15, hw * 0.36))
        else:
            p.radius = max(24.0, self.brush_radius)

        p.protect_points = _extract_protect_points(det)

    def update_pinch(
        self,
        cur_x: float,
        cur_y: float,
        prev_x: float,
        prev_y: float,
        doll_id: Optional[str] = None,
        spawn_fx: bool = True,
        det=None,
    ) -> None:
        p = self._pinch
        if not p.active:
            self.start_pinch(prev_x, prev_y, det=det)

        raw_dx = cur_x - self._pinch_grab_start[0]
        raw_dy = cur_y - self._pinch_grab_start[1]

        # Scale max pull naturally by face size when known
        max_pull = self.max_cheek_pull
        if det is not None and getattr(det, "anime_face_bbox", None) is not None:
            max_pull = min(max_pull, max(12.0, det.anime_face_bbox[2] * 0.22))

        tdx, tdy = _soft_cap(raw_dx, raw_dy, max_pull)
        p.target_dx = tdx
        p.target_dy = tdy

        # Very subtle head turn following the pull direction (feels connected to a real neck!)
        active_id = p.doll_id or doll_id
        if active_id:
            st = self._get_rigid(active_id)
            st.head_angle_v += math.radians(max(-10.0, min(10.0, (cur_x - prev_x) * 0.45))) * self.motion_scale
            self.boost_blush(active_id, 0.04)

        if spawn_fx and math.hypot(cur_x - prev_x, cur_y - prev_y) > 3.5 and random.random() < 0.14:
            self.spawn_sparkle(cur_x, cur_y, count=1)

    def end_pinch(self) -> None:
        p = self._pinch
        p.active = False
        p.target_dx = 0.0
        p.target_dy = 0.0

    def apply_pat(
        self,
        x: float,
        y: float,
        doll_bbox: Optional[Tuple[int, int, int, int]] = None,
        doll_id: Optional[str] = None,
        spawn_fx: bool = True,
        det=None,
        part: str = "body",
    ) -> None:
        """
        Crisp rigid tap impulse:
        - Head tap -> clean downward nod + tiny head tilt away from tap side
        - Shoulder / body tap -> slight upper-body lean + crisp settle
        Zero soggy water/crater deformation!
        """
        if doll_id is None:
            return
        st = self._get_rigid(doll_id)
        ms = self.motion_scale
        bbox = doll_bbox or (det.bbox if det is not None else None)
        cx = (bbox[0] + bbox[2] * 0.5) if bbox else x
        side = 1.0 if x >= cx else -1.0  # tap on right -> leans slightly left

        if part in ("head", "cheek"):
            # Gentle polite head nod
            st.head_nod_v += 360.0 * ms
            st.head_angle_v += math.radians(-side * 105.0) * ms
            st.body_bob_v += 110.0 * ms
            self.boost_blush(doll_id, 0.24)
        elif part == "shoulder":
            # Shoulder tap -> gentle side lean
            st.body_angle_v += math.radians(-side * 78.0) * ms
            st.head_angle_v += math.radians(-side * 55.0) * ms
            st.body_bob_v += 190.0 * ms
            self.boost_blush(doll_id, 0.12)
        else:
            st.body_bob_v += 240.0 * ms
            st.body_angle_v += math.radians(-side * 52.0) * ms
            st.head_nod_v += 150.0 * ms
            self.boost_blush(doll_id, 0.08)

        if spawn_fx:
            self.spawn_ring(x, y)
            self.spawn_sparkle(x, y, count=3)
            if part in ("head", "cheek") and random.random() < 0.72:
                self.spawn_heart(x + random.uniform(-12, 12), y - 10, count=1)

    def apply_headpat(
        self,
        x: float,
        y: float,
        vx: float,
        vy: float,
        doll_bbox: Optional[Tuple[int, int, int, int]] = None,
        doll_id: Optional[str] = None,
        spawn_fx: bool = True,
    ) -> None:
        """
        Gentle real headpat: whole head follows the palm sweep with a soft,
        rigid side tilt + cozy downward press around the neck pivot.
        """
        if doll_id is None:
            return
        st = self._get_rigid(doll_id)
        ms = self.motion_scale
        # Smooth lateral sway matching petting hand direction
        sway_impulse = max(-110.0, min(110.0, vx * 4.6))
        st.head_angle_v += math.radians(sway_impulse) * ms
        st.head_nod_v += (140.0 + min(140.0, abs(vx) * 4.5)) * ms
        st.body_angle_v += math.radians(sway_impulse * 0.22) * ms
        self.boost_blush(doll_id, 0.06)

        if spawn_fx and random.random() < 0.28:
            self.spawn_heart(x + random.uniform(-20, 20), y - 12, count=1)
        if spawn_fx and random.random() < 0.16:
            self.spawn_sparkle(x + random.uniform(-22, 22), y + random.uniform(-8, 8), count=1)

    # ------------------------------------------------------------------
    # Particles
    # ------------------------------------------------------------------
    def spawn_heart(self, x: float, y: float, count: int = 1) -> None:
        for _ in range(count):
            self.particles.append(
                Particle(
                    kind="heart",
                    x=x + random.uniform(-8, 8),
                    y=y + random.uniform(-6, 6),
                    vx=random.uniform(-18, 18),
                    vy=random.uniform(-68, -38),
                    life=0.0,
                    max_life=random.uniform(0.75, 1.2),
                    size=random.uniform(10, 15),
                    color_rgb=random.choice([(255, 128, 168), (255, 155, 195), (255, 105, 150)]),
                )
            )

    def spawn_sparkle(self, x: float, y: float, count: int = 3) -> None:
        for _ in range(count):
            ang = random.uniform(0, 2 * math.pi)
            spd = random.uniform(30, 82)
            self.particles.append(
                Particle(
                    kind="sparkle",
                    x=x,
                    y=y,
                    vx=math.cos(ang) * spd,
                    vy=math.sin(ang) * spd - 12.0,
                    life=0.0,
                    max_life=random.uniform(0.32, 0.58),
                    size=random.uniform(5.5, 10.0),
                    color_rgb=random.choice([(255, 240, 175), (255, 210, 240), (195, 240, 255)]),
                )
            )

    def spawn_ring(self, x: float, y: float) -> None:
        self.particles.append(
            Particle(
                kind="ring",
                x=x,
                y=y,
                vx=0.0,
                vy=0.0,
                life=0.0,
                max_life=0.38,
                size=14.0,
                color_rgb=(255, 195, 225),
            )
        )

    # ------------------------------------------------------------------
    # Simulation Step
    # ------------------------------------------------------------------
    def step(self, dt: float) -> None:
        dt = max(0.001, min(0.035, float(dt)))
        freq = self.spring_freq
        zeta = self.damping_ratio

        # Step rigid springs for every doll (natural neck & torso limits!)
        max_head_ang = math.radians(5.8 * self.motion_scale)
        max_body_ang = math.radians(3.4 * self.motion_scale)
        max_nod = 14.0 * self.motion_scale
        max_bob = 9.0 * self.motion_scale

        for did, st in list(self._rigid.items()):
            st.head_angle, st.head_angle_v = _step_spring(st.head_angle, st.head_angle_v, 0.0, freq * 0.62, zeta, dt)
            st.head_nod, st.head_nod_v = _step_spring(st.head_nod, st.head_nod_v, 0.0, freq * 0.68, max(0.76, zeta), dt)
            st.body_angle, st.body_angle_v = _step_spring(st.body_angle, st.body_angle_v, 0.0, freq * 0.56, min(1.05, zeta + 0.08), dt)
            st.body_bob, st.body_bob_v = _step_spring(st.body_bob, st.body_bob_v, 0.0, freq * 0.64, max(0.80, zeta), dt)

            # Enforce human anatomical limits
            st.head_angle = max(-max_head_ang, min(max_head_ang, st.head_angle))
            st.body_angle = max(-max_body_ang, min(max_body_ang, st.body_angle))
            st.head_nod = max(-max_nod * 0.4, min(max_nod, st.head_nod))
            st.body_bob = max(-max_bob * 0.3, min(max_bob, st.body_bob))

            st.blush = max(0.0, st.blush - dt * 0.24)
            if st.blush > 0.01:
                self.blush_levels[did] = st.blush
            else:
                self.blush_levels.pop(did, None)

        # Step localized cheek pinch spring (very crisp flesh snap-back!)
        p = self._pinch
        if p.active:
            p.cur_dx, p.vel_x = _step_spring(p.cur_dx, p.vel_x, p.target_dx, freq * 1.45, 0.92, dt)
            p.cur_dy, p.vel_y = _step_spring(p.cur_dy, p.vel_y, p.target_dy, freq * 1.45, 0.92, dt)
        else:
            p.cur_dx, p.vel_x = _step_spring(p.cur_dx, p.vel_x, 0.0, freq * 1.35, max(0.76, zeta), dt)
            p.cur_dy, p.vel_y = _step_spring(p.cur_dy, p.vel_y, 0.0, freq * 1.35, max(0.76, zeta), dt)

        # Step particles
        alive: List[Particle] = []
        for pt in self.particles:
            pt.life += dt
            if pt.life < pt.max_life:
                pt.x += pt.vx * dt
                pt.y += pt.vy * dt
                if pt.kind == "heart":
                    pt.x += math.sin(pt.life * 6.5) * 14.0 * dt
                elif pt.kind == "sparkle":
                    pt.vx *= 0.92
                    pt.vy *= 0.92
                alive.append(pt)
        self.particles = alive

    # ------------------------------------------------------------------
    # Rendering (single-pass sharp inverse remap + blush!)
    # ------------------------------------------------------------------
    def _has_any_motion(self, dets: list) -> bool:
        p = self._pinch
        if abs(p.cur_dx) > 0.15 or abs(p.cur_dy) > 0.15:
            return True
        for d in dets:
            st = self._rigid.get(d.doll_id)
            if st is None:
                continue
            if (
                abs(st.head_angle) > 0.0015
                or abs(st.body_angle) > 0.0015
                or abs(st.head_nod) > 0.15
                or abs(st.body_bob) > 0.15
            ):
                return True
        return False

    def render(
        self,
        frame_bgr: np.ndarray,
        blush_targets: Optional[List[Tuple[str, List[Tuple[float, float, float]]]]] = None,
        enable_blush: bool = True,
        detections: Optional[list] = None,
        lock_to_doll: bool = True,
    ) -> np.ndarray:
        fh, fw = frame_bgr.shape[:2]
        if fh != self.frame_h or fw != self.frame_w:
            self.resize(fw, fh)

        out = frame_bgr
        # 1. Soft rosy cheek blush overlay
        if enable_blush and blush_targets and self.blush_levels:
            out = out.copy()
            for doll_id, cheeks in blush_targets:
                level = self.blush_levels.get(doll_id, 0.0)
                if level <= 0.02:
                    continue
                alpha_max = 0.40 * level
                for cx, cy, r in cheeks:
                    rad = int(max(8, r))
                    x1, y1 = max(0, int(cx) - rad), max(0, int(cy) - rad)
                    x2, y2 = min(fw, int(cx) + rad), min(fh, int(cy) + rad)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    roi = out[y1:y2, x1:x2].astype(np.float32)
                    yy, xx = np.ogrid[y1:y2, x1:x2]
                    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
                    glow = np.exp(-d2 / (2.0 * (rad * 0.48) ** 2)) * alpha_max
                    pink = np.array([155.0, 125.0, 255.0], dtype=np.float32)
                    out[y1:y2, x1:x2] = np.clip(roi * (1.0 - glow[:, :, None]) + pink * glow[:, :, None], 0, 255).astype(np.uint8)

        dets = detections or []
        if not self._has_any_motion(dets):
            return out

        # 2. Compute exact single-pass inverse remap coordinates strictly per ROI
        map_x = self.base_x.copy()
        map_y = self.base_y.copy()

        # Apply rigid head & upper-body kinematics per detected doll
        for det in dets:
            st = self._rigid.get(det.doll_id)
            if st is None:
                continue
            if (
                abs(st.head_angle) <= 0.0015
                and abs(st.body_angle) <= 0.0015
                and abs(st.head_nod) <= 0.15
                and abs(st.body_bob) <= 0.15
            ):
                continue

            bx, by, bw, bh = det.bbox
            pad = 22
            rx1, ry1 = max(0, bx - pad), max(0, by - pad)
            rx2, ry2 = min(fw, bx + bw + pad), min(fh, by + bh + pad)
            rw, rh = rx2 - rx1, ry2 - ry1
            if rw <= 4 or rh <= 4:
                continue

            xs = self.base_x[ry1:ry2, rx1:rx2]
            ys = self.base_y[ry1:ry2, rx1:rx2]

            neck_p, body_p, _head_c = _extract_pivots(det)

            # Build smooth foreground mask (keeps background wall 100% locked!)
            fg = np.ones((rh, rw), dtype=np.float32)
            if lock_to_doll:
                local_m = getattr(det, "crop_mask", None)
                canvas_m = np.zeros((rh, rw), dtype=np.float32)
                ox, oy = bx - rx1, by - ry1
                if local_m is not None and local_m.size > 0:
                    resized = cv2.resize(local_m, (bw, bh), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
                    # Gentle feather around silhouette edge so rigid tilt has zero harsh tear
                    k = max(5, int(min(bw, bh) * 0.03) | 1)
                    resized = cv2.dilate(resized, np.ones((k, k), np.uint8), iterations=1)
                    resized = cv2.GaussianBlur(resized, (0, 0), sigmaX=max(4.0, min(bw, bh) * 0.025))
                    canvas_m[oy : oy + bh, ox : ox + bw] = np.clip(resized, 0.0, 1.0)
                else:
                    yy, xx = np.ogrid[:bh, :bw]
                    nx = (xx - bw * 0.5) / max(1.0, bw * 0.48)
                    ny = (yy - bh * 0.5) / max(1.0, bh * 0.50)
                    oval = np.clip((1.05 - np.sqrt(nx * nx + ny * ny)) / 0.24, 0.0, 1.0).astype(np.float32)
                    canvas_m[oy : oy + bh, ox : ox + bw] = oval
                fg = canvas_m

            # Smooth vertical anatomical weight: 1.0 on head (above neck), smooth fade across neck/shoulders
            neck_band = max(24.0, bh * 0.14)
            head_w = np.clip((neck_p[1] + neck_band * 0.45 - ys) / neck_band, 0.0, 1.0)
            head_w = head_w * head_w * (3.0 - 2.0 * head_w)  # smoothstep

            # Body weight: fades smoothly to 0 near bottom feet/base so doll stays planted on desk!
            body_band = max(28.0, bh * 0.22)
            body_w = np.clip((body_p[1] - ys) / body_band, 0.0, 1.0)
            body_w = body_w * body_w * (3.0 - 2.0 * body_w)

            # Combined rigid inverse transform around neck + body pivots
            # Head tilt (sharp rigid rotation — zero warping of eyes/nose!)
            ha = -st.head_angle * head_w * fg
            ch, sh = np.cos(ha), np.sin(ha)
            rx = xs - neck_p[0]
            ry = ys - neck_p[1]
            sx = neck_p[0] + rx * ch - ry * sh
            sy = neck_p[1] + rx * sh + ry * ch - (st.head_nod * head_w * fg)

            # Upper-body lean around hip/desk pivot
            ba = -st.body_angle * body_w * fg
            cb, sb = np.cos(ba), np.sin(ba)
            brx = sx - body_p[0]
            bry = sy - body_p[1]
            sx = body_p[0] + brx * cb - bry * sb
            sy = body_p[1] + brx * sb + bry * cb - (st.body_bob * body_w * fg)

            map_x[ry1:ry2, rx1:rx2] = sx
            map_y[ry1:ry2, rx1:rx2] = sy

        # 3. Apply localized, eye/nose-anchored cheek pinch (NO slime/water ripples!)
        p = self._pinch
        if abs(p.cur_dx) > 0.15 or abs(p.cur_dy) > 0.15:
            rad = max(18.0, p.radius)
            x1 = max(0, int(p.anchor_x - rad - 4))
            y1 = max(0, int(p.anchor_y - rad - 4))
            x2 = min(fw, int(p.anchor_x + rad + 4))
            y2 = min(fh, int(p.anchor_y + rad + 4))
            if x2 > x1 and y2 > y1:
                px = self.base_x[y1:y2, x1:x2]
                py = self.base_y[y1:y2, x1:x2]
                dist_n = np.hypot(px - p.anchor_x, py - p.anchor_y) / rad
                w = _wendland_c2(dist_n).astype(np.float32)

                # Anchor eyes, nose bridge & mouth so pinching cheek NEVER melts facial features!
                for lx, ly, lr in p.protect_points:
                    ld = np.hypot(px - lx, py - ly) / max(8.0, lr)
                    # 0 inside landmark core, smooth rise to 1 outside `lr * 1.45`
                    pin = np.clip((ld - 0.35) / 1.10, 0.0, 1.0)
                    pin = pin * pin * (3.0 - 2.0 * pin)
                    w *= pin

                # Apply cheek inverse pull on top of current map
                map_x[y1:y2, x1:x2] -= w * float(p.cur_dx)
                map_y[y1:y2, x1:x2] -= w * float(p.cur_dy)

        return cv2.remap(
            out,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
