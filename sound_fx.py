"""
sound_fx.py
-----------
100% offline synthesized cute sound effects (boop / pat / squish / headpat).
Uses only Python stdlib (`math`, `struct`, `wave`, `winsound` on Windows).
Generates small temporary WAV files inside `./assets_sfx/` once locally.
"""

from __future__ import annotations

import math
import struct
import sys
import wave
from pathlib import Path

SFX_DIR = Path(__file__).parent / "assets_sfx"


def _write_wav(path: Path, samples: list[float], sample_rate: int = 22050) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for s in samples:
            v = max(-1.0, min(1.0, s))
            frames.extend(struct.pack("<h", int(v * 32767)))
        wf.writeframes(bytes(frames))


def _ensure_sfx_files() -> dict[str, Path]:
    sr = 22050
    files = {
        "pat": SFX_DIR / "pat.wav",
        "squish": SFX_DIR / "squish.wav",
        "headpat": SFX_DIR / "headpat.wav",
    }

    if not files["pat"].exists():
        # Soft bouncy boop
        dur = 0.11
        n = int(sr * dur)
        samples = []
        phase = 0.0
        for i in range(n):
            t = i / sr
            p = i / n
            freq = 360.0 + 260.0 * math.sin(p * math.pi * 0.85)
            phase += 2.0 * math.pi * freq / sr
            env = math.sin(p * math.pi) ** 0.7 * (1.0 - 0.5 * p)
            samples.append(0.32 * env * math.sin(phase))
        _write_wav(files["pat"], samples, sr)

    if not files["squish"].exists():
        # Cute upward stretch chirp
        dur = 0.14
        n = int(sr * dur)
        samples = []
        phase = 0.0
        for i in range(n):
            p = i / n
            freq = 280.0 + 380.0 * (p ** 1.4)
            phase += 2.0 * math.pi * freq / sr
            env = math.sin(p * math.pi) * 0.25
            samples.append(env * (0.75 * math.sin(phase) + 0.25 * math.sin(phase * 2)))
        _write_wav(files["squish"], samples, sr)

    if not files["headpat"].exists():
        # Gentle soft chime
        dur = 0.16
        n = int(sr * dur)
        samples = []
        for i in range(n):
            t = i / sr
            p = i / n
            env = math.exp(-p * 5.0) * math.sin(min(1.0, p * 8.0) * math.pi * 0.5)
            s = 0.18 * env * (math.sin(2 * math.pi * 660 * t) + 0.5 * math.sin(2 * math.pi * 990 * t))
            samples.append(s)
        _write_wav(files["headpat"], samples, sr)

    return files


class SoundFX:
    """Offline asynchronous sound player (Windows `winsound`, safe no-op elsewhere)."""

    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self._files: dict[str, Path] = {}
        try:
            self._files = _ensure_sfx_files()
        except OSError:
            self._files = {}

    def play(self, kind: str) -> None:
        if not self.enabled or sys.platform != "win32":
            return
        path = self._files.get(kind)
        if path is None or not path.exists():
            return
        try:
            import winsound
            winsound.PlaySound(
                str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT
            )
        except RuntimeError:
            pass
