"""
Synthetic sensing conditions
============================
* WeatherEngine – fog, haze, Gaussian defocus blur and low luminance applied
  to any frame *before* detection (adverse-condition robustness objective).
* SensorEngine  – simulated thermal (white-hot / ironbow / rainbow) and
  night-vision rendering using OpenCV false-colour maps.

IMPORTANT: the thermal modes are a *pseudo-thermal visual simulation*. They
re-map visible-light brightness, they are not radiometric temperature data.
Use them to study how a detector copes with the thermal image domain, and use
real IR footage (e.g. Anti-UAV thermal sequences) for genuine evaluation.
"""
from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np

from config import settings as cfg


class WeatherEngine:
    def __init__(self, seed: int = 3):
        self.rng = np.random.default_rng(seed)
        self._fog_cache: dict = {}
        self._t = 0

    # -- drifting fog density map ------------------------------------------
    def _fog_noise(self, h: int, w: int) -> np.ndarray:
        key = (h, w)
        if key not in self._fog_cache:
            acc = np.zeros((h, 2 * w), np.float32)
            amp, tot = 1.0, 0.0
            for o in range(4):
                cell = max(8, 220 // (2 ** o))
                small = self.rng.random((h // cell + 2, 2 * w // cell + 2)).astype(np.float32)
                acc += amp * cv2.resize(small, (2 * w, h), interpolation=cv2.INTER_CUBIC)
                tot += amp
                amp *= 0.5
            self._fog_cache[key] = np.clip(acc / tot, 0, 1)
        return self._fog_cache[key]

    def apply(self, frame: np.ndarray, fog: float = 0.0, haze: float = 0.0,
              blur: float = 0.0, lowlight: float = 0.0) -> np.ndarray:
        if max(fog, haze, blur, lowlight) <= 0.001:
            return frame
        h, w = frame.shape[:2]
        out = frame.astype(np.float32)

        if blur > 0:  # defocus / lens smear
            k = int(blur * 8) * 2 + 1
            if k > 1:
                out = cv2.GaussianBlur(out, (k, k), 0)

        if fog > 0:  # patchy drifting fog bank
            self._t += 1
            off = int(self._t * 0.6) % w
            n = self._fog_noise(h, w)[:, off:off + w][..., None]
            a = np.clip(fog * (0.35 + 0.75 * n), 0.0, 0.92)
            out = out * (1 - a) + np.array([214, 212, 208], np.float32) * a

        if haze > 0:  # uniform veil + contrast collapse
            out = out * (1 - 0.45 * haze) + np.array([200, 190, 170], np.float32) * 0.45 * haze
            out = (out - 128.0) * (1 - 0.35 * haze) + 128.0

        if lowlight > 0:  # dusk / night: gamma + sensor noise
            out = 255.0 * np.power(np.clip(out / 255.0, 0, 1), 1.0 + 2.0 * lowlight)
            out *= (1 - 0.5 * lowlight)
            out += self.rng.normal(0, 6 * lowlight, out.shape[:2]).astype(np.float32)[..., None]

        return np.clip(out, 0, 255).astype(np.uint8)


def visibility(fog: float, haze: float, blur: float, lowlight: float, sensor: str = "EO VISIBLE") -> float:
    """Scalar 0.15..1.0 used by the simulated detector to degrade confidence.

    Thermal ignores darkness entirely but is still hurt by fog; night vision
    recovers most (not all) of the low-light penalty at the cost of grain.
    """
    if sensor.startswith("THERMAL"):
        v = 1.0 - (0.35 * fog + 0.20 * haze + 0.15 * blur) - 0.04
    elif sensor == "NIGHT VISION":
        v = 1.0 - (0.55 * fog + 0.30 * haze + 0.15 * blur + 0.14 * lowlight) - 0.05
    else:
        v = 1.0 - (0.55 * fog + 0.30 * haze + 0.15 * blur + 0.40 * lowlight)
    return float(max(0.15, min(1.0, v)))


# ==========================================================================
# Thermal / night-vision rendering
# ==========================================================================
_PALETTES: Dict[str, int] = {
    "THERMAL IRONBOW": cv2.COLORMAP_INFERNO,
    "THERMAL RAINBOW": cv2.COLORMAP_JET,
}


class SensorEngine:
    """Re-renders a visible-light frame as a thermal or night-vision image."""

    def __init__(self, seed: int = 5):
        self.rng = np.random.default_rng(seed)
        self._clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
        self._fpn: Dict[Tuple[int, int], np.ndarray] = {}
        self._vignette: Dict[Tuple[int, int], np.ndarray] = {}

    # -- cached helpers -----------------------------------------------------
    def _column_noise(self, h: int, w: int) -> np.ndarray:
        """Fixed-pattern column noise, the signature artefact of microbolometers."""
        key = (h, w)
        if key not in self._fpn:
            self._fpn[key] = self.rng.normal(0, 2.2, (1, w)).astype(np.float32)
        return self._fpn[key]

    def _vig(self, h: int, w: int, strength: float) -> np.ndarray:
        key = (h, w)
        if key not in self._vignette:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
            self._vignette[key] = np.clip(1.0 - strength * r ** 2, 0.25, 1.0)[..., None]
        return self._vignette[key]

    # -- public API ---------------------------------------------------------
    def apply(self, frame: np.ndarray, mode: str) -> np.ndarray:
        if mode.startswith("THERMAL"):
            return self._thermal(frame, mode)
        if mode == "NIGHT VISION":
            return self._night_vision(frame)
        return frame

    def _thermal(self, frame: np.ndarray, mode: str) -> np.ndarray:
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Polarity: airborne targets are warmer than the open sky behind them,
        # so dark-on-bright objects in the visible band are mapped to "hot".
        base = np.power((255 - gray).astype(np.float32) / 255.0, 1.6) * 255.0   # darker "cold" sky
        # Small warm objects (drones, birds) = small dark blobs on a brighter background.
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        blob = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k).astype(np.float32)
        hot = np.clip(0.55 * base + 4.2 * blob, 0, 255).astype(np.uint8)
        hot = self._clahe.apply(hot)
        hot = cv2.GaussianBlur(hot, (0, 0), 0.8)                      # optics roll-off
        f = hot.astype(np.float32)
        f += self.rng.normal(0, 3.5, (h, w)).astype(np.float32)       # NETD noise
        f += self._column_noise(h, w)                                 # fixed-pattern noise
        hot = np.clip(f, 0, 255).astype(np.uint8)
        if mode in _PALETTES:
            return cv2.applyColorMap(hot, _PALETTES[mode])
        return cv2.cvtColor(hot, cv2.COLOR_GRAY2BGR)                  # white-hot

    def _night_vision(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        # Automatic gain control: stretch the (possibly very dark) scene.
        hi = float(np.percentile(gray[::4, ::4], 99.5))
        gain = 235.0 / max(hi, 24.0)
        amp = np.clip(gray * gain, 0, 255) / 255.0
        amp = np.power(amp, 0.8) * 255.0
        amp += self.rng.normal(0, 11.0, (h, w)).astype(np.float32)   # intensifier grain
        bloom = cv2.GaussianBlur(np.clip(amp, 0, 255), (0, 0), 6)
        amp = np.clip(0.85 * amp + 0.35 * bloom, 0, 255)
        amp = amp[..., None] * self._vig(h, w, 0.75)
        tint = np.array([0.18, 1.0, 0.32], np.float32)                # BGR green phosphor
        return np.clip(amp * tint, 0, 255).astype(np.uint8)

    # -- legend strip -------------------------------------------------------
    def draw_scale(self, img: np.ndarray, mode: str) -> None:
        """Draw a HOT / COLD colour scale on the right edge for false-colour modes."""
        if not mode.startswith("THERMAL"):
            return
        h, w = img.shape[:2]
        bar_h, bar_w = int(h * 0.34), 10
        x0, y0 = w - 28, int(h * 0.30)
        ramp = np.linspace(255, 0, bar_h).astype(np.uint8).reshape(-1, 1)
        ramp = np.repeat(ramp, bar_w, axis=1)
        if mode in _PALETTES:
            strip = cv2.applyColorMap(ramp, _PALETTES[mode])
        else:
            strip = cv2.cvtColor(ramp, cv2.COLOR_GRAY2BGR)
        img[y0:y0 + bar_h, x0:x0 + bar_w] = strip
        cv2.rectangle(img, (x0 - 1, y0 - 1), (x0 + bar_w, y0 + bar_h), (200, 200, 200), 1)
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(img, "HOT", (x0 - 8, y0 - 6), font, 0.32, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(img, "COLD", (x0 - 10, y0 + bar_h + 14), font, 0.32, (235, 235, 235), 1, cv2.LINE_AA)
