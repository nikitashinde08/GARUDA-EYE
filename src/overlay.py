"""
Tactical HUD overlay (OpenCV)
=============================
Corner-bracket target boxes coloured by tactical class, fading trails, Kalman ghost paths,
translucent DANGER ZONE polygons with CLEAR / APPROACH / BREACH warning states, per-target
SIG-* tags, intrusion-persistence countdowns, Time-to-Impact markers and a severity banner.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from config import settings as cfg
from src.analytics import ActiveSignal, FrameAnalytics, ThreatAssessment, Zone, ZoneContact
from src.tracker import Track

CYAN = cfg.hex_to_bgr(cfg.COLORS["cyan"])
DIM = (110, 100, 40)
BLACK = (14, 10, 7)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _corner_box(img, x1, y1, x2, y2, color, t=1):
    L = max(5, int(min(x2 - x1, y2 - y1) * 0.35))
    for (px, py, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (px, py), (px + dx * L, py), color, t, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + dy * L), color, t, cv2.LINE_AA)


def _dashed_circle(img, c, r, color, t=1, seg=7, gap=7):
    for a in range(0, 360, seg + gap):
        cv2.ellipse(img, c, (r, r), 0, a, a + seg, color, t, cv2.LINE_AA)


def _label(img, text, x, y, color, scale=0.4):
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, 1)
    x = int(max(2, min(x, img.shape[1] - tw - 6)))
    y = int(max(th + 6, y))
    cv2.rectangle(img, (x - 2, y - th - 4), (x + tw + 3, y + 3), BLACK, -1)
    cv2.rectangle(img, (x - 2, y - th - 4), (x + tw + 3, y + 3), color, 1)
    cv2.putText(img, text, (x, y), FONT, scale, color, 1, cv2.LINE_AA)


def _rulers_and_crosshair(img):
    h, w = img.shape[:2]
    for x in range(0, w, 40):
        cv2.line(img, (x, 0), (x, 12 if x % 200 == 0 else 6), DIM, 1)
    for y in range(0, h, 40):
        cv2.line(img, (0, y), (12 if y % 200 == 0 else 6, y), DIM, 1)
    cx, cy = w // 2, h // 2
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        cv2.line(img, (cx + dx * 18, cy + dy * 18), (cx + dx * 46, cy + dy * 46), (150, 135, 0), 1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 2, (150, 135, 0), -1, cv2.LINE_AA)


def _draw_ghosts(img: np.ndarray, tracks: List[Track], assessments: Dict[int, ThreatAssessment]) -> None:
    """Translucent 'ghost' brackets at the Kalman-forecast position of every moving UAV.

    Ghosts are drawn on a copy and alpha-blended back, so only the ghost pixels
    are affected and they read as holographic future positions.
    """
    layer = img.copy()
    drew = False
    steps = cfg.GHOST_STEPS_S
    for t in tracks:
        a = assessments.get(t.id)
        if a is None or t.tactical not in (*cfg.HOSTILE_AIR, "unknown") or t.speed_px <= 12:
            continue
        base = cfg.hex_to_bgr(cfg.LEVEL_COLORS[a.level])
        bw, bh = max(t.w, 8.0), max(t.h, 8.0)
        prev = t.center
        for i, (gx, gy) in enumerate(t.ghost_positions(steps)):
            fade = 1.0 - 0.6 * i / max(1, len(steps) - 1)
            col = tuple(int(v * fade) for v in base)
            cv2.line(layer, (int(prev[0]), int(prev[1])), (int(gx), int(gy)), col, 1, cv2.LINE_AA)
            pad = 6
            _corner_box(layer, int(gx - bw / 2 - pad), int(gy - bh / 2 - pad),
                        int(gx + bw / 2 + pad), int(gy + bh / 2 + pad), col, 1)
            cv2.circle(layer, (int(gx), int(gy)), 2, col, -1, cv2.LINE_AA)
            prev = (gx, gy)
        gx, gy = prev
        cv2.putText(layer, f"T+{steps[-1]:.1f}s", (int(gx) + 12, int(gy) - 10), FONT, 0.33, base, 1, cv2.LINE_AA)
        drew = True
    if drew:
        cv2.addWeighted(layer, 0.72, img, 0.28, 0, dst=img)



def _draw_danger_zones(img: np.ndarray, zones: Sequence[cfg.DangerZone], states: Dict[str, str],
                       frame_idx: int) -> None:
    """Zone fill + border. CLEAR = calm tint, APPROACH = amber pulse, BREACH = red flashing fill."""
    h, w = img.shape[:2]
    layer = img.copy()
    pulse = 0.5 + 0.5 * math.sin(frame_idx * 0.45)
    for z in zones:
        poly = z.px_polygon(w, h)
        st = states.get(z.zone_id, "CLEAR")
        base = cfg.hex_to_bgr(z.color)
        col = (60, 60, 255) if st == "BREACH" else ((0, 176, 255) if st == "APPROACH" else base)
        cv2.fillPoly(layer, [poly], col)
    alpha = 0.16
    cv2.addWeighted(layer, alpha, img, 1 - alpha, 0, dst=img)
    for z in zones:
        poly = z.px_polygon(w, h)
        st = states.get(z.zone_id, "CLEAR")
        base = cfg.hex_to_bgr(z.color)
        if st == "BREACH":
            flash = layer.copy()
            cv2.fillPoly(flash, [poly], (40, 40, 255))
            cv2.addWeighted(flash, 0.10 + 0.22 * pulse, img, 1 - (0.10 + 0.22 * pulse), 0, dst=img)
            cv2.polylines(img, [poly], True, (60, 60, 255), 3, cv2.LINE_AA)
            tag = "BREACH"
        elif st == "APPROACH":
            cv2.polylines(img, [poly], True, (0, 176, 255), 2 if pulse > 0.5 else 1, cv2.LINE_AA)
            tag = "APPROACH"
        else:
            # dashed border for a calm zone
            n = len(poly)
            for i in range(n):
                a, b = poly[i].astype(float), poly[(i + 1) % n].astype(float)
                L = np.linalg.norm(b - a)
                k = max(1, int(L // 14))
                for s in range(0, k, 2):
                    p0 = a + (b - a) * s / k
                    p1 = a + (b - a) * min(1.0, (s + 1) / k)
                    cv2.line(img, tuple(p0.astype(int)), tuple(p1.astype(int)), base, 1, cv2.LINE_AA)
            tag = ""
        top = poly[np.argmin(poly[:, 1])]
        col = (60, 60, 255) if st == "BREACH" else ((0, 176, 255) if st == "APPROACH" else base)
        _label(img, f"{z.name}{'  !! ' + tag if tag else ''}", int(top[0]) + 4, int(top[1]) + 16, col, 0.36)


def _banner(img: np.ndarray, sig: ActiveSignal, frame_idx: int, extra: str = "") -> None:
    h, w = img.shape[:2]
    col = cfg.hex_to_bgr(sig.color)
    pulse = 0.5 + 0.5 * math.sin(frame_idx * 0.5)
    y0 = h - 88                                  # bottom banner: keeps the sky (targets) unobstructed
    layer = img.copy()
    cv2.rectangle(layer, (0, y0), (w, y0 + 32), col, -1)
    k = 0.30 + (0.25 * pulse if sig.severity == "CRITICAL" else 0.0)
    cv2.addWeighted(layer, k, img, 1 - k, 0, dst=img)
    cv2.rectangle(img, (0, y0), (w - 1, y0 + 32), col, 1)
    title = str(cfg.SIGNALS[sig.sig]["title"])
    txt = f"{sig.sig}  ::  {title}  ::  {sig.severity}"
    if sig.zone_name:
        txt += f"  ::  {sig.zone_name}"
    if extra:
        txt += f"  ::  {extra}"
    cv2.putText(img, txt, (16, y0 + 22), FONT, 0.6, BLACK, 3, cv2.LINE_AA)
    cv2.putText(img, txt, (16, y0 + 22), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


def draw_scene(frame: np.ndarray, tracks: List[Track], assessments: Dict[int, ThreatAssessment],
               zone: Zone, frame_idx: int, show_trails: bool = True, show_pred: bool = True,
               show_zone: bool = True, hud: Optional[dict] = None, breaches: Optional[dict] = None,
               zones: Sequence[cfg.DangerZone] = (), stats: Optional[FrameAnalytics] = None,
               persistence_s: float = cfg.INTRUSION_PERSISTENCE_S,
               contacts: Sequence[ZoneContact] = ()) -> np.ndarray:
    img = frame
    h, w = img.shape[:2]
    breaches = breaches or {}
    stats = stats or FrameAnalytics()
    _rulers_and_crosshair(img)

    if zones:
        _draw_danger_zones(img, zones, stats.zone_states, frame_idx)

    zx, zy, zr = int(zone[0]), int(zone[1]), int(zone[2])
    if show_zone:
        _dashed_circle(img, (zx, zy), zr, (90, 90, 255), 1)
        cv2.putText(img, "PROTECTED RING", (zx - 52, zy + zr + 16), FONT, 0.38, (120, 120, 255), 1, cv2.LINE_AA)

    if show_pred:
        _draw_ghosts(img, tracks, assessments)

    sig_by_track: Dict[int, ActiveSignal] = {}
    for s in stats.signals:                              # sorted by severity, keep the highest per track
        sig_by_track.setdefault(s.track_id, s)

    for t in tracks:
        a = assessments.get(t.id)
        if a is None:
            continue
        cls = t.tactical
        hostile_air = cls in cfg.HOSTILE_AIR or cls == "unknown"
        sg = sig_by_track.get(t.id)
        if cls == cfg.HOSTILE_UAV:
            color = cfg.hex_to_bgr(cfg.LEVEL_COLORS[a.level])
        else:
            color = cfg.hex_to_bgr(cfg.CLASS_COLORS.get(cls, "#8FA3BF"))
        if sg is not None and sg.severity in ("HIGH", "CRITICAL") and cls != cfg.HOSTILE_UAV:
            color = cfg.hex_to_bgr(sg.color)
        if cls == cfg.BIRD_CLUTTER:
            color = tuple(int(c * 0.75) for c in color)
        emphasised = hostile_air or cls == cfg.SUSPICIOUS_PERSON

        # ---- trail
        if show_trails and len(t.trail) > 2:
            pts = list(t.trail)
            n = len(pts)
            for i in range(1, n):
                k = 0.2 + 0.8 * i / n
                c = tuple(int(v * k) for v in color)
                cv2.line(img, (int(pts[i - 1][0]), int(pts[i - 1][1])), (int(pts[i][0]), int(pts[i][1])),
                         c, 2 if (emphasised and i > n * 0.6) else 1, cv2.LINE_AA)

        # ---- predicted protected-ring breach marker
        if show_pred and hostile_air and t.id in breaches:
            eta, (bx, by) = breaches[t.id]
            cv2.drawMarker(img, (int(bx), int(by)), (60, 60, 255), cv2.MARKER_TILTED_CROSS, 14, 2, cv2.LINE_AA)
            _label(img, f"RING T+{eta:.1f}s", int(bx) + 10, int(by) - 8, (80, 80, 255), 0.36)

        # ---- bracket box (padded so tiny targets stay visible)
        x1, y1, x2, y2 = t.bbox
        pad = 9 if cls == cfg.HOSTILE_UAV else 6
        bx1, by1, bx2, by2 = int(x1 - pad), int(y1 - pad), int(x2 + pad), int(y2 + pad)
        _corner_box(img, bx1, by1, bx2, by2, color, 2 if emphasised else 1)
        if t.coasting:
            cv2.putText(img, "COAST", (bx1, by2 + 12), FONT, 0.33, (0, 176, 255), 1, cv2.LINE_AA)

        # ---- pulsing threat ring (HIGH/CRITICAL signals)
        if sg is not None and sg.severity in ("HIGH", "CRITICAL"):
            rr = int(max(t.w, t.h) * 0.75 + 12 + 5 * math.sin(frame_idx * 0.35)) + (6 if sg.severity == "CRITICAL" else 0)
            cv2.circle(img, (int(t.center[0]), int(t.center[1])), rr, color, 1, cv2.LINE_AA)
            if cls == cfg.HOSTILE_UAV and a.level == "CRITICAL":
                cv2.line(img, (int(t.center[0]), int(t.center[1])), (zx, zy), color, 1, cv2.LINE_AA)

        # ---- label
        short = cfg.short_label(cls)
        if cls in cfg.HOSTILE_AIR:
            txt = f"T{t.id:03d} {short} {a.score:.0f}% {a.speed_kmh:.0f}km/h"
        elif cls == cfg.SUSPICIOUS_PERSON:
            prog = stats.intrusion_progress.get(t.id)
            txt = (f"T{t.id:03d} SUSPECT VERIFY {prog:.1f}/{persistence_s:.1f}s" if prog is not None
                   else f"T{t.id:03d} SUSPECT")
        elif cls in cfg.FRIENDLY_CLASSES:
            txt = f"T{t.id:03d} {short} FRIENDLY"
        elif cls == cfg.BIRD_CLUTTER:
            txt = f"T{t.id:03d} BIRD"
        else:
            txt = f"T{t.id:03d} {short}"
        if sg is not None and sg.sig != "SIG-SAFE":
            txt += f" [{sg.sig}]"
        _label(img, txt, bx1, by1 - 3, color)
        if sg is not None and sg.sig == "SIG-DANGER-ZONE" and sg.tti_s is not None and sg.state == "APPROACH":
            _label(img, f"TTI {sg.tti_s:.1f}s", bx1, by2 + 24, (60, 60, 255), 0.4)

    # ---- zone entry points with TTI
    for c in contacts:
        if c.state == "APPROACH" and c.entry_pt is not None and c.tti_s is not None and show_pred:
            ex, ey = int(c.entry_pt[0]), int(c.entry_pt[1])
            cv2.drawMarker(img, (ex, ey), (0, 176, 255), cv2.MARKER_DIAMOND, 12, 2, cv2.LINE_AA)
            _label(img, f"ENTRY T+{c.tti_s:.1f}s", ex + 8, ey - 8, (0, 176, 255), 0.34)

    # ---- severity banner
    top = stats.top_signal
    if top is not None and top.rank >= 2:
        extra = f"TTI {top.tti_s:.1f}s" if top.tti_s is not None and top.state == "APPROACH" else ""
        _banner(img, top, frame_idx, extra)

    # ---- HUD text
    hud = hud or {}
    cv2.putText(img, f"{cfg.APP_TITLE} // {hud.get('sensor', 'EO VISIBLE')}  {w}x{h}", (16, 28), FONT, 0.45, CYAN, 1, cv2.LINE_AA)
    cv2.circle(img, (w - 150, 24), 4, (90, 90, 255), -1, cv2.LINE_AA)
    cv2.putText(img, f"REC  {hud.get('clock', '')}", (w - 140, 28), FONT, 0.45, CYAN, 1, cv2.LINE_AA)
    cv2.putText(img, hud.get("det", ""), (16, h - 40), FONT, 0.42, CYAN, 1, cv2.LINE_AA)
    cv2.putText(img, hud.get("wx", "WX: CLEAR"), (16, h - 18), FONT, 0.42, (0, 176, 255) if hud.get("wx", "WX: CLEAR") != "WX: CLEAR" else CYAN, 1, cv2.LINE_AA)
    cv2.putText(img, f"TRK {len(tracks):02d}   FRM {frame_idx:06d}", (w - 190, h - 18), FONT, 0.42, CYAN, 1, cv2.LINE_AA)
    return img
