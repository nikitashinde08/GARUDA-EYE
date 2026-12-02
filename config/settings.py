"""
GARUDA-EYE :: Central configuration
===================================
Single source of truth for branding, the tactical class taxonomy, danger-zone
presets, signal (SIG-*) definitions, tracker / risk tuning and filesystem
locations.  Every other module imports from here so that tuning the system
never requires touching algorithm code.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# --------------------------------------------------------------------------
# Filesystem
# --------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = ROOT_DIR / "weights"
DATA_DIR = ROOT_DIR / "data"
EXPORT_DIR = ROOT_DIR / "exports"
SNAPSHOT_DIR = EXPORT_DIR / "snapshots"
BENCH_DIR = DATA_DIR / "benchmarks"
UPLOAD_DIR = DATA_DIR / "_uploads"
for _d in (WEIGHTS_DIR, DATA_DIR, EXPORT_DIR, SNAPSHOT_DIR, BENCH_DIR, UPLOAD_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Branding
# --------------------------------------------------------------------------
APP_TITLE = "GARUDA-EYE"
APP_SUBTITLE = "MULTI-THREAT AERIAL & PERIMETER SURVEILLANCE STATION"
APP_VERSION = "GARUDA-EYE v3.0"
CANDIDATE = "N. S. SHINDE  //  M.Sc. DATA SCIENCE & AI  //  SPPU"

# --------------------------------------------------------------------------
# Palette (hex) - used by CSS, Plotly and OpenCV (converted to BGR)
# --------------------------------------------------------------------------
COLORS = {
    "bg": "#07090E", "cyan": "#00E5FF", "green": "#00FFA3", "amber": "#FFB020",
    "orange": "#FF6B35", "red": "#FF2A6D", "dim": "#6B7C93", "text": "#C8D6E5",
}


def hex_to_bgr(h: str) -> Tuple[int, int, int]:
    """'#RRGGBB' -> (B, G, R) for OpenCV drawing."""
    h = h.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


# ==========================================================================
# 1. TACTICAL CLASS TAXONOMY
# ==========================================================================
HOSTILE_UAV = "HOSTILE_UAV"
HOSTILE_JET = "HOSTILE_JET"
FRIENDLY_AIRCRAFT = "FRIENDLY_AIRCRAFT"
FRIENDLY_SOLDIER = "FRIENDLY_SOLDIER"
SUSPICIOUS_PERSON = "SUSPICIOUS_PERSON"
BIRD_CLUTTER = "BIRD_CLUTTER"

# Generic labels a stock (COCO) detector can produce.  Their affiliation
# (hostile / friendly / suspicious) cannot be seen in pixels - it is resolved
# later by the AffiliationResolver (see src/detector.py) from kinematics and
# zone position.  Custom-trained weights can skip this step entirely.
RAW_AIRCRAFT = "AIRCRAFT"
RAW_PERSON = "PERSON"

TACTICAL_CLASSES = (HOSTILE_UAV, HOSTILE_JET, FRIENDLY_AIRCRAFT,
                    FRIENDLY_SOLDIER, SUSPICIOUS_PERSON, BIRD_CLUTTER)
RAW_CLASSES = TACTICAL_CLASSES + (RAW_AIRCRAFT, RAW_PERSON)

AERIAL_CLASSES = (HOSTILE_UAV, HOSTILE_JET, FRIENDLY_AIRCRAFT)
HOSTILE_AIR = (HOSTILE_UAV, HOSTILE_JET)
FRIENDLY_CLASSES = (FRIENDLY_AIRCRAFT, FRIENDLY_SOLDIER)
PERSON_CLASSES = (FRIENDLY_SOLDIER, SUSPICIOUS_PERSON)

CLASS_META: Dict[str, Dict[str, str]] = {
    HOSTILE_UAV:       {"short": "UAV",  "label": "HOSTILE UAV",        "color": "#FF6B35", "affil": "HOSTILE"},
    HOSTILE_JET:       {"short": "JET",  "label": "HOSTILE JET",        "color": "#FF2A6D", "affil": "HOSTILE"},
    FRIENDLY_AIRCRAFT: {"short": "A/C",  "label": "FRIENDLY AIRCRAFT",  "color": "#00E5FF", "affil": "FRIENDLY"},
    FRIENDLY_SOLDIER:  {"short": "SLDR", "label": "FRIENDLY SOLDIER",   "color": "#00FFA3", "affil": "FRIENDLY"},
    SUSPICIOUS_PERSON: {"short": "SUSP", "label": "SUSPICIOUS PERSON",  "color": "#FFB020", "affil": "SUSPECT"},
    BIRD_CLUTTER:      {"short": "BIRD", "label": "BIRD / CLUTTER",     "color": "#7FA08F", "affil": "NEUTRAL"},
    RAW_AIRCRAFT:      {"short": "A/C?", "label": "AIRCRAFT (UNRESOLVED)", "color": "#8FA3BF", "affil": "UNKNOWN"},
    RAW_PERSON:        {"short": "PER?", "label": "PERSON (UNRESOLVED)",   "color": "#8FA3BF", "affil": "UNKNOWN"},
    "unknown":         {"short": "UNK",  "label": "UNKNOWN",            "color": "#FFB020", "affil": "UNKNOWN"},
}
CLASS_COLORS = {k: v["color"] for k, v in CLASS_META.items()}


def short_label(cls: str) -> str:
    return CLASS_META.get(cls, CLASS_META["unknown"])["short"]


# --- Fallback / demo mapping rules -----------------------------------------
# Stock COCO weights (no custom training): labels map onto the taxonomy below.
# 'kite' is a *proxy* for small UAVs so the pipeline can be demonstrated
# before fine-tuning on Anti-UAV / Drone-vs-Bird.
COCO_PROXY_MAP = {"bird": BIRD_CLUTTER, "airplane": RAW_AIRCRAFT, "kite": HOSTILE_UAV, "person": RAW_PERSON}

# Custom-weights label aliases (case-insensitive, spaces/hyphens -> '_').
LABEL_ALIASES = {
    "hostile_uav": HOSTILE_UAV, "drone": HOSTILE_UAV, "uav": HOSTILE_UAV, "quadcopter": HOSTILE_UAV,
    "enemy_drone": HOSTILE_UAV, "hostile_drone": HOSTILE_UAV,
    "hostile_jet": HOSTILE_JET, "enemy_jet": HOSTILE_JET, "fighter": HOSTILE_JET, "fighter_jet": HOSTILE_JET,
    "enemy_fighter": HOSTILE_JET, "jet": HOSTILE_JET,
    "friendly_aircraft": FRIENDLY_AIRCRAFT, "friendly_plane": FRIENDLY_AIRCRAFT, "friendly_jet": FRIENDLY_AIRCRAFT,
    "friendly_soldier": FRIENDLY_SOLDIER, "soldier": FRIENDLY_SOLDIER, "friendly_troop": FRIENDLY_SOLDIER,
    "suspicious_person": SUSPICIOUS_PERSON, "intruder": SUSPICIOUS_PERSON, "hostile_person": SUSPICIOUS_PERSON,
    "bird": BIRD_CLUTTER, "bird_clutter": BIRD_CLUTTER, "clutter": BIRD_CLUTTER,
    "aircraft": RAW_AIRCRAFT, "airplane": RAW_AIRCRAFT, "plane": RAW_AIRCRAFT, "person": RAW_PERSON,
}

# Affiliation rules applied to generic AIRCRAFT / PERSON tracks (demo mode).
IFF_AIRCRAFT_POLICIES = ("AUTO (speed rule)", "ALL FRIENDLY", "ALL HOSTILE")
PERSON_POLICIES = ("AUTO (zone rule)", "ALL FRIENDLY", "ALL SUSPICIOUS")
JET_SPEED_FRAC_S = 0.30        # aircraft faster than 30 % of frame width / s -> HOSTILE_JET
JET_DECIDE_HITS = 14           # aircraft stay "unresolved" until the Kalman speed has converged
JET_MIN_HITS = 6               # frames of evidence before the speed rule may flip a class

# ==========================================================================
# 2. DANGER ZONES / RESTRICTED AREAS
# ==========================================================================
ZONE_KINDS = ("FOREST", "BORDER", "SENSITIVE", "AIRSPACE", "CUSTOM")
ZONE_COLORS = {"FOREST": "#FFB020", "BORDER": "#FF6B35", "SENSITIVE": "#FF2A6D",
               "AIRSPACE": "#B28DFF", "CUSTOM": "#00E5FF"}


@dataclass(frozen=True)
class DangerZone:
    """A restricted area stored as a normalised (0..1) polygon so it follows any resolution.

    person_breach:  False -> persons inside raise SIG-INTRUSION only (forest / perimeter
                    zones).  True -> persons inside also raise SIG-DANGER-ZONE.
    """
    zone_id: str
    name: str
    kind: str
    polygon: Tuple[Tuple[float, float], ...]
    person_breach: bool = True

    @property
    def color(self) -> str:
        return ZONE_COLORS.get(self.kind, "#00E5FF")

    def px_polygon(self, w: int, h: int) -> np.ndarray:
        """Integer pixel polygon, shape (N, 2), for OpenCV."""
        pts = np.array(self.polygon, np.float32) * np.array([w, h], np.float32)
        return np.round(pts).astype(np.int32)

    def centroid_norm(self) -> Tuple[float, float]:
        a = np.array(self.polygon, np.float32)
        return float(a[:, 0].mean()), float(a[:, 1].mean())


def box_polygon(x0: float, y0: float, x1: float, y1: float) -> Tuple[Tuple[float, float], ...]:
    x0, x1 = sorted((float(np.clip(x0, 0, 1)), float(np.clip(x1, 0, 1))))
    y0, y1 = sorted((float(np.clip(y0, 0, 1)), float(np.clip(y1, 0, 1))))
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def parse_polygon_text(text: str) -> Tuple[Optional[Tuple[Tuple[float, float], ...]], str]:
    """Parse 'x,y; x,y; x,y' (normalised 0..1) -> (polygon, error). Needs >= 3 vertices."""
    try:
        pts = []
        for chunk in text.replace("\n", ";").split(";"):
            chunk = chunk.strip()
            if not chunk:
                continue
            x, y = (float(v) for v in chunk.split(","))
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                return None, f"Vertex ({x}, {y}) is outside 0..1."
            pts.append((x, y))
        if len(pts) < 3:
            return None, "A polygon needs at least 3 vertices."
        return tuple(pts), ""
    except ValueError:
        return None, "Use the format: x,y; x,y; x,y  (numbers between 0 and 1)."


PRESET_ZONES: Dict[str, DangerZone] = {z.zone_id: z for z in (
    DangerZone("FOREST_W", "FOREST PERIMETER (WEST)", "FOREST", box_polygon(0.00, 0.78, 0.34, 1.00), person_breach=False),
    DangerZone("SECTOR_ALPHA", "SENSITIVE SECTOR ALPHA", "SENSITIVE", box_polygon(0.38, 0.40, 0.62, 0.70)),
    DangerZone("BORDER_E", "BORDER CORRIDOR (EAST)", "BORDER", box_polygon(0.82, 0.00, 1.00, 1.00)),
    DangerZone("AIRSPACE_N", "RESTRICTED AIRSPACE (NORTH)", "AIRSPACE",
               ((0.05, 0.00), (0.95, 0.00), (0.80, 0.16), (0.20, 0.16))),
)}
DEFAULT_ACTIVE_ZONES = ("FOREST_W", "SECTOR_ALPHA")

# Zone-monitor tuning -------------------------------------------------------
ZONE_APPROACH_MARGIN_FRAC = 0.06   # "approaching" band around a zone, as a fraction of min(W, H)
ZONE_TTI_HORIZON_S = 8.0           # aerial target heading into a zone within this time -> APPROACH
ZONE_MIN_SPEED_PX_S = 12.0         # slower targets are not extrapolated
ZONE_DEBOUNCE_S = 0.30             # aerial targets must satisfy the zone condition this long
INTRUSION_PERSISTENCE_S = 3.0      # >= 3.0 s of continuous tracking before SIG-INTRUSION fires
INTRUSION_COAST_TOL_FRAMES = 8     # a person track may coast this many frames without resetting the timer
SIGNAL_HOLD_S = 1.5                # a signal stays 'active' this long after its condition drops (anti-flicker)

# ==========================================================================
# 3. SIGNALS
# ==========================================================================
SEVERITY_RANK = {"NOMINAL": 0, "ELEVATED": 1, "HIGH": 2, "CRITICAL": 3}
SEVERITY_COLORS = {"NOMINAL": "#00FFA3", "ELEVATED": "#FFB020", "HIGH": "#FF8C1A", "CRITICAL": "#FF2A6D"}

SIGNALS: Dict[str, Dict[str, object]] = {
    "SIG-SAFE":        {"severity": "NOMINAL",  "color": "#00FFA3", "sound": None,
                        "title": "FRIENDLY / AUTHORIZED",     "log": "INFO"},
    "SIG-INTRUSION":   {"severity": "HIGH",     "color": "#FFB020", "sound": "intrusion",
                        "title": "INTRUSION - UNIDENTIFIED PERSON", "log": "ALERT"},
    "SIG-UAV":         {"severity": "HIGH",     "color": "#FF6B35", "sound": "uav",
                        "title": "HOSTILE UAV",               "log": "ALERT"},   # escalates to CRITICAL
    "SIG-AIR-STRIKE":  {"severity": "CRITICAL", "color": "#FF2A6D", "sound": "airstrike",
                        "title": "AERIAL THREAT - HOSTILE JET", "log": "CRITICAL"},
    "SIG-DANGER-ZONE": {"severity": "CRITICAL", "color": "#FF3D3D", "sound": "zone",
                        "title": "DANGER ZONE BREACH",        "log": "CRITICAL"},
}
SNAPSHOT_COOLDOWN_S = 4.0          # min gap between evidence snapshots for the same (signal, track, zone)
SNAPSHOT_REPORT_COUNT = 6          # latest N snapshots embedded in the briefing

# ==========================================================================
# Video / simulation / live links
# ==========================================================================
FRAME_WIDTH = 960
FRAME_HEIGHT = 540
NOMINAL_FPS = 30
PIXEL_SCALE_M = 0.25        # uncalibrated px -> metres
DETECTOR_FLOOR = 0.10

SIM_SCENARIOS = ("FULL TACTICAL DEMO (rolling)", "SIG-SAFE", "SIG-INTRUSION", "SIG-UAV",
                 "SIG-AIR-STRIKE", "SIG-DANGER-ZONE", "BENCHMARK MIX")

LIVE_PRESETS_PHONE = {
    "IP Webcam (Android) - MJPEG": "http://192.168.1.50:8080/video",
    "IP Webcam (Android) - RTSP": "rtsp://192.168.1.50:8080/h264_ulaw.sdp",
    "DroidCam - MJPEG": "http://192.168.1.50:4747/video",
    "Custom URL...": "",
}
LIVE_PRESETS_DRONE = {
    "Simulated drone feed (MJPEG, scripts/simulate_stream.py)": "http://127.0.0.1:8090/video",
    "RTSP drone / ground-station gateway": "rtsp://192.168.1.10:8554/live",
    "UDP H.264 / MPEG-TS (port 5600)": "udp://0.0.0.0:5600",
    "HTTP / MJPEG drone link": "http://192.168.10.1:8080/video",
    "Custom URL...": "",
}
STREAM_BUFFER_FRAMES = 4          # frame buffer depth of live sources (newest wins, oldest dropped)
STREAM_STALE_S = 4.0              # no new frame for this long -> force a reconnect
STREAM_BACKOFF_S = (0.5, 1.0, 2.0, 4.0, 8.0)

# ==========================================================================
# Tracker tuning
# ==========================================================================
@dataclass(frozen=True)
class TrackerConfig:
    high_thresh: float = 0.50
    new_track_thresh: float = 0.45
    min_hits: int = 3
    max_age: int = 25
    gate_base_px: float = 35.0
    gate_size_mult: float = 2.0
    trail_len: int = 70
    predict_horizon_s: float = 1.6
    verify_min_hits: int = 8
    kalman_sigma_a: float = 60.0
    kalman_sigma_z: float = 2.5


# ==========================================================================
# Risk scoring / posture
# ==========================================================================
RISK_LEVELS = (("LOW", 0.0, 35.0), ("MEDIUM", 35.0, 65.0), ("HIGH", 65.0, 85.0), ("CRITICAL", 85.0, 101.0))
LEVEL_COLORS = {"LOW": "#00FFA3", "MEDIUM": "#FFB020", "HIGH": "#FF6B35", "CRITICAL": "#FF2A6D"}
LEVEL_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}

DEFCON_META = {5: ("NOMINAL", "#00FFA3"), 4: ("GUARDED", "#00E5FF"), 3: ("ELEVATED", "#FFB020"),
               2: ("HIGH", "#FF6B35"), 1: ("CRITICAL", "#FF2A6D")}
POSTURE_TIERS = {5: ("NOMINAL", "#00E5FF"), 4: ("NOMINAL", "#00E5FF"), 3: ("ELEVATED", "#FFB020"),
                 2: ("ELEVATED", "#FF6B35"), 1: ("CRITICAL", "#FF2A6D")}
DEFCON_DOWNGRADE_HOLD_FRAMES = 36

SENSOR_MODES = ("EO VISIBLE", "THERMAL WHITE-HOT", "THERMAL IRONBOW", "THERMAL RAINBOW", "NIGHT VISION")
GHOST_STEPS_S = (0.4, 0.8, 1.2, 1.6)
BREACH_HORIZON_S = 5.0


def level_for(score: float) -> str:
    for name, lo, hi in RISK_LEVELS:
        if lo <= score < hi:
            return name
    return "CRITICAL"


@dataclass(frozen=True)
class RiskConfig:
    w_proximity: float = 0.45
    w_closing: float = 0.35
    w_speed: float = 0.20
    ref_closing_px_s: float = 160.0
    ref_speed_px_s: float = 250.0
    range_in_zone_radii: float = 4.0
    inside_zone_bonus: float = 0.18
    ema: float = 0.25
    class_factor: Tuple[Tuple[str, float], ...] = (
        (HOSTILE_UAV, 1.00), (HOSTILE_JET, 0.90), (SUSPICIOUS_PERSON, 0.45), ("unknown", 0.50),
        (RAW_AIRCRAFT, 0.15), (RAW_PERSON, 0.10),
        (FRIENDLY_AIRCRAFT, 0.05), (FRIENDLY_SOLDIER, 0.02), (BIRD_CLUTTER, 0.04),
    )
