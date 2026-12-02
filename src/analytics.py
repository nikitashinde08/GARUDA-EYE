"""
Analytics layer
===============
* RiskEngine        - scores every track 0-100 % (class, proximity to the protected ring,
                      closing velocity, speed) using the resolved tactical class.
* Zone geometry     - signed point-to-polygon distance, ray/polygon Time-to-Impact (TTI).
* ZoneMonitor       - per (track, danger-zone) state: CLEAR / APPROACH / BREACH.
* SignalEngine      - the SIG-* state machine: SIG-SAFE, SIG-INTRUSION (>= 3.0 s persistence),
                      SIG-UAV, SIG-AIR-STRIKE, SIG-DANGER-ZONE (+TTI).  Rising-edge events,
                      anti-flicker hold, severity escalation.
* SnapshotStore     - annotated evidence frames saved to exports/snapshots/ on CRITICAL signals.
* EventLog / TelemetryRecorder - audit trail + CSV export.
* ThreatAnalytics   - glue: KPIs, DEFCON posture (hysteresis), signal logging.
"""
from __future__ import annotations

import csv
import io
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import settings as cfg
from src.tracker import Track

Zone = Tuple[float, float, float]  # protected ring: cx, cy, radius (px)


# ==========================================================================
# Risk scoring
# ==========================================================================
@dataclass
class ThreatAssessment:
    track_id: int
    score: float
    level: str
    dist_px: float
    closing_px_s: float
    eta_s: Optional[float]
    speed_kmh: float
    heading: float
    inside: bool = False       # already within the protected-ring radius


class RiskEngine:
    """Threat score = class_factor x (w_p*proximity + w_c*closing + w_v*speed)."""

    def __init__(self, rc: Optional[cfg.RiskConfig] = None):
        self.rc = rc or cfg.RiskConfig()
        self._cf = dict(self.rc.class_factor)
        self._ema: Dict[int, float] = {}

    def reset(self) -> None:
        self._ema.clear()

    def evaluate(self, tracks: Sequence[Track], zone: Zone) -> Dict[int, ThreatAssessment]:
        rc, (zx, zy, zr) = self.rc, zone
        out: Dict[int, ThreatAssessment] = {}
        for t in tracks:
            cx, cy = t.center
            rvec = np.array([cx - zx, cy - zy])
            dist = float(np.linalg.norm(rvec))
            v = t.velocity
            closing = float(-np.dot(v, rvec) / (dist + 1e-6))
            speed = t.speed_px
            prox = float(np.clip(1.0 - dist / (zr * rc.range_in_zone_radii), 0, 1))
            clo = float(np.clip(closing / rc.ref_closing_px_s, 0, 1))
            spd = float(np.clip(speed / rc.ref_speed_px_s, 0, 1))
            base = rc.w_proximity * prox + rc.w_closing * clo + rc.w_speed * spd
            cls = t.tactical if t.tactical in self._cf else "unknown"
            raw = base * self._cf[cls]
            if cls in cfg.HOSTILE_AIR and dist < zr:
                raw += rc.inside_zone_bonus
            raw *= min(1.0, t.hits / 8.0)
            raw = float(np.clip(raw, 0, 1)) * 100.0
            prev = self._ema.get(t.id, raw)
            score = prev + rc.ema * (raw - prev)
            self._ema[t.id] = score
            eta = max(0.0, (dist - zr) / closing) if closing > 5.0 else None
            out[t.id] = ThreatAssessment(t.id, score, cfg.level_for(score), dist, closing, eta,
                                         speed * cfg.PIXEL_SCALE_M * 3.6, t.heading_deg, dist < zr)
        alive = {t.id for t in tracks}
        for k in [k for k in self._ema if k not in alive]:
            self._ema.pop(k, None)
        return out


def defcon_from(max_hostile_score: float, n_hostile: int) -> int:
    if n_hostile == 0:
        return 5
    if max_hostile_score >= 85:
        return 1
    if max_hostile_score >= 65:
        return 2
    if max_hostile_score >= 45:
        return 3
    if max_hostile_score >= 25:
        return 4
    return 5


# ==========================================================================
# Zone geometry
# ==========================================================================
def signed_distance(poly: np.ndarray, pt: Tuple[float, float]) -> float:
    """Pixels from pt to the polygon edge; POSITIVE inside, negative outside."""
    return float(cv2.pointPolygonTest(poly.reshape(-1, 1, 2).astype(np.float32), (float(pt[0]), float(pt[1])), True))


def ray_polygon_tti(p: np.ndarray, v: np.ndarray, poly: np.ndarray) -> Optional[Tuple[float, Tuple[float, float]]]:
    """Time (s) until the ray p + v*t first crosses the polygon boundary, plus the entry point.

    Straight-line (constant-velocity) Time-to-Impact: distance-to-edge along the heading divided
    by speed.  Returns None when the target is stationary or never reaches the polygon.
    """
    speed = float(np.hypot(v[0], v[1]))
    if speed < 1e-6:
        return None
    best: Optional[float] = None
    n = len(poly)
    for i in range(n):
        a = poly[i].astype(np.float64)
        e = poly[(i + 1) % n].astype(np.float64) - a
        denom = v[0] * e[1] - v[1] * e[0]
        if abs(denom) < 1e-9:
            continue
        ap = a - p
        tau = (ap[0] * e[1] - ap[1] * e[0]) / denom
        u = (ap[0] * v[1] - ap[1] * v[0]) / denom
        if tau > 0 and 0.0 <= u <= 1.0 and (best is None or tau < best):
            best = tau
    if best is None:
        return None
    hit = p + v * best
    return float(best), (float(hit[0]), float(hit[1]))


def grid_label(x: float, y: float, w: int, h: int) -> str:
    """Coarse sector label: columns A-F, rows 1-4 (e.g. 'GRID C3')."""
    col = "ABCDEF"[int(np.clip(x / max(1, w) * 6, 0, 5))]
    row = int(np.clip(y / max(1, h) * 4, 0, 3)) + 1
    return f"GRID {col}{row}"


@dataclass
class ZoneContact:
    track_id: int
    zone_id: str
    zone_name: str
    state: str                       # APPROACH | BREACH
    dist_px: float                   # signed, + inside
    tti_s: Optional[float] = None    # seconds until the boundary is crossed (aerial targets)
    entry_pt: Optional[Tuple[float, float]] = None


class ZoneMonitor:
    """Geometry only: which tracks are inside / approaching which zones."""

    def evaluate(self, tracks: Sequence[Track], zones: Sequence[cfg.DangerZone], size: Tuple[int, int],
                 margin_frac: float = cfg.ZONE_APPROACH_MARGIN_FRAC,
                 tti_horizon_s: float = cfg.ZONE_TTI_HORIZON_S) -> List[ZoneContact]:
        W, H = size
        margin = margin_frac * min(W, H)
        out: List[ZoneContact] = []
        polys = {z.zone_id: z.px_polygon(W, H) for z in zones}
        for t in tracks:
            if t.tactical == cfg.BIRD_CLUTTER:
                continue
            x1, y1, x2, y2 = t.bbox
            ground = t.tactical in cfg.PERSON_CLASSES
            ref = (0.5 * (x1 + x2), y2) if ground else t.center
            aerial = t.tactical in cfg.AERIAL_CLASSES
            v = t.velocity
            for z in zones:
                poly = polys[z.zone_id]
                d = signed_distance(poly, ref)
                if d >= 0:
                    out.append(ZoneContact(t.id, z.zone_id, z.name, "BREACH", d, 0.0, ref))
                    continue
                if not aerial:
                    continue
                hit = ray_polygon_tti(np.array(ref), v, poly) if t.speed_px >= cfg.ZONE_MIN_SPEED_PX_S else None
                if hit is not None and hit[0] <= tti_horizon_s:
                    out.append(ZoneContact(t.id, z.zone_id, z.name, "APPROACH", d, hit[0], hit[1]))
                elif -d <= margin:
                    out.append(ZoneContact(t.id, z.zone_id, z.name, "APPROACH", d, hit[0] if hit else None,
                                           hit[1] if hit else None))
        return out


# ==========================================================================
# Signals
# ==========================================================================
@dataclass
class SignalParams:
    persistence_s: float = cfg.INTRUSION_PERSISTENCE_S
    friendly_zone_alerts: bool = False       # friendlies inside a zone raise SIG-DANGER-ZONE too
    margin_frac: float = cfg.ZONE_APPROACH_MARGIN_FRAC
    tti_horizon_s: float = cfg.ZONE_TTI_HORIZON_S


@dataclass
class ActiveSignal:
    sig: str
    severity: str
    track_id: int
    cls: str
    zone_id: str = ""
    zone_name: str = ""
    state: str = ""                  # '', APPROACH, BREACH
    tti_s: Optional[float] = None
    since_t: float = 0.0
    sector: str = ""
    message: str = ""

    @property
    def color(self) -> str:
        return cfg.SEVERITY_COLORS[self.severity] if self.sig == "SIG-UAV" else str(cfg.SIGNALS[self.sig]["color"])

    @property
    def rank(self) -> int:
        return cfg.SEVERITY_RANK[self.severity]


@dataclass
class _Rec:
    sig: ActiveSignal
    last_true: float
    fired_rank: int = -1
    fired_state: str = ""


class SignalEngine:
    """SIG-* state machine with persistence, debounce, hold and rising-edge events."""

    def __init__(self):
        self._recs: Dict[Tuple[str, int, str], _Rec] = {}
        self._pend: Dict[Tuple[str, int, str], float] = {}     # start time of a pending condition
        self._pend_seen: Dict[Tuple[str, int, str], float] = {}
        self.intrusion_progress: Dict[int, float] = {}

    def reset(self) -> None:
        self.__init__()

    # persistence helper: returns seconds the condition has held continuously
    def _held(self, key, cond: bool, t: float, tol_s: float = 0.0) -> float:
        if cond:
            self._pend.setdefault(key, t)
            self._pend_seen[key] = t
            return t - self._pend[key]
        if key in self._pend and t - self._pend_seen.get(key, t) > tol_s:
            self._pend.pop(key, None)
            self._pend_seen.pop(key, None)
        return t - self._pend[key] if key in self._pend else 0.0

    def update(self, t: float, tracks: Sequence[Track], assess: Dict[int, ThreatAssessment],
               contacts: Sequence[ZoneContact], zones: Dict[str, cfg.DangerZone], size: Tuple[int, int],
               p: SignalParams, fps: float) -> Tuple[List[ActiveSignal], List[ActiveSignal]]:
        W, H = size
        by_track: Dict[int, List[ZoneContact]] = {}
        for c in contacts:
            by_track.setdefault(c.track_id, []).append(c)
        conds: Dict[Tuple[str, int, str], ActiveSignal] = {}
        coast_tol = cfg.INTRUSION_COAST_TOL_FRAMES / max(1.0, fps)
        self.intrusion_progress = {}

        for tr in tracks:
            cls = tr.tactical
            tc = by_track.get(tr.id, [])
            cx, cy = tr.center
            sector = grid_label(cx, tr.bbox[3] if cls in cfg.PERSON_CLASSES else cy, W, H)
            a = assess.get(tr.id)

            def mk(sig, sev, zone=None, state="", tti=None):
                return ActiveSignal(sig, sev, tr.id, cls, zone.zone_id if zone else "", zone.name if zone else "",
                                    state, tti, t, sector)

            # ---- SIG-SAFE
            if cls in cfg.FRIENDLY_CLASSES:
                conds[("SIG-SAFE", tr.id, "")] = mk("SIG-SAFE", "NOMINAL")

            # ---- SIG-INTRUSION (persistence gated)
            if cls == cfg.SUSPICIOUS_PERSON:
                inz = [c for c in tc if c.state == "BREACH"]
                ok = bool(inz) and tr.tsu <= cfg.INTRUSION_COAST_TOL_FRAMES
                held = self._held(("PEND-INTR", tr.id, ""), ok, t, coast_tol)
                if ok and held < p.persistence_s:
                    self.intrusion_progress[tr.id] = held
                if ok and held >= p.persistence_s:
                    conds[("SIG-INTRUSION", tr.id, inz[0].zone_id)] = mk("SIG-INTRUSION", "HIGH", zones.get(inz[0].zone_id))

            # ---- SIG-UAV
            if cls == cfg.HOSTILE_UAV and tr.verified:
                breach = [c for c in tc if c.state == "BREACH"]
                crit = (a is not None and a.level == "CRITICAL") or bool(breach)
                prev = self._recs.get(("SIG-UAV", tr.id, ""))
                sev = "CRITICAL" if (crit or (prev and prev.sig.severity == "CRITICAL")) else "HIGH"
                conds[("SIG-UAV", tr.id, "")] = mk("SIG-UAV", sev)

            # ---- SIG-AIR-STRIKE
            if cls == cfg.HOSTILE_JET and tr.verified:
                conds[("SIG-AIR-STRIKE", tr.id, "")] = mk("SIG-AIR-STRIKE", "CRITICAL")

            # ---- SIG-DANGER-ZONE
            for c in tc:
                z = zones.get(c.zone_id)
                if z is None or cls == cfg.BIRD_CLUTTER:
                    continue
                friendly = cls in cfg.FRIENDLY_CLASSES
                if friendly and not p.friendly_zone_alerts:
                    continue
                key = ("SIG-DANGER-ZONE", tr.id, c.zone_id)
                if cls in cfg.PERSON_CLASSES:
                    if c.state != "BREACH" or not z.person_breach:
                        continue
                    held = self._held(("PEND-ZONE", tr.id, c.zone_id), True, t, coast_tol)
                    if held < p.persistence_s:
                        continue
                else:
                    held = self._held(("PEND-ZONE", tr.id, c.zone_id), True, t, coast_tol)
                    if held < cfg.ZONE_DEBOUNCE_S:
                        continue
                conds[key] = mk("SIG-DANGER-ZONE", "CRITICAL", z, c.state, c.tti_s)

        # drop pending timers whose condition vanished entirely
        live_pend = {("PEND-ZONE", c.track_id, c.zone_id) for c in contacts}
        for k in [k for k in self._pend if k[0] == "PEND-ZONE" and k not in live_pend]:
            self._pend.pop(k, None)
            self._pend_seen.pop(k, None)

        new: List[ActiveSignal] = []
        for key, sg in conds.items():
            rec = self._recs.get(key)
            if rec is None:
                self._recs[key] = rec = _Rec(sg, t)
            else:
                since = rec.sig.since_t
                rec.sig = sg
                rec.sig.since_t = since
            rec.last_true = t
            rank = sg.rank
            state_up = sg.state == "BREACH" and rec.fired_state != "BREACH"
            if rank > rec.fired_rank or state_up or (rec.fired_rank < 0):
                if sg.sig != "SIG-DANGER-ZONE" or rec.fired_rank < 0 or state_up:
                    new.append(sg)
                rec.fired_rank = max(rec.fired_rank, rank)
                rec.fired_state = sg.state or rec.fired_state
        expired = [k for k, r in self._recs.items() if t - r.last_true > cfg.SIGNAL_HOLD_S]
        self.cleared: List[ActiveSignal] = [self._recs[k].sig for k in expired]
        for k in expired:
            del self._recs[k]
        active = sorted((r.sig for r in self._recs.values()), key=lambda s: -s.rank)
        return active, new


# ==========================================================================
# Evidence snapshots
# ==========================================================================
@dataclass
class Snapshot:
    path: str
    filename: str
    iso: str
    sig: str
    severity: str
    track_id: int
    zone: str
    message: str
    frame: int


class SnapshotStore:
    """Writes annotated evidence frames to exports/snapshots/ when a CRITICAL signal fires."""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.items: List[Snapshot] = []
        self._last: Dict[Tuple[str, int, str], float] = {}

    def capture(self, frame_bgr: np.ndarray, ev: ActiveSignal, t_sim: float, frame_idx: int,
                message: str) -> Optional[Snapshot]:
        key = (ev.sig, ev.track_id, ev.zone_id)
        if t_sim - self._last.get(key, -1e9) < cfg.SNAPSHOT_COOLDOWN_S and ev.state != "BREACH":
            return None
        if t_sim - self._last.get(key, -1e9) < 0.5:
            return None
        self._last[key] = t_sim
        now = datetime.now().astimezone()
        img = frame_bgr.copy()
        h, w = img.shape[:2]
        col = cfg.hex_to_bgr(ev.color)
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), col, 3)
        bar = img[h - 46:h].copy()
        cv2.rectangle(img, (0, h - 46), (w, h), (14, 10, 7), -1)
        cv2.addWeighted(bar, 0.12, img[h - 46:h], 0.88, 0, dst=img[h - 46:h])
        font = cv2.FONT_HERSHEY_SIMPLEX
        zone = f" | {ev.zone_name}" if ev.zone_name else ""
        cv2.putText(img, f"{ev.sig}  [{ev.severity}]  TRK-{ev.track_id:03d}  {cfg.short_label(ev.cls)}{zone}",
                    (10, h - 27), font, 0.48, col, 1, cv2.LINE_AA)
        cv2.putText(img, f"{now.isoformat(timespec='seconds')}  FRM {frame_idx:06d}  {ev.sector}"
                         f"{'  TTI %.1fs' % ev.tti_s if ev.tti_s is not None else ''}  EVIDENCE // GARUDA-EYE",
                    (10, h - 9), font, 0.42, (200, 214, 229), 1, cv2.LINE_AA)
        fname = f"{self.session_id}_{now.strftime('%H%M%S_%f')[:10]}_{ev.sig}_TRK{ev.track_id:03d}.jpg"
        path = cfg.SNAPSHOT_DIR / fname
        try:
            cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        except Exception:  # noqa: BLE001
            return None
        snap = Snapshot(str(path), fname, now.isoformat(timespec="milliseconds"), ev.sig, ev.severity,
                        ev.track_id, ev.zone_name, message, frame_idx)
        self.items.append(snap)
        return snap


# ==========================================================================
# Event log
# ==========================================================================
@dataclass
class Event:
    ts: str
    level: str        # INFO | WARN | ALERT | CRITICAL | SYS
    kind: str
    track_id: Optional[int]
    frame: int
    message: str
    iso: str = ""     # full ISO-8601 wall-clock timestamp (with UTC offset) for the audit trail


class EventLog:
    def __init__(self, display_len: int = 60):
        self.display: Deque[Event] = deque(maxlen=display_len)
        self.all: List[Event] = []

    def add(self, level: str, kind: str, message: str, track_id: Optional[int] = None, frame: int = 0) -> Event:
        now = datetime.now().astimezone()
        ev = Event(now.strftime("%H:%M:%S.%f")[:-3], level, kind, track_id, frame, message,
                   now.isoformat(timespec="milliseconds"))
        self.display.append(ev)
        self.all.append(ev)
        return ev

    def __len__(self) -> int:
        return len(self.all)

    def to_csv(self) -> str:
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["timestamp", "level", "event", "track_id", "frame", "message"])
        for e in self.all:
            w.writerow([e.iso or e.ts, e.level, e.kind, e.track_id if e.track_id is not None else "", e.frame, e.message])
        return buf.getvalue()

    def clear(self) -> None:
        self.display.clear()
        self.all.clear()


# ==========================================================================
# Telemetry
# ==========================================================================
class TelemetryRecorder:
    COLUMNS = ["timestamp", "frame", "t_sim_s", "track_id", "class", "conf", "x1", "y1", "x2", "y2",
               "speed_kmh_est", "heading_deg", "dist_to_zone_px", "closing_px_s", "eta_s",
               "risk_pct", "risk_level", "state", "sensor"]

    def __init__(self, max_rows: int = 150_000):
        self.rows: List[list] = []
        self.max_rows = max_rows
        self.truncated = False            # True once the row cap was hit (disclosed in the briefing)
        self.speed_hist: Dict[int, Deque[Tuple[float, float]]] = {}
        self.risk_hist: Dict[int, Deque[Tuple[float, float]]] = {}
        self.sensor = "EO VISIBLE"        # stamped on every row for the audit trail

    def record(self, frame: int, t_sim: float, tracks: List[Track], assess: Dict[int, ThreatAssessment]) -> None:
        stamp = datetime.now().astimezone().isoformat(timespec="milliseconds") if tracks else ""
        for t in tracks:
            a = assess.get(t.id)
            if a is None:
                continue
            x1, y1, x2, y2 = t.bbox
            if len(self.rows) < self.max_rows:
                self.rows.append([stamp, frame, round(t_sim, 3), t.id, t.tactical, round(t.conf, 3),
                                  round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1),
                                  round(a.speed_kmh, 2), round(a.heading, 1), round(a.dist_px, 1),
                                  round(a.closing_px_s, 1), "" if a.eta_s is None else round(a.eta_s, 2),
                                  round(a.score, 1), a.level, "COASTING" if t.coasting else "TRACKED", self.sensor])
            else:
                self.truncated = True
            self.speed_hist.setdefault(t.id, deque(maxlen=400)).append((t_sim, a.speed_kmh))
            self.risk_hist.setdefault(t.id, deque(maxlen=400)).append((t_sim, a.score))

    def to_csv(self) -> str:
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(self.COLUMNS)
        w.writerows(self.rows)
        return buf.getvalue()

    def clear(self) -> None:
        self.rows.clear()
        self.truncated = False
        self.speed_hist.clear()
        self.risk_hist.clear()


# ==========================================================================
# Aggregator
# ==========================================================================
@dataclass
class FrameAnalytics:
    active_drones: int = 0                 # HOSTILE_UAV in view
    active_jets: int = 0                   # HOSTILE_JET in view
    active_friendly_air: int = 0
    active_soldiers: int = 0
    active_suspicious: int = 0
    active_birds: int = 0
    birds_filtered_total: int = 0
    max_speed_kmh: float = 0.0
    mean_speed_kmh: float = 0.0
    max_drone_risk: float = 0.0            # highest hostile-air risk
    defcon: int = 5
    critical_triggered: bool = False
    lead_id: Optional[int] = None
    lead_eta_s: Optional[float] = None
    lead_breach_s: Optional[float] = None
    lead_inside: bool = False
    signals: List[ActiveSignal] = field(default_factory=list)
    new_signals: List[ActiveSignal] = field(default_factory=list)
    new_critical: List[ActiveSignal] = field(default_factory=list)
    zone_states: Dict[str, str] = field(default_factory=dict)
    intrusion_progress: Dict[int, float] = field(default_factory=dict)
    zone_breaches: int = 0
    lead_tti_s: Optional[float] = None
    lead_tti_zone: str = ""

    @property
    def top_signal(self) -> Optional[ActiveSignal]:
        return self.signals[0] if self.signals else None


@dataclass
class SessionInfo:
    """Context stamped into the intelligence briefing."""
    session_id: str = field(default_factory=lambda: datetime.now().strftime("GARUDA-%Y%m%d-%H%M%S"))
    started_at: datetime = field(default_factory=datetime.now)
    source: str = "--"
    detector: str = "--"
    zone_radius_px: float = 0.0
    conf_threshold: float = 0.0
    frame_size: Tuple[int, int] = (0, 0)
    fps: float = 0.0
    sensors_used: List[str] = field(default_factory=list)
    weather_used: List[str] = field(default_factory=list)
    zones_used: List[str] = field(default_factory=list)
    last_frame: int = 0
    last_t_sim: float = 0.0


class ThreatAnalytics:
    def __init__(self):
        self.log = EventLog()
        self.telemetry = TelemetryRecorder()
        self.session = SessionInfo()
        self.signals = SignalEngine()
        self.snapshots = SnapshotStore(self.session.session_id)
        self.signal_counts: Dict[str, int] = {k: 0 for k in cfg.SIGNALS}
        self.bird_ids: set = set()
        self._announced: set = set()
        self._levels: Dict[int, str] = {}
        self._visible_prev: set = set()
        self._classes: Dict[int, str] = {}
        self.peak_risk = 0.0
        self.peak_tti: Optional[float] = None
        self.min_tti: Optional[float] = None
        self._defcon = 5
        self._calm = 0
        self.peak_defcon = 5
        self.defcon_timeline: List[Tuple[float, int, int, int]] = []
        self.critical_events = 0
        self._cond: Optional[Tuple] = None
        self.log.add("SYS", "BOOT", "GARUDA-EYE online. Sensors nominal. Awaiting contacts.")

    def reset(self) -> None:
        self.__init__()

    def note_conditions(self, frame: int, source: str, detector: str, sensor: str, weather: Tuple[str, ...],
                        conf: float, zone_px: float, size: Tuple[int, int], fps: float,
                        zone_names: Sequence[str] = ()) -> None:
        ses = self.session
        ses.source, ses.detector, ses.conf_threshold = source, detector, conf
        ses.zone_radius_px, ses.frame_size, ses.fps = zone_px, size, fps
        self.telemetry.sensor = sensor
        if sensor not in ses.sensors_used:
            ses.sensors_used.append(sensor)
        for w in weather:
            if w not in ses.weather_used:
                ses.weather_used.append(w)
        for zn in zone_names:
            if zn not in ses.zones_used:
                ses.zones_used.append(zn)
        cond = (sensor, weather, tuple(zone_names))
        if self._cond is not None and cond != self._cond:
            wx = "+".join(weather) if weather else "CLEAR"
            self.log.add("SYS", "CONFIG", f"Sensor {sensor} | weather {wx} | conf >= {conf:.2f} | "
                                          f"zones: {', '.join(zone_names) or 'none'}", None, frame)
        self._cond = cond

    def _set_defcon(self, new: int, frame: int, t_sim: float) -> None:
        old = self._defcon
        self._defcon = new
        self.peak_defcon = min(self.peak_defcon, new)
        self.defcon_timeline.append((round(t_sim, 2), frame, old, new))
        name = cfg.DEFCON_META[new][0]
        lvl = "ALERT" if new <= 2 else ("WARN" if new == 3 else "INFO")
        verb = "RAISED" if new < old else "RELAXED"
        self.log.add(lvl, "DEFCON", f"POSTURE {verb}: DEFCON {old} -> {new} ({name})", None, frame)

    def _describe(self, ev: ActiveSignal, tr: Optional[Track], a: Optional[ThreatAssessment]) -> str:
        tag = f"TRK-{ev.track_id:03d}"
        lab = cfg.CLASS_META.get(ev.cls, cfg.CLASS_META["unknown"])["label"]
        stamp = datetime.now().strftime("%H:%M:%S")
        spd = f" spd {a.speed_kmh:.0f}km/h hdg {a.heading:03.0f}" if a is not None else ""
        if ev.sig == "SIG-SAFE":
            return f"SIG-SAFE {tag} {lab} - friendly/authorized, no action | {ev.sector}"
        if ev.sig == "SIG-INTRUSION":
            return (f"SIG-INTRUSION {tag} {lab} persisted >= {cfg.INTRUSION_PERSISTENCE_S:.1f}s in {ev.zone_name} "
                    f"| {ev.sector} | {stamp}")
        if ev.sig == "SIG-UAV":
            proj = ""
            if tr is not None and tr.speed_px > 12:
                px, py = tr.ghost_positions([cfg.GHOST_STEPS_S[-1]])[0]
                proj = f" | projected T+{cfg.GHOST_STEPS_S[-1]:.1f}s ({px:.0f},{py:.0f})"
            risk = f" risk {a.score:.0f}%" if a is not None else ""
            return f"SIG-UAV {tag} {lab} {ev.severity}{risk}{spd}{proj} | {ev.sector}"
        if ev.sig == "SIG-AIR-STRIKE":
            return f"SIG-AIR-STRIKE {tag} {lab} - AERIAL THREAT{spd} | {ev.sector}"
        tti = f" | TTI {ev.tti_s:.1f}s" if ev.tti_s is not None and ev.state == "APPROACH" else ""
        return f"SIG-DANGER-ZONE {tag} {lab} {ev.state} {ev.zone_name}{tti} | {ev.sector}"

    def update(self, frame: int, t_sim: float, tracks: List[Track], assess: Dict[int, ThreatAssessment],
               lost_ids: List[int], breaches: Optional[Dict[int, Tuple[float, Tuple[float, float]]]] = None,
               contacts: Sequence[ZoneContact] = (), zones: Sequence[cfg.DangerZone] = (),
               size: Tuple[int, int] = (cfg.FRAME_WIDTH, cfg.FRAME_HEIGHT),
               params: Optional[SignalParams] = None, fps: float = cfg.NOMINAL_FPS) -> FrameAnalytics:
        fa = FrameAnalytics()
        params = params or SignalParams()
        visible = {t.id for t in tracks}
        self.session.last_frame, self.session.last_t_sim = frame, t_sim
        by_id = {t.id: t for t in tracks}

        # ---- acquisition / reclassification
        for t in tracks:
            a = assess[t.id]
            tag = f"TRK-{t.id:03d}"
            cls = t.tactical
            if t.id not in self._announced:
                self._announced.add(t.id)
                self._classes[t.id] = cls
                if cls == cfg.BIRD_CLUTTER:
                    self.bird_ids.add(t.id)
                    self.log.add("INFO", "NOISE", f"{tag} classified BIRD/CLUTTER (conf {t.conf:.2f}) - filtered from alert queue", t.id, frame)
                elif cls in cfg.HOSTILE_AIR:
                    self.log.add("WARN", "ACQUIRE", f"{tag} {cfg.short_label(cls)} ACQUIRED conf {t.conf:.2f} hdg {a.heading:03.0f} spd {a.speed_kmh:.0f} km/h", t.id, frame)
            elif cls != self._classes.get(t.id) and (t.verified or cls in cfg.PERSON_CLASSES or cls in cfg.AERIAL_CLASSES):
                old = self._classes[t.id]
                self._classes[t.id] = cls
                self.bird_ids.add(t.id) if cls == cfg.BIRD_CLUTTER else self.bird_ids.discard(t.id)
                self.log.add("INFO", "RECLASS", f"{tag} reclassified {old} -> {cls}", t.id, frame)
            if cls in cfg.HOSTILE_AIR:
                prev = self._levels.get(t.id, "LOW")
                if cfg.LEVEL_RANK[a.level] > cfg.LEVEL_RANK[prev] and a.level in ("MEDIUM", "HIGH"):
                    self.log.add("WARN", "THREAT", f"{tag} risk escalated to {a.level} {a.score:.0f}%", t.id, frame)
                elif cfg.LEVEL_RANK[a.level] < cfg.LEVEL_RANK[prev]:
                    self.log.add("INFO", "THREAT", f"{tag} de-escalated to {a.level} {a.score:.0f}%", t.id, frame)
                self._levels[t.id] = a.level

        # ---- signals
        zmap = {z.zone_id: z for z in zones}
        active, new = self.signals.update(t_sim, tracks, assess, contacts, zmap, size, params, fps)
        fa.signals, fa.new_signals = active, new
        fa.intrusion_progress = dict(self.signals.intrusion_progress)
        for ev in new:
            meta = cfg.SIGNALS[ev.sig]
            msg = self._describe(ev, by_id.get(ev.track_id), assess.get(ev.track_id))
            level = "CRITICAL" if ev.severity == "CRITICAL" else str(meta["log"])
            self.log.add(level, ev.sig, msg, ev.track_id, frame)
            self.signal_counts[ev.sig] = self.signal_counts.get(ev.sig, 0) + 1
            if ev.severity == "CRITICAL":
                fa.new_critical.append(ev)
                self.critical_events += 1
        for ev in getattr(self.signals, "cleared", []):
            if ev.sig != "SIG-SAFE":
                self.log.add("INFO", "CLEAR", f"{ev.sig} TRK-{ev.track_id:03d} condition cleared", ev.track_id, frame)
        fa.critical_triggered = bool(fa.new_critical)

        for tid in self._visible_prev - visible:
            cl = self._classes.get(tid)
            if cl in cfg.HOSTILE_AIR or cl == cfg.SUSPICIOUS_PERSON:
                self.log.add("WARN", "LOST", f"TRK-{tid:03d} {cl} contact LOST (coast limit) - last vector retained", tid, frame)
        self._visible_prev = visible

        # ---- KPIs
        cnt = lambda c: sum(1 for t in tracks if t.tactical == c)
        fa.active_drones, fa.active_jets = cnt(cfg.HOSTILE_UAV), cnt(cfg.HOSTILE_JET)
        fa.active_friendly_air, fa.active_soldiers = cnt(cfg.FRIENDLY_AIRCRAFT), cnt(cfg.FRIENDLY_SOLDIER)
        fa.active_suspicious, fa.active_birds = cnt(cfg.SUSPICIOUS_PERSON), cnt(cfg.BIRD_CLUTTER)
        fa.birds_filtered_total = len(self.bird_ids)
        hostile = [t for t in tracks if t.tactical in cfg.HOSTILE_AIR]
        speeds = [assess[t.id].speed_kmh for t in hostile]
        fa.max_speed_kmh = max(speeds) if speeds else 0.0
        fa.mean_speed_kmh = float(np.mean(speeds)) if speeds else 0.0
        fa.max_drone_risk = max((assess[t.id].score for t in hostile), default=0.0)
        if hostile:
            lead = max(hostile, key=lambda t: assess[t.id].score)
            fa.lead_id = lead.id
            fa.lead_eta_s = assess[lead.id].eta_s
            br = (breaches or {}).get(lead.id)
            fa.lead_breach_s = br[0] if br else None
            fa.lead_inside = assess[lead.id].inside
        states: Dict[str, str] = {}
        for c in contacts:
            if c.state == "BREACH" or states.get(c.zone_id) != "BREACH":
                states[c.zone_id] = c.state
        # only zones whose SIG-DANGER-ZONE / INTRUSION signal is live count as breached for the UI
        sig_zones = {s.zone_id: s.state or "BREACH" for s in active if s.zone_id}
        fa.zone_states = {zid: sig_zones.get(zid, "CLEAR") for zid in zmap}
        fa.zone_breaches = sum(1 for s in active if s.sig == "SIG-DANGER-ZONE" and s.state == "BREACH")
        ttis = [(c.tti_s, c.zone_name) for c in contacts if c.state == "APPROACH" and c.tti_s is not None]
        if ttis:
            fa.lead_tti_s, fa.lead_tti_zone = min(ttis)
            self.min_tti = fa.lead_tti_s if self.min_tti is None else min(self.min_tti, fa.lead_tti_s)

        # ---- DEFCON posture (risk + signals), hysteresis on relax
        raw = defcon_from(fa.max_drone_risk, len(hostile))
        rank = max((s.rank for s in active), default=0)
        if rank >= 3:
            raw = 1
        elif rank == 2:
            raw = min(raw, 2)
        elif fa.intrusion_progress:
            raw = min(raw, 3)
        if raw < self._defcon:
            self._set_defcon(raw, frame, t_sim)
            self._calm = 0
        elif raw > self._defcon:
            self._calm += 1
            if self._calm >= cfg.DEFCON_DOWNGRADE_HOLD_FRAMES:
                self._set_defcon(raw, frame, t_sim)
                self._calm = 0
        else:
            self._calm = 0
        fa.defcon = self._defcon
        self.peak_risk = max(self.peak_risk, fa.max_drone_risk)
        self.telemetry.record(frame, t_sim, tracks, assess)
        return fa
