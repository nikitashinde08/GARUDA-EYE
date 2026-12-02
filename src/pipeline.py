"""
End-to-end processing pipeline
==============================
frame -> weather degradation -> sensor rendering (EO / thermal / night vision) ->
detector (+SAHI / ONNX) -> ByteTrack+Kalman -> affiliation resolver (tactical class) ->
risk engine -> zone monitor (breach / approach / TTI) -> signal engine (SIG-*) ->
HUD overlay -> evidence snapshots on CRITICAL signals.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import settings as cfg
from src import overlay
from src.analytics import (FrameAnalytics, RiskEngine, SignalParams, ThreatAnalytics, ThreatAssessment,
                           ZoneMonitor, Zone)
from src.detector import AffiliationResolver, BaseDetector, Detection
from src.effects import SensorEngine, WeatherEngine, visibility
from src.tracker import ByteTrackLite, Track
from src.video_sources import FrameSource


@dataclass
class RuntimeParams:
    conf: float = 0.50
    fog: float = 0.0
    haze: float = 0.0
    blur: float = 0.0
    lowlight: float = 0.0
    sensor: str = "EO VISIBLE"
    show_trails: bool = True
    show_pred: bool = True
    show_zone: bool = True                       # protected ring (risk reference)
    zone_radius_frac: float = 0.14
    # --- GARUDA-EYE additions
    zones: Tuple[cfg.DangerZone, ...] = ()       # active danger zones
    show_danger_zones: bool = True
    aircraft_policy: str = cfg.IFF_AIRCRAFT_POLICIES[0]
    person_policy: str = cfg.PERSON_POLICIES[0]
    friendly_zone_alerts: bool = False
    persistence_s: float = cfg.INTRUSION_PERSISTENCE_S
    margin_frac: float = cfg.ZONE_APPROACH_MARGIN_FRAC
    tti_horizon_s: float = cfg.ZONE_TTI_HORIZON_S
    snapshots: bool = True


@dataclass
class FrameResult:
    frame_bgr: np.ndarray
    frame_idx: int
    t_sim: float
    tracks: List[Track]
    assessments: Dict[int, ThreatAssessment]
    stats: FrameAnalytics
    detections: List[Detection]
    fps: float
    latency_ms: float            # detector inference latency
    zone: Zone
    size: tuple
    pipeline_ms: float = 0.0     # whole-frame processing time
    no_signal: bool = False
    contacts: list = field(default_factory=list)


class CounterUASPipeline:
    def __init__(self, source: FrameSource, detector: BaseDetector):
        self.source = source
        self.detector = detector
        self.tracker = ByteTrackLite(cfg.TrackerConfig())
        self.risk = RiskEngine()
        self.analytics = ThreatAnalytics()
        self.resolver = AffiliationResolver()
        self.zone_monitor = ZoneMonitor()
        self.weather = WeatherEngine()
        self.sensors = SensorEngine()
        self.frame_no = 0
        self._fps = 0.0
        self._prev_t: Optional[float] = None
        self.last_result: Optional[FrameResult] = None
        self.last_meta: dict = {}

    # -- lifecycle ----------------------------------------------------------
    def set_source(self, source: FrameSource) -> None:
        try:
            self.source.release()
        except Exception:  # noqa: BLE001
            pass
        self.source = source
        self.reset()

    def set_detector(self, detector: BaseDetector) -> None:
        self.detector = detector

    def reset(self) -> None:
        self.tracker.reset()
        self.risk.reset()
        self.analytics.reset()
        self.resolver.reset()
        self.frame_no = 0
        self._prev_t = None
        self.last_result = None

    # -- one step -----------------------------------------------------------
    def step(self, p: RuntimeParams) -> Optional[FrameResult]:
        t0 = time.perf_counter()
        if self.source.is_live and hasattr(self.source, "set_fps_limit"):
            pass  # fps limit is configured by the UI through source.set_fps_limit()
        packet = self.source.read()
        if packet is None:
            return None
        frame, meta = packet
        self.last_meta = meta
        H, W = frame.shape[:2]

        # Link lost: show the NO SIGNAL slate, keep the last analytics untouched.
        if meta.get("no_signal"):
            stats = self.last_result.stats if self.last_result else FrameAnalytics()
            zone0: Zone = (W * 0.5, H * 0.55, p.zone_radius_frac * min(W, H))
            res = FrameResult(frame, self.frame_no, self._prev_t or 0.0, [], {}, stats, [], self._fps, 0.0,
                              zone0, (W, H), 0.0, True)
            return res

        self.frame_no += 1
        fps_nom = max(1.0, self.source.fps)
        t_sim = float(meta.get("t", self.frame_no / fps_nom))
        dt = (1.0 / fps_nom) if self._prev_t is None else float(np.clip(t_sim - self._prev_t, 1 / 120, 0.5))
        self._prev_t = t_sim

        meta["visibility"] = visibility(p.fog, p.haze, p.blur, p.lowlight, p.sensor)
        ll = 0.0 if p.sensor.startswith("THERMAL") else p.lowlight   # thermal is unaffected by darkness
        degraded = self.weather.apply(frame, p.fog, p.haze, p.blur, ll)
        degraded = self.sensors.apply(degraded, p.sensor)

        dets = self.detector.detect(degraded, meta, cfg.DETECTOR_FLOOR)
        tracks = self.tracker.update(dets, dt, high_thresh=p.conf)
        self.resolver.resolve(tracks, p.zones, (W, H), p.aircraft_policy, p.person_policy)

        zone: Zone = (W * 0.5, H * 0.55, p.zone_radius_frac * min(W, H))
        assess = self.risk.evaluate(tracks, zone)
        breaches = {}
        for t in tracks:
            if t.tactical in cfg.HOSTILE_AIR or t.tactical == "unknown":
                b = t.predict_breach(zone, cfg.BREACH_HORIZON_S)
                if b is not None:
                    breaches[t.id] = b
        contacts = self.zone_monitor.evaluate(tracks, p.zones, (W, H), p.margin_frac, p.tti_horizon_s)

        wx_names = tuple(n for n, v in (("FOG", p.fog), ("HAZE", p.haze), ("BLUR", p.blur), ("LOW-LUX", p.lowlight)) if v > 0)
        self.analytics.note_conditions(self.frame_no, self.source.name, self.detector.name, p.sensor, wx_names,
                                       p.conf, zone[2], (W, H), fps_nom, [z.name for z in p.zones])
        sp = SignalParams(p.persistence_s, p.friendly_zone_alerts, p.margin_frac, p.tti_horizon_s)
        stats = self.analytics.update(self.frame_no, t_sim, tracks, assess, self.tracker.lost_ids, breaches,
                                      contacts, p.zones, (W, H), sp, fps_nom)

        hud = {"clock": datetime.now().strftime("%H:%M:%S"),
               "sensor": p.sensor,
               "det": f"DET: {self.detector.name}  {self.detector.last_latency_ms:.0f}ms",
               "wx": "WX: " + "+".join(wx_names) if wx_names else "WX: CLEAR"}
        annotated = overlay.draw_scene(degraded.copy(), tracks, assess, zone, self.frame_no, p.show_trails,
                                       p.show_pred, p.show_zone, hud, breaches,
                                       zones=p.zones if p.show_danger_zones else (), stats=stats,
                                       persistence_s=p.persistence_s, contacts=contacts)
        self.sensors.draw_scale(annotated, p.sensor)

        # Evidence capture: every CRITICAL signal that fired this frame (annotated frame, stamped).
        if p.snapshots:
            for ev in stats.new_critical:
                msg = self.analytics._describe(ev, None, assess.get(ev.track_id))
                snap = self.analytics.snapshots.capture(annotated, ev, t_sim, self.frame_no, msg)
                if snap:
                    self.analytics.log.add("INFO", "EVIDENCE", f"Snapshot saved: {snap.filename}", ev.track_id, self.frame_no)

        dtw = time.perf_counter() - t0
        inst = 1.0 / dtw if dtw > 0 else 0.0
        self._fps = inst if self._fps == 0 else 0.9 * self._fps + 0.1 * inst
        res = FrameResult(annotated, self.frame_no, t_sim, tracks, assess, stats, dets, self._fps,
                          self.detector.last_latency_ms, zone, (W, H), dtw * 1000.0, False, contacts)
        self.last_result = res
        return res
