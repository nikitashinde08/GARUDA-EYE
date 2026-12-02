"""Logic tests for the signal engine, persistence rule, TTI geometry and evidence snapshots.
Run:  python tests/test_signals.py"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from config import settings as cfg
from src.analytics import ray_polygon_tti, signed_distance
from src.detector import SimulatedDetector
from src.pipeline import CounterUASPipeline, RuntimeParams
from src.video_sources import SyntheticSkySource

ZONES = tuple(cfg.PRESET_ZONES[z] for z in cfg.DEFAULT_ACTIVE_ZONES)

def run(scenario, seconds):
    pl = CounterUASPipeline(SyntheticSkySource(scenario=scenario), SimulatedDetector())
    p = RuntimeParams(zones=ZONES)
    ev = []
    for _ in range(int(seconds * cfg.NOMINAL_FPS)):
        r = pl.step(p)
        ev += [(r.t_sim, e) for e in r.stats.new_signals]
    return pl, ev

# --- geometry -------------------------------------------------------------
poly = cfg.PRESET_ZONES["SECTOR_ALPHA"].px_polygon(960, 540)
assert signed_distance(poly, (480, 297)) > 0 and signed_distance(poly, (10, 10)) < 0
tti, hit = ray_polygon_tti(np.array([480.0, 0.0]), np.array([0.0, 100.0]), poly)   # straight down at 100 px/s
assert abs(tti - (0.40 * 540) / 100) < 1e-6 and abs(hit[1] - 216) < 1e-6, (tti, hit)
assert ray_polygon_tti(np.array([480.0, 0.0]), np.array([0.0, -100.0]), poly) is None   # moving away
print("geometry + TTI ok")

# --- SIG-SAFE ---------------------------------------------------------------
pl, ev = run("SIG-SAFE", 8)
sigs = {e.sig for _, e in ev}
assert "SIG-SAFE" in sigs and not (sigs & {"SIG-INTRUSION", "SIG-UAV", "SIG-AIR-STRIKE", "SIG-DANGER-ZONE"}), sigs
assert not pl.analytics.snapshots.items
print("SIG-SAFE ok (no critical, no snapshots)")

# --- SIG-INTRUSION: >= 3.0 s persistence ----------------------------------------
pl, ev = run("SIG-INTRUSION", 14)
intr = [(t, e) for t, e in ev if e.sig == "SIG-INTRUSION"]
assert intr, "intrusion never fired"
t_fire = intr[0][0]
# when did that track first stand inside the forest zone? -> reconstruct from the log of the telemetry
tid = intr[0][1].track_id
rows = [r for r in pl.analytics.telemetry.rows if r[3] == tid]
print("SIG-INTRUSION fired at t=%.2fs on TRK-%03d" % (t_fire, tid))
assert t_fire >= cfg.INTRUSION_PERSISTENCE_S + 1.5, "fired implausibly early"   # spawn at 2s + walk-in time + 3 s
print("SIG-INTRUSION ok")

# --- SIG-UAV --------------------------------------------------------------------
pl, ev = run("SIG-UAV", 6)
assert any(e.sig == "SIG-UAV" for _, e in ev); print("SIG-UAV ok")

# --- SIG-AIR-STRIKE + evidence ---------------------------------------------------
pl, ev = run("SIG-AIR-STRIKE", 8)
assert any(e.sig == "SIG-AIR-STRIKE" and e.severity == "CRITICAL" for _, e in ev)
assert pl.analytics.snapshots.items and Path(pl.analytics.snapshots.items[0].path).exists()
print("SIG-AIR-STRIKE ok, snapshot:", pl.analytics.snapshots.items[0].filename)

# --- SIG-DANGER-ZONE with TTI ------------------------------------------------------
pl, ev = run("SIG-DANGER-ZONE", 8)
dz = [e for _, e in ev if e.sig == "SIG-DANGER-ZONE"]
assert any(e.state == "APPROACH" and e.tti_s is not None for e in dz), "no APPROACH with TTI"
assert any(e.state == "BREACH" for e in dz), "no BREACH"
print("SIG-DANGER-ZONE ok, first TTI = %.1fs" % next(e.tti_s for e in dz if e.state == "APPROACH"))
print("ALL PASS")

# --- strict persistence check: gap between first in-zone verification and the alert >= 3.0 s ----
pl = CounterUASPipeline(SyntheticSkySource(scenario="SIG-INTRUSION"), SimulatedDetector())
p = RuntimeParams(zones=ZONES)
t_first = t_fire = None
for _ in range(14 * cfg.NOMINAL_FPS):
    r = pl.step(p)
    if t_first is None and r.stats.intrusion_progress:
        t_first = r.t_sim
    if t_fire is None and any(e.sig == "SIG-INTRUSION" for e in r.stats.new_signals):
        t_fire = r.t_sim
gap = t_fire - t_first
print("verification started %.2fs, alert %.2fs, gap %.2fs" % (t_first, t_fire, gap))
assert gap >= cfg.INTRUSION_PERSISTENCE_S - 1e-6, gap

# --- brief transit must NOT alert: same scene but persistence requirement of 30 s ---
pl = CounterUASPipeline(SyntheticSkySource(scenario="SIG-INTRUSION"), SimulatedDetector())
p = RuntimeParams(zones=ZONES, persistence_s=30.0)
fired = False
for _ in range(14 * cfg.NOMINAL_FPS):
    fired |= any(e.sig == "SIG-INTRUSION" for e in pl.step(p).stats.new_signals)
assert not fired
print("persistence gate suppresses short presence: ok")
print("PERSISTENCE PASS")
