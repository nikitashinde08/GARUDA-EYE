"""
Tactical Intelligence Briefing generator
========================================
Turns the live analytics state into an audit-ready package, on demand:

    GARUDA_Briefing_<session>.zip
      |- briefing.html         self-contained, print-to-PDF-ready report (inline SVG charts)
      |- event_log.csv         every threat / system event, ISO-8601 timestamps
      |- tracking_telemetry.csv per-frame kinematics + risk for every confirmed track
      |- track_register.csv    one summary row per track
      |- summary.json          machine-readable session summary
      |- MANIFEST.sha256       SHA-256 of every file above (tamper evidence)

Nothing here touches the Streamlit runtime, so it can be unit-tested headless.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import html
import io
import json
import zipfile
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import settings as cfg
from src.analytics import TelemetryRecorder, ThreatAnalytics

VERSION = cfg.APP_VERSION
_TEL = {c: i for i, c in enumerate(TelemetryRecorder.COLUMNS)}   # column name -> index
_UAV = (cfg.HOSTILE_UAV, cfg.HOSTILE_JET, "unknown")      # hostile aerial classes


# ==========================================================================
# Aggregation
# ==========================================================================
def build_track_register(an: ThreatAnalytics) -> List[dict]:
    """One summary dict per track, computed from the full telemetry buffer."""
    zr = an.session.zone_radius_px
    by_id: Dict[int, List[list]] = {}
    for r in an.telemetry.rows:
        by_id.setdefault(r[_TEL["track_id"]], []).append(r)

    out = []
    for tid, rows in sorted(by_id.items()):
        speeds = np.array([r[_TEL["speed_kmh_est"]] for r in rows], float)
        risk = np.array([r[_TEL["risk_pct"]] for r in rows], float)
        dist = np.array([r[_TEL["dist_to_zone_px"]] for r in rows], float)
        levels = [r[_TEL["risk_level"]] for r in rows]
        peak_level = max(levels, key=lambda l: cfg.LEVEL_RANK[l])
        final_cls = rows[-1][_TEL["class"]]
        is_uav = final_cls in _UAV
        out.append({
            "track_id": tid,
            "class": final_cls,
            "first_seen_iso": rows[0][_TEL["timestamp"]],
            "first_frame": rows[0][_TEL["frame"]],
            "last_frame": rows[-1][_TEL["frame"]],
            "first_t_s": rows[0][_TEL["t_sim_s"]],
            "last_t_s": rows[-1][_TEL["t_sim_s"]],
            "duration_s": round(rows[-1][_TEL["t_sim_s"]] - rows[0][_TEL["t_sim_s"]], 2),
            "observations": len(rows),
            "coasting_frames": sum(1 for r in rows if r[_TEL["state"]] == "COASTING"),
            "max_speed_kmh": round(float(speeds.max()), 1),
            "mean_speed_kmh": round(float(speeds.mean()), 1),
            "max_risk_pct": round(float(risk.max()), 1),
            "peak_level": peak_level if is_uav else "N/A",
            "min_dist_to_zone_px": round(float(dist.min()), 1),
            "zone_breach": bool(is_uav and zr > 0 and dist.min() <= zr),
            "mean_conf": round(float(np.mean([r[_TEL["conf"]] for r in rows])), 3),
        })
    return out


def build_summary(an: ThreatAnalytics, register: Optional[List[dict]] = None) -> dict:
    reg = register if register is not None else build_track_register(an)
    ses = an.session
    uav = [t for t in reg if t["class"] in _UAV]
    birds = [t for t in reg if t["class"] == cfg.BIRD_CLUTTER]
    air = [t for t in reg if t["class"] == cfg.FRIENDLY_AIRCRAFT]
    n_of = lambda c: sum(1 for t in reg if t["class"] == c)
    first_contact = min((t["first_t_s"] for t in uav), default=None)
    crit = [e for e in an.log.all if e.level == "CRITICAL"]
    first_crit_t = next((t for (t, _f, _o, n) in an.defcon_timeline if n == 1), None)
    counts: Dict[str, int] = {}
    for e in an.log.all:
        counts[e.level] = counts.get(e.level, 0) + 1
    return {
        "session_id": ses.session_id,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "session_started": ses.started_at.astimezone().isoformat(timespec="seconds"),
        "software": VERSION,
        "source": ses.source,
        "detector": ses.detector,
        "frame_size": list(ses.frame_size),
        "frames_processed": ses.last_frame,
        "session_duration_s": round(ses.last_t_sim, 2),
        "sensor_modes_used": ses.sensors_used,
        "weather_conditions_used": ses.weather_used,
        "confidence_threshold": ses.conf_threshold,
        "protected_zone_radius_px": round(ses.zone_radius_px, 1),
        "tracks_total": len(reg),
        "tracks_uav": len(uav),
        "tracks_avian_filtered": len(an.bird_ids),
        "tracks_avian_in_register": len(birds),
        "tracks_civil_aircraft": len(air),
        "tracks_hostile_uav": n_of(cfg.HOSTILE_UAV),
        "tracks_hostile_jet": n_of(cfg.HOSTILE_JET),
        "tracks_friendly_soldier": n_of(cfg.FRIENDLY_SOLDIER),
        "tracks_suspicious_person": n_of(cfg.SUSPICIOUS_PERSON),
        "signal_counts": dict(an.signal_counts),
        "evidence_snapshots": len(an.snapshots.items),
        "danger_zones_used": list(ses.zones_used),
        "min_tti_s": None if an.min_tti is None else round(an.min_tti, 2),
        "uav_zone_breaches": sum(1 for t in uav if t["zone_breach"]),
        "peak_uav_risk_pct": round(an.peak_risk, 1),
        "peak_defcon": an.peak_defcon,
        "peak_posture": cfg.POSTURE_TIERS[an.peak_defcon][0],
        "critical_events": an.critical_events,
        "first_uav_contact_t_s": first_contact,
        "first_defcon1_t_s": first_crit_t,
        "defcon_transitions": [{"t_s": t, "frame": f, "from": a, "to": b} for (t, f, a, b) in an.defcon_timeline],
        "events_by_level": counts,
        "telemetry_rows": len(an.telemetry.rows),
        "telemetry_truncated": an.telemetry.truncated,
        "critical_event_count_log": len(crit),
    }


# ==========================================================================
# CSV helpers
# ==========================================================================
def _register_csv(reg: List[dict]) -> str:
    buf = io.StringIO()
    if not reg:
        return "track_id\n"
    w = csv.DictWriter(buf, fieldnames=list(reg[0].keys()))
    w.writeheader()
    w.writerows(reg)
    return buf.getvalue()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ==========================================================================
# Inline SVG charts (no JS, print-safe)
# ==========================================================================
def _downsample(pts: List[Tuple[float, float]], n: int = 260) -> List[Tuple[float, float]]:
    if len(pts) <= n:
        return pts
    idx = np.linspace(0, len(pts) - 1, n).astype(int)
    return [pts[i] for i in idx]


def _svg_risk_chart(an: ThreatAnalytics, reg: List[dict], w: int = 900, h: int = 280) -> str:
    uav = sorted([t for t in reg if t["class"] in _UAV], key=lambda t: -t["max_risk_pct"])[:6]
    tmax = max(an.session.last_t_sim, 1.0)
    L, R, T, B = 46, 44, 12, 30
    pw, ph = w - L - R, h - T - B
    X = lambda t: L + pw * (t / tmax)
    Y = lambda v: T + ph * (1 - v / 100.0)
    g = [f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" class="chart" role="img" aria-label="UAV risk over time">']
    for v, label, col in ((0, "0", "#6B7C93"), (35, "MED 35", cfg.LEVEL_COLORS["MEDIUM"]),
                           (65, "HIGH 65", cfg.LEVEL_COLORS["HIGH"]), (85, "CRIT 85", cfg.LEVEL_COLORS["CRITICAL"]),
                           (100, "100", "#6B7C93")):
        g.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{w - R}" y2="{Y(v):.1f}" stroke="{col}" stroke-opacity=".35" stroke-dasharray="4 4"/>')
        g.append(f'<text x="{L - 6}" y="{Y(v) + 3:.1f}" text-anchor="end" fill="{col}" font-size="9">{label}</text>')
    ticks = 6
    for i in range(ticks + 1):
        tv = tmax * i / ticks
        g.append(f'<text x="{X(tv):.1f}" y="{h - 10}" text-anchor="middle" fill="#6B7C93" font-size="9">{tv:.0f}s</text>')
    for (t_s, _f, _a, new) in an.defcon_timeline:           # DEFCON change markers
        if new <= 2:
            g.append(f'<line x1="{X(t_s):.1f}" y1="{T}" x2="{X(t_s):.1f}" y2="{T + ph}" stroke="{cfg.DEFCON_META[new][1]}" stroke-opacity=".5"/>')
    palette = ["#00E5FF", "#FFB020", "#FF2A6D", "#00FFA3", "#B28DFF", "#FF6B35"]
    by_id: Dict[int, List[Tuple[float, float]]] = {}
    for r in an.telemetry.rows:
        if r[_TEL["track_id"]] in {t["track_id"] for t in uav}:
            by_id.setdefault(r[_TEL["track_id"]], []).append((r[_TEL["t_sim_s"]], r[_TEL["risk_pct"]]))
    for i, t in enumerate(uav):
        pts = _downsample(by_id.get(t["track_id"], []))
        if len(pts) < 2:
            continue
        d = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in pts)
        g.append(f'<polyline fill="none" stroke="{palette[i % 6]}" stroke-width="1.8" points="{d}"/>')
        g.append(f'<text x="{X(pts[-1][0]) + 3:.1f}" y="{Y(pts[-1][1]) + 3:.1f}" fill="{palette[i % 6]}" font-size="9">T{t["track_id"]:03d}</text>')
    if not uav:
        g.append(f'<text x="{w / 2}" y="{h / 2}" text-anchor="middle" fill="#6B7C93" font-size="13">NO UAV CONTACTS RECORDED</text>')
    g.append("</svg>")
    return "".join(g)


def _svg_trajectories(an: ThreatAnalytics, reg: List[dict], w_px: int = 900) -> str:
    fw, fh = an.session.frame_size if all(an.session.frame_size) else (960, 540)
    scale = w_px / fw
    svg = [f'<svg viewBox="0 0 {fw} {fh}" xmlns="http://www.w3.org/2000/svg" class="chart" role="img" aria-label="Track map">',
           f'<rect width="{fw}" height="{fh}" fill="#050a12"/>']
    for gx in range(0, fw, 80):
        svg.append(f'<line x1="{gx}" y1="0" x2="{gx}" y2="{fh}" stroke="#00E5FF" stroke-opacity=".07"/>')
    for gy in range(0, fh, 80):
        svg.append(f'<line x1="0" y1="{gy}" x2="{fw}" y2="{gy}" stroke="#00E5FF" stroke-opacity=".07"/>')
    zr = an.session.zone_radius_px
    if zr > 0:
        svg.append(f'<circle cx="{fw * 0.5:.0f}" cy="{fh * 0.55:.0f}" r="{zr:.0f}" fill="#FF2A6D" fill-opacity=".08" stroke="#FF2A6D" stroke-dasharray="6 5"/>')
        svg.append(f'<text x="{fw * 0.5:.0f}" y="{fh * 0.55 + zr + 14:.0f}" text-anchor="middle" fill="#FF2A6D" font-size="11">PROTECTED ZONE</text>')
    meta = {t["track_id"]: t for t in reg}
    paths: Dict[int, List[Tuple[float, float]]] = {}
    for r in an.telemetry.rows:
        paths.setdefault(r[_TEL["track_id"]], []).append(
            (0.5 * (r[_TEL["x1"]] + r[_TEL["x2"]]), 0.5 * (r[_TEL["y1"]] + r[_TEL["y2"]])))
    for tid, pts in paths.items():
        m = meta[tid]
        pts = _downsample(pts, 220)
        if len(pts) < 2:
            continue
        uav = m["class"] in _UAV
        col = cfg.LEVEL_COLORS.get(m["peak_level"], "#00E5FF") if uav else cfg.CLASS_COLORS.get(m["class"], "#8FA3BF")
        d = " ".join(f"{x:.0f},{y:.0f}" for x, y in pts)
        svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="{2.4 if uav else 1}" stroke-opacity="{1 if uav else .45}" points="{d}"/>')
        x, y = pts[-1]
        svg.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{4 if uav else 2.5}" fill="{col}"/>')
        if uav:
            svg.append(f'<text x="{x + 7:.0f}" y="{y - 6:.0f}" fill="{col}" font-size="11">T{tid:03d}</text>')
    svg.append("</svg>")
    return "".join(svg)


# ==========================================================================
# HTML report
# ==========================================================================
_REPORT_CSS = """
.snaps{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}
.snaps figure{margin:0;border:1px solid #8aa3b5;padding:6px}.snaps img{width:100%;display:block}
.snaps figcaption{font-size:11px;margin-top:5px;line-height:1.4}
:root{--bg:#07090E;--panel:#0d1420;--edge:#1c2c40;--cy:#00E5FF;--gr:#00FFA3;--am:#FFB020;--rd:#FF2A6D;--tx:#C8D6E5;--dim:#6B7C93}
*{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--tx);font:14px/1.55 'Segoe UI',Roboto,Helvetica,Arial,sans-serif}
.wrap{position:relative;max-width:1040px;margin:0 auto;padding:28px 22px 60px}
.mark{text-align:center;font:700 10px/1.5 Consolas,monospace;letter-spacing:.14em;padding:7px 10px;border:1px solid var(--am);color:var(--am);border-radius:4px}
h1{font:900 26px/1.2 'Segoe UI',sans-serif;letter-spacing:.16em;color:var(--cy);margin:22px 0 2px}
h2{font:700 13px/1 Consolas,monospace;letter-spacing:.28em;color:var(--cy);margin:34px 0 12px;padding-bottom:8px;border-bottom:1px solid var(--edge);text-transform:uppercase}
.sub{color:var(--dim);font:12px Consolas,monospace;letter-spacing:.06em}
.posture{margin:18px 0;padding:18px 22px;border-radius:12px;border:1px solid var(--c);background:linear-gradient(100deg,rgba(255,255,255,.04),transparent);box-shadow:0 0 24px color-mix(in srgb,var(--c) 30%,transparent)}
.posture b{font:900 30px/1 'Segoe UI';letter-spacing:.2em;color:var(--c)} .posture span{color:var(--dim);font:12px Consolas,monospace;letter-spacing:.14em}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
.k{background:var(--panel);border:1px solid var(--edge);border-radius:10px;padding:12px 14px}
.k i{display:block;font:normal 10px Consolas,monospace;letter-spacing:.2em;color:var(--dim)} .k b{font:700 24px/1.3 'Segoe UI';color:var(--cy)}
p.lead{background:var(--panel);border-left:3px solid var(--cy);padding:12px 16px;border-radius:0 8px 8px 0}
table{width:100%;border-collapse:collapse;font:12px Consolas,monospace} th{color:var(--dim);text-align:left;font-weight:400;letter-spacing:.1em;padding:6px 8px;border-bottom:1px solid var(--edge)}
td{padding:6px 8px;border-bottom:1px solid rgba(255,255,255,.05);vertical-align:top} tr:hover td{background:rgba(0,229,255,.05)}
.pill{display:inline-block;padding:1px 8px;border-radius:5px;font:700 10px Consolas,monospace;letter-spacing:.1em;color:#07090E}
.lv-INFO td:nth-child(2){color:#8fd9bf} .lv-SYS td:nth-child(2){color:#7fa0b8} .lv-WARN td:nth-child(2){color:var(--am)} .lv-ALERT td:nth-child(2){color:#FF6B35} .lv-CRITICAL td{color:#FF8FB0}
.chart{width:100%;height:auto;border:1px solid var(--edge);border-radius:10px;background:#050a12}
.hash{font:11px Consolas,monospace;color:var(--dim);word-break:break-all} ul.lim li{margin:4px 0;color:var(--tx)}
.foot{margin-top:40px;color:var(--dim);font:11px Consolas,monospace;text-align:center;letter-spacing:.1em}
.btn{position:absolute;right:22px;top:78px;background:var(--cy);color:#07090E;border:0;border-radius:8px;padding:9px 14px;font:700 11px Consolas,monospace;letter-spacing:.14em;cursor:pointer}
@media (max-width:760px){.kpis{grid-template-columns:repeat(2,1fr)}}
@media print{body{background:#fff;color:#111}.btn{display:none}.k,.posture,p.lead{background:#f4f7fa;border-color:#9ab}.chart{border-color:#9ab}h1,h2,.k b{color:#06566b}
 td,th{color:#111!important;border-color:#cdd}.mark{color:#7a4a00;border-color:#7a4a00}}
"""


def _snapshot_gallery(an: ThreatAnalytics) -> str:
    """Latest evidence snapshots embedded as base64 JPEG (report stays a single self-contained file)."""
    items = an.snapshots.items[-cfg.SNAPSHOT_REPORT_COUNT:]
    if not items:
        return '<p class="sub">No CRITICAL signal fired in this session, so no evidence snapshots were captured.</p>'
    figs = []
    for sn in reversed(items):
        img = cv2.imread(sn.path)
        if img is None:
            continue
        h, w = img.shape[:2]
        if w > 640:
            img = cv2.resize(img, (640, int(h * 640 / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            continue
        b64 = base64.b64encode(buf.tobytes()).decode()
        cap = f"{sn.sig} [{sn.severity}] TRK-{sn.track_id:03d} {sn.zone} &middot; {sn.iso[11:19]} &middot; frame {sn.frame}"
        figs.append(f'<figure><img alt="{html.escape(sn.sig)}" src="data:image/jpeg;base64,{b64}"><figcaption>{cap}'
                    f'<br>{html.escape(sn.message)}</figcaption></figure>')
    return '<div class="snaps">' + "".join(figs) + "</div>"


def _pill(level: str) -> str:
    col = cfg.LEVEL_COLORS.get(level, "#6B7C93")
    return f'<span class="pill" style="background:{col}">{html.escape(level)}</span>'


def _narrative(sm: dict) -> str:
    dur = sm["session_duration_s"]
    sc = sm["signal_counts"]
    parts = [f"During a {dur:.0f} s monitoring session GARUDA-EYE maintained {sm['tracks_total']} confirmed track(s): "
             f"{sm['tracks_hostile_uav']} hostile UAV, {sm['tracks_hostile_jet']} hostile jet, {sm['tracks_civil_aircraft']} friendly aircraft, "
             f"{sm['tracks_friendly_soldier']} friendly soldier, {sm['tracks_suspicious_person']} suspicious person and "
             f"{sm['tracks_avian_in_register']} bird/clutter."]
    parts.append("Signals raised: " + ", ".join(f"{k} x{v}" for k, v in sc.items() if v) + "." if any(sc.values())
                 else "No SIG-* signals were raised.")
    if sm["min_tti_s"] is not None:
        parts.append(f"The shortest estimated Time-to-Impact to a danger zone was {sm['min_tti_s']:.1f} s.")
    if sm["evidence_snapshots"]:
        parts.append(f"{sm['evidence_snapshots']} evidence snapshot(s) were captured on CRITICAL signals.")
    if sm["tracks_avian_filtered"]:
        parts.append(f"{sm['tracks_avian_filtered']} avian contact(s) were identified by the verification stage and kept out of the alert queue.")
    if sm["tracks_uav"]:
        parts.append(f"Peak UAV risk reached {sm['peak_uav_risk_pct']:.0f}%; the highest posture recorded was "
                     f"DEFCON {sm['peak_defcon']} ({sm['peak_posture']}).")
        if sm["first_defcon1_t_s"] is not None:
            parts.append(f"CRITICAL posture was first declared at T+{sm['first_defcon1_t_s']:.1f} s.")
        parts.append(f"{sm['uav_zone_breaches']} UAV track(s) entered the protected zone.")
    else:
        parts.append("No hostile aerial contacts were confirmed.")
    return " ".join(parts)


def build_html_report(an: ThreatAnalytics, hashes: Optional[Dict[str, str]] = None,
                      register: Optional[List[dict]] = None, summary: Optional[dict] = None) -> str:
    reg = register if register is not None else build_track_register(an)
    sm = summary if summary is not None else build_summary(an, reg)
    tier, tcol = cfg.POSTURE_TIERS[sm["peak_defcon"]]
    e = html.escape
    synthetic = str(sm["source"]).startswith("SIM")
    marking = ("RESEARCH PROTOTYPE // UNCLASSIFIED // SIMULATED SCENARIO DATA - NOT OPERATIONAL INTELLIGENCE" if synthetic
               else "RESEARCH PROTOTYPE // UNCLASSIFIED // FOR ACADEMIC EVALUATION")

    kp = [("HOSTILE AIR TRACKS", sm["tracks_uav"]), ("SUSPICIOUS PERSONS", sm["tracks_suspicious_person"]),
          ("BIRDS FILTERED", sm["tracks_avian_filtered"]), ("PEAK HOSTILE RISK", f"{sm['peak_uav_risk_pct']:.0f}%"),
          ("CRITICAL EVENTS", sm["critical_events"]), ("EVIDENCE SNAPSHOTS", sm["evidence_snapshots"]),
          ("DURATION", f"{sm['session_duration_s']:.0f}s"), ("FRAMES", sm["frames_processed"])]
    kpi_html = "".join(f'<div class="k"><i>{e(str(a))}</i><b>{e(str(b))}</b></div>' for a, b in kp)

    reg_rows = "".join(
        f"<tr><td>T{t['track_id']:03d}</td><td>{e(t['class'].upper())}</td><td>{t['first_t_s']:.1f}s</td><td>{t['duration_s']:.1f}s</td>"
        f"<td>{t['max_speed_kmh']:.0f}</td><td>{t['mean_speed_kmh']:.0f}</td><td>{t['max_risk_pct']:.0f}%</td>"
        f"<td>{_pill(t['peak_level']) if t['peak_level'] != 'N/A' else '&mdash;'}</td><td>{t['min_dist_to_zone_px']:.0f}px</td>"
        f"<td>{'YES' if t['zone_breach'] else 'no'}</td></tr>"
        for t in sorted(reg, key=lambda t: (-(t['class'] in _UAV), -t["max_risk_pct"]))) or \
        '<tr><td colspan="10">No confirmed tracks.</td></tr>'

    posture_rows = "".join(
        f"<tr><td>T+{t:.1f}s</td><td>{f}</td><td>DEFCON {a}</td><td>DEFCON {b} &middot; {cfg.DEFCON_META[b][0]}</td></tr>"
        for (t, f, a, b) in an.defcon_timeline) or '<tr><td colspan="4">No posture changes.</td></tr>'

    events = an.log.all[:1500]
    ev_rows = "".join(
        f'<tr class="lv-{e_.level}"><td>{e(e_.iso[11:23] if e_.iso else e_.ts)}</td><td>{e_.level}</td><td>{e(e_.kind)}</td>'
        f'<td>{e("TRK-%03d" % e_.track_id) if e_.track_id is not None else "&mdash;"}</td><td>{e_.frame}</td><td>{e(e_.message)}</td></tr>'
        for e_ in events)
    more = f'<p class="sub">Showing first 1500 of {len(an.log.all)} events; the full log is in event_log.csv.</p>' if len(an.log.all) > 1500 else ""

    cfg_rows = [("Session ID", sm["session_id"]), ("Started", sm["session_started"]), ("Report generated", sm["generated_at"]),
                ("Video source", sm["source"]), ("Detector", sm["detector"]),
                ("Frame size", "%d x %d px" % tuple(sm["frame_size"])),
                ("Sensor modes used", ", ".join(sm["sensor_modes_used"]) or "--"),
                ("Weather stress applied", ", ".join(sm["weather_conditions_used"]) or "none"),
                ("Confidence threshold", f"{sm['confidence_threshold']:.2f}"),
                ("Protected-ring radius", f"{sm['protected_zone_radius_px']:.0f} px"),
                ("Danger zones used", ", ".join(sm["danger_zones_used"]) or "none")]
    cfg_html = "".join(f"<tr><th>{e(a)}</th><td>{e(str(b))}</td></tr>" for a, b in cfg_rows)

    sig_rows = "".join(
        f"<tr><td>{k}</td><td>{cfg.SIGNALS[k]['severity']}</td><td>{e(str(cfg.SIGNALS[k]['title']))}</td><td>{v}</td></tr>"
        for k, v in sm["signal_counts"].items())
    gallery = _snapshot_gallery(an)

    hash_html = ""
    if hashes:
        hash_html = ("<h2>Integrity</h2><p class='sub'>SHA-256 digests of the companion files in this package "
                     "(also listed in MANIFEST.sha256).</p><table>" +
                     "".join(f"<tr><th>{e(k)}</th><td class='hash'>{v}</td></tr>" for k, v in hashes.items()) + "</table>")
    trunc = ("<p class='lead' style='border-color:#FF2A6D'>Telemetry buffer limit reached: later observations were not recorded "
             "in tracking_telemetry.csv.</p>") if sm["telemetry_truncated"] else ""

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(sm['session_id'])} - Tactical Intelligence Briefing</title><style>{_REPORT_CSS}</style></head>
<body><button class="btn" onclick="window.print()">PRINT / SAVE PDF</button><div class="wrap">
<div class="mark">{marking}</div>
<h1>TACTICAL INTELLIGENCE BRIEFING</h1>
<div class="sub">{e(VERSION)} &nbsp;|&nbsp; {e(sm['session_id'])} &nbsp;|&nbsp; generated {e(sm['generated_at'])}</div>

<div class="posture" style="--c:{tcol}"><span>PEAK THREAT POSTURE</span><br><b>{tier}</b>
 <span>&nbsp;&nbsp;DEFCON {sm['peak_defcon']} &middot; {cfg.DEFCON_META[sm['peak_defcon']][0]}</span></div>
<div class="kpis">{kpi_html}</div>

<h2>1. Executive summary</h2><p class="lead">{e(_narrative(sm))}</p>{trunc}

<h2>2. Signal summary</h2>
<table><tr><th>SIGNAL</th><th>SEVERITY</th><th>MEANING</th><th>TIMES RAISED</th></tr>{sig_rows}</table>

<h2>3. Evidence snapshots</h2>{gallery}

<h2>4. Hostile aerial risk timeline</h2>{_svg_risk_chart(an, reg)}
<p class="sub">Dashed lines mark the MEDIUM / HIGH / CRITICAL thresholds; vertical rules mark DEFCON 1-2 declarations.</p>

<h2>5. Track map (image plane)</h2>{_svg_trajectories(an, reg)}

<h2>6. Track register</h2>
<table><tr><th>ID</th><th>CLASS</th><th>FIRST SEEN</th><th>DURATION</th><th>MAX km/h</th><th>MEAN km/h</th><th>MAX RISK</th><th>PEAK LEVEL</th><th>MIN RANGE</th><th>BREACH</th></tr>{reg_rows}</table>

<h2>7. Posture timeline</h2>
<table><tr><th>TIME</th><th>FRAME</th><th>FROM</th><th>TO</th></tr>{posture_rows}</table>

<h2>8. Event log</h2>
<table><tr><th>TIME</th><th>LEVEL</th><th>EVENT</th><th>TRACK</th><th>FRAME</th><th>MESSAGE</th></tr>{ev_rows}</table>{more}

<h2>9. Operating configuration</h2><table>{cfg_html}</table>

<h2>10. Method &amp; limitations</h2>
<ul class="lim">
<li><b>Detection &amp; tracking:</b> detector boxes feed a two-stage ByteTrack-style associator with a constant-velocity Kalman filter; class labels are confirmed by a kinematic / wing-beat verification stage.</li>
<li><b>Speed and range</b> are image-plane estimates converted with an uncalibrated scale of {cfg.PIXEL_SCALE_M} m/px. They indicate relative motion only and must be calibrated against camera optics and range before any operational use.</li>
<li><b>Affiliation (hostile / friendly / suspicious)</b> is not observable in pixels. Unless custom-trained weights supply these classes, GARUDA-EYE uses demo heuristics: aircraft faster than {cfg.JET_SPEED_FRAC_S:.0%} of the frame width per second are labelled HOSTILE_JET, persons inside an enabled danger zone are SUSPICIOUS_PERSON. These are not a substitute for IFF or operator confirmation.</li>
<li><b>Signals:</b> SIG-INTRUSION requires {cfg.INTRUSION_PERSISTENCE_S:.1f} s of continuous tracking. Time-to-Impact is a straight-line, constant-velocity estimate (distance to the zone boundary along the current heading divided by speed) and ignores manoeuvres.</li>
<li><b>Risk score</b> is a heuristic blend of class, proximity to the protected zone, closing velocity and speed. It has not been validated against ground-truth threat outcomes.</li>
<li><b>Thermal / night-vision</b> renderings are pseudo-sensor simulations of visible-light video, not radiometric data.</li>
{"<li><b>Scenario data are synthetic:</b> all contacts were generated by the built-in simulator.</li>" if synthetic else ""}
</ul>
{hash_html}
<div class="foot">{e(VERSION)} &middot; {e(cfg.CANDIDATE)} &middot; END OF BRIEFING</div>
</div></body></html>"""


# ==========================================================================
# Package
# ==========================================================================
def build_bundle(an: ThreatAnalytics) -> Tuple[bytes, str]:
    """Return (zip_bytes, suggested_filename) for the current analytics state."""
    reg = build_track_register(an)
    summary = build_summary(an, reg)
    files: Dict[str, bytes] = {
        "event_log.csv": an.log.to_csv().encode("utf-8"),
        "tracking_telemetry.csv": an.telemetry.to_csv().encode("utf-8"),
        "track_register.csv": _register_csv(reg).encode("utf-8"),
        "summary.json": json.dumps(summary, indent=2).encode("utf-8"),
    }
    for sn in an.snapshots.items:                       # evidence frames travel with the package
        try:
            with open(sn.path, "rb") as fh:
                files[f"snapshots/{sn.filename}"] = fh.read()
        except OSError:
            pass
    hashes = {name: _sha256(data) for name, data in files.items()}
    report = build_html_report(an, hashes, reg, summary).encode("utf-8")
    files = {"briefing.html": report, **files}
    manifest = "".join(f"{_sha256(data)}  {name}\n" for name, data in files.items()).encode("utf-8")
    sid = summary["session_id"]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(f"{sid}/{name}", data)
        z.writestr(f"{sid}/MANIFEST.sha256", manifest)
    return buf.getvalue(), f"GARUDA_Briefing_{sid}.zip"


def build_report_only(an: ThreatAnalytics) -> Tuple[bytes, str]:
    """Just the printable HTML report (no companion files)."""
    html_doc = build_html_report(an)
    return html_doc.encode("utf-8"), f"GARUDA_Briefing_{an.session.session_id}.html"
