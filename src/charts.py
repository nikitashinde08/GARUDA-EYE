"""Plotly (dark) charts: kinematics, trajectories, 2D polar tactical radar and evaluation charts."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import plotly.graph_objects as go

from config import settings as cfg

_FONT = dict(family="Share Tech Mono, monospace", color="#9fb3c8", size=11)


def _base(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=height, margin=dict(l=44, r=12, t=14, b=60),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(5,10,18,.55)", font=_FONT,
        legend=dict(orientation="h", y=-0.38, font=dict(size=10)), hovermode="closest",
        uirevision="keep",
    )
    fig.update_xaxes(gridcolor="rgba(0,229,255,.08)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(0,229,255,.08)", zeroline=False)
    return fig


def _empty(msg: str, height: int) -> go.Figure:
    fig = _base(go.Figure(), height)
    fig.add_annotation(text=msg, showarrow=False, font=dict(color="#6B7C93", size=13))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def speed_figure(telemetry, tracks, assessments, height: int = 260) -> go.Figure:
    """Kalman-estimated speed (km/h) vs sim time for the highest-risk UAV tracks."""
    uav = [t for t in tracks if t.tactical in (*cfg.HOSTILE_AIR, "unknown")]
    uav.sort(key=lambda t: -assessments[t.id].score)
    if not uav:
        return _empty("NO UAV KINEMATICS", height)
    fig = go.Figure()
    for t in uav[:5]:
        hist = list(telemetry.speed_hist.get(t.id, []))[-240:]
        if len(hist) < 2:
            continue
        col = cfg.LEVEL_COLORS[assessments[t.id].level]
        fig.add_trace(go.Scatter(x=[h[0] for h in hist], y=[h[1] for h in hist], mode="lines",
                                 name=f"T{t.id:03d}", line=dict(color=col, width=2, shape="spline", smoothing=0.6),
                                 hovertemplate=f"t=%{{x:.1f}}s<br>%{{y:.0f}} km/h<extra>T{t.id:03d}</extra>"))
    fig.update_xaxes(title_text="sim time (s)")
    fig.update_yaxes(title_text="km/h (est.)", rangemode="tozero")
    return _base(fig, height)


def trajectory_figure(tracks, assessments, zone, frame_size, height: int = 260, zones=()) -> go.Figure:
    """Top-down image-plane view: trails, Kalman forecasts and the protected zone."""
    W, H = frame_size
    fig = go.Figure()
    zx, zy, zr = zone
    fig.add_shape(type="circle", x0=zx - zr, y0=zy - zr, x1=zx + zr, y1=zy + zr,
                  line=dict(color="#FF2A6D", width=1, dash="dash"), fillcolor="rgba(255,42,109,.07)")
    for z in zones:
        px = z.px_polygon(W, H)
        xs_, ys_ = list(px[:, 0]) + [px[0, 0]], list(px[:, 1]) + [px[0, 1]]
        fig.add_trace(go.Scatter(x=xs_, y=ys_, mode="lines", fill="toself", fillcolor="rgba(255,176,32,.08)",
                                 line=dict(color=z.color, width=1, dash="dash"), name=z.name, showlegend=False,
                                 hoverinfo="name"))
    for t in tracks:
        a = assessments.get(t.id)
        if a is None or len(t.trail) < 2:
            continue
        uav = t.tactical in (*cfg.HOSTILE_AIR, "unknown")
        col = cfg.LEVEL_COLORS[a.level] if uav else cfg.CLASS_COLORS.get(t.tactical, "#8FA3BF")
        xs, ys = zip(*t.trail)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=col, width=2 if uav else 1),
                                 opacity=1 if uav else 0.45, name=f"T{t.id:03d} {t.tactical}", showlegend=uav))
        fig.add_trace(go.Scatter(x=[xs[-1]], y=[ys[-1]], mode="markers", showlegend=False,
                                 marker=dict(color=col, size=9 if uav else 5, symbol="diamond" if uav else "circle",
                                             line=dict(color="white", width=1 if uav else 0)),
                                 hovertemplate=f"T{t.id:03d} {t.tactical}<br>risk {a.score:.0f}%<br>{a.speed_kmh:.0f} km/h<extra></extra>"))
        if uav and t.speed_px > 12:
            p = t.predicted_path(cfg.TrackerConfig.predict_horizon_s, 1.0 / cfg.NOMINAL_FPS, 12)
            fig.add_trace(go.Scatter(x=[xs[-1]] + list(p[:, 0]), y=[ys[-1]] + list(p[:, 1]), mode="lines",
                                     line=dict(color="white", width=1, dash="dot"), showlegend=False, hoverinfo="skip"))
    fig.update_xaxes(range=[0, W], title_text="x (px)", constrain="domain")
    fig.update_yaxes(range=[H, 0], title_text="y (px)", scaleanchor="x", scaleratio=1, constrain="domain")
    return _base(fig, height)


# ==========================================================================
# 2D polar tactical radar
# ==========================================================================
RADAR_RINGS = ((0.0, 0.33, "DANGER ZONE", "rgba(255,42,109,.16)", "#FF2A6D"),
               (0.33, 0.66, "WARNING", "rgba(255,176,32,.09)", "#FFB020"),
               (0.66, 1.0, "SAFE", "rgba(0,255,163,.04)", "#00FFA3"))
_SYMBOL = {"HOSTILE": "diamond", "FRIENDLY": "circle", "SUSPECT": "triangle-up", "NEUTRAL": "x", "UNKNOWN": "square"}


def radar_figure(tracks, assessments, zone, frame_size, signals: Sequence = (), sweep_deg: float = 0.0,
                 height: int = 340) -> go.Figure:
    """Dark polar radar centred on the protected ring. Bearing 0 deg = image up (north), clockwise.

    Range = pixel distance to the protected-ring centre, normalised to the half-diagonal of the
    frame; concentric rings mark DANGER ZONE / WARNING / SAFE bands. Blips are colour-coded by
    tactical class, shaped by affiliation and ringed in red when a CRITICAL signal is active.
    """
    W, H = frame_size
    zx, zy, _ = zone
    rmax = math.hypot(W, H) / 2.0
    fig = go.Figure()
    th = list(range(0, 361, 5))
    for lo, hi, name, fill, line in reversed(RADAR_RINGS):
        fig.add_trace(go.Scatterpolar(r=[hi] * len(th), theta=th, mode="lines", line=dict(color=line, width=1, dash="dot"),
                                      fill="toself", fillcolor=fill, hoverinfo="skip", showlegend=False))
    for lo, hi, name, fill, line in RADAR_RINGS:                     # ring captions
        fig.add_trace(go.Scatterpolar(r=[(lo + hi) / 2], theta=[225], mode="text", text=[name], hoverinfo="skip",
                                      textfont=dict(color=line, size=9), showlegend=False))
    fig.add_trace(go.Scatterpolar(r=[0, 1.0], theta=[sweep_deg % 360] * 2, mode="lines",
                                  line=dict(color="rgba(0,229,255,.55)", width=2), hoverinfo="skip", showlegend=False))
    crit = {s.track_id for s in signals if getattr(s, "severity", "") == "CRITICAL"}
    groups: Dict[str, list] = {}
    for t in tracks:
        a = assessments.get(t.id)
        cx, cy = t.center
        dx, dy = cx - zx, zy - cy
        r = min(1.05, math.hypot(dx, dy) / rmax)
        brg = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
        meta = cfg.CLASS_META.get(t.tactical, cfg.CLASS_META["unknown"])
        groups.setdefault(t.tactical, []).append((r, brg, t, a, meta))
    for cls, items in groups.items():
        meta = items[0][4]
        fig.add_trace(go.Scatterpolar(
            r=[i[0] for i in items], theta=[i[1] for i in items], mode="markers+text",
            text=[f"T{i[2].id:03d}" for i in items], textposition="top center", textfont=dict(size=9, color=meta["color"]),
            marker=dict(color=meta["color"], size=[12 if i[2].id in crit else 9 for i in items],
                        symbol=_SYMBOL.get(meta["affil"], "circle"), line=dict(color="white", width=1)),
            name=meta["label"], hovertemplate="%{text}<br>" + meta["label"] + "<br>brg %{theta:.0f}&deg;<br>range %{r:.2f}<extra></extra>"))
        hot = [i for i in items if i[2].id in crit]
        if hot:
            fig.add_trace(go.Scatterpolar(r=[i[0] for i in hot], theta=[i[1] for i in hot], mode="markers", showlegend=False,
                                          hoverinfo="skip", marker=dict(size=22, color="rgba(0,0,0,0)", line=dict(color="#FF2A6D", width=2))))
    ticks = [hi for _, hi, *_ in RADAR_RINGS]
    labels = [f"{hi * rmax * cfg.PIXEL_SCALE_M:.0f} m" for hi in ticks]
    fig.update_layout(
        template="plotly_dark", height=height, margin=dict(l=30, r=30, t=18, b=34), paper_bgcolor="rgba(0,0,0,0)",
        font=_FONT, showlegend=True, legend=dict(orientation="h", y=-0.08, font=dict(size=9)), uirevision="radar",
        polar=dict(bgcolor="rgba(5,10,18,.75)", sector=[0, 360],
                   radialaxis=dict(range=[0, 1.05], tickvals=ticks, ticktext=labels, gridcolor="rgba(0,229,255,.18)",
                                   linecolor="rgba(0,229,255,.3)", tickfont=dict(size=8), angle=90),
                   angularaxis=dict(direction="clockwise", rotation=90, tickmode="array", tickvals=[0, 90, 180, 270],
                                    ticktext=["N", "E", "S", "W"], gridcolor="rgba(0,229,255,.14)")))
    return fig


# ==========================================================================
# Evaluation charts (Model Analytics & Evaluation tab)
# ==========================================================================
def pr_figure(per_class: Dict[str, Dict[str, float]], height: int = 320) -> go.Figure:
    """Grouped bars: precision / recall / F1 per tactical class."""
    if not per_class:
        return _empty("RUN THE BENCHMARK TO POPULATE", height)
    names = list(per_class)
    fig = go.Figure()
    for key, col in (("precision", "#00E5FF"), ("recall", "#00FFA3"), ("f1", "#FFB020")):
        fig.add_trace(go.Bar(x=[cfg.short_label(n) if n in cfg.CLASS_META else n for n in names],
                             y=[per_class[n].get(key, 0.0) for n in names], name=key.upper(), marker_color=col,
                             hovertemplate="%{x}<br>" + key + " %{y:.3f}<extra></extra>"))
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 1.05], title_text="score")
    return _base(fig, height)


def confusion_figure(matrix, labels: Sequence[str], height: int = 380, title: str = "") -> go.Figure:
    """Row-normalised confusion matrix heatmap with raw counts annotated (rows = truth, cols = predicted)."""
    import numpy as np
    m = np.array(matrix, dtype=float)
    if m.size == 0 or m.sum() == 0:
        return _empty("RUN THE BENCHMARK TO POPULATE", height)
    norm = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
    short = [cfg.short_label(l) if l in cfg.CLASS_META else l for l in labels]
    text = [[f"{int(m[i, j])}" if m[i, j] else "" for j in range(m.shape[1])] for i in range(m.shape[0])]
    fig = go.Figure(go.Heatmap(z=norm, x=short, y=short, text=text, texttemplate="%{text}", zmin=0, zmax=1,
                               colorscale=[[0, "#07111c"], [0.5, "#0a5a73"], [1, "#00E5FF"]],
                               hovertemplate="truth %{y}<br>pred %{x}<br>%{z:.2f}<extra></extra>",
                               colorbar=dict(title="row %", thickness=10)))
    fig.update_xaxes(title_text="predicted", side="bottom")
    fig.update_yaxes(title_text="ground truth", autorange="reversed")
    if title:
        fig.update_layout(title=dict(text=title, font=dict(size=12)))
    return _base(fig, height)


def fps_figure(rows: List[Dict[str, float]], height: int = 320) -> go.Figure:
    """FPS (bars) and detector latency (line) per environmental / sensor condition."""
    if not rows:
        return _empty("RUN THE BENCHMARK TO POPULATE", height)
    from plotly.subplots import make_subplots
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    x = [r["condition"] for r in rows]
    fig.add_trace(go.Bar(x=x, y=[r["fps"] for r in rows], name="FPS", marker_color="#00E5FF",
                         hovertemplate="%{x}<br>%{y:.1f} FPS<extra></extra>"), secondary_y=False)
    fig.add_trace(go.Scatter(x=x, y=[r["latency_ms"] for r in rows], name="inference ms", mode="lines+markers",
                             line=dict(color="#FFB020", width=2)), secondary_y=True)
    fig.add_trace(go.Scatter(x=x, y=[r["recall"] * 100 for r in rows], name="recall %", mode="lines+markers",
                             line=dict(color="#00FFA3", width=2, dash="dot")), secondary_y=True)
    fig.update_yaxes(title_text="FPS", secondary_y=False, rangemode="tozero")
    fig.update_yaxes(title_text="ms  /  recall %", secondary_y=True, rangemode="tozero", showgrid=False)
    return _base(fig, height)


def perf_figure(perf, height: int = 230) -> go.Figure:
    """Live pipeline FPS (left axis) and detector inference latency in ms (right axis)."""
    if len(perf) < 2:
        return _empty("COLLECTING PERFORMANCE SAMPLES", height)
    from plotly.subplots import make_subplots
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    x = [p[0] for p in perf]
    fig.add_trace(go.Scatter(x=x, y=[p[1] for p in perf], name="FPS", line=dict(color="#00E5FF", width=2)), secondary_y=False)
    fig.add_trace(go.Scatter(x=x, y=[p[2] for p in perf], name="inference ms", line=dict(color="#FFB020", width=2)), secondary_y=True)
    fig.update_xaxes(title_text="frame")
    fig.update_yaxes(title_text="FPS", secondary_y=False, rangemode="tozero")
    fig.update_yaxes(title_text="ms", secondary_y=True, rangemode="tozero", showgrid=False)
    return _base(fig, height)
