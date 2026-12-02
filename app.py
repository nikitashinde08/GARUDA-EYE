"""
GARUDA-EYE :: Multi-Threat Aerial & Perimeter Surveillance Station  (Streamlit entry point)
===========================================================================================
Run with:   streamlit run app.py

Tab 1  "GARUDA-EYE Tactical Station"
    DEFCON posture banner + status strip + KPI HUD, live video scope (simulator / live drone feed /
    live phone camera / webcam / file), danger-zone overlays, SIG-* signal panel, polar radar,
    tracking matrix, Plotly kinematics / performance charts, event stream, briefing export.
Tab 2  "Model Analytics & Evaluation"
    Precision / recall, multi-class + Drone-vs-Bird confusion matrices, FPS / latency comparison
    across clear / fog / night-vision / thermal conditions (real measurements, see src/evaluation.py).
"""
from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
import streamlit.components.v1 as components

from config import settings as cfg
from src import charts, evaluation
from src.audio import alert_html, alert_seconds
from src.briefing import build_bundle, build_report_only
from src.detector import SimulatedDetector, find_exported
from src.pipeline import CounterUASPipeline, FrameResult, RuntimeParams
from src.ui_styles import (CSS, critical_style, defcon_banner_html, header_html, kpi_html, link_panel_html,
                           log_html, panel_title, signal_panel_html, status_strip_html, tracking_table_html)
from src.video_sources import CvVideoSource, SyntheticSkySource, ThreadedStreamSource

st.set_page_config(page_title="GARUDA-EYE | Multi-Threat Surveillance Station", page_icon="🦅",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Version-tolerant helpers
# --------------------------------------------------------------------------
def show_frame(ph, frame_bgr) -> None:
    try:
        ph.image(frame_bgr, channels="BGR", output_format="JPEG", width="stretch")
    except Exception:  # noqa: BLE001
        ph.image(frame_bgr, channels="BGR", output_format="JPEG", use_container_width=True)


def embed_html(markup: str, height: int) -> None:
    markup = markup.strip()
    if hasattr(st, "iframe"):
        st.iframe(markup, height=height)
    else:  # pragma: no cover
        components.html(markup, height=height)


_plot_counter = [0]


def show_plot(ph, fig) -> None:
    """Render a Plotly figure. A unique key per call avoids StreamlitDuplicateElementId when two
    figures (or two consecutive live updates) happen to be identical, e.g. empty placeholders."""
    _plot_counter[0] += 1
    key = f"plot_{_plot_counter[0]}"
    try:
        ph.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=key)
    except TypeError:  # older Streamlit: no `width` / `key` combination
        ph.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False}, key=key)


# --------------------------------------------------------------------------
# Factories
# --------------------------------------------------------------------------
def build_source(mode: str, a: dict):
    """Returns (source, error). Live sources never block: they connect in a background thread."""
    try:
        if mode.startswith("Synthetic"):
            return SyntheticSkySource(scenario=a["scenario"]), None
        if mode.startswith("LIVE DRONE"):
            if not a["url"].strip():
                return None, "Enter the drone stream URL."
            return ThreadedStreamSource(a["url"].strip(), "DRONE", a["max_w"], fps_limit=a["fps_cap"]), None
        if mode.startswith("LIVE PHONE"):
            if a["cam_kind"].startswith("USB"):
                return ThreadedStreamSource(int(a["cam_index"]), "PHONE-USB", a["max_w"], fps_limit=a["fps_cap"]), None
            if not a["url"].strip():
                return None, "Enter the phone camera URL (e.g. http://192.168.1.50:8080/video)."
            return ThreadedStreamSource(a["url"].strip(), "PHONE", a["max_w"], fps_limit=a["fps_cap"]), None
        if mode.startswith("Webcam"):
            return ThreadedStreamSource(int(a["cam_index"]), "WEBCAM", a["max_w"], fps_limit=a["fps_cap"]), None
        if mode.startswith("Upload"):
            if a["upload"] is None:
                return None, "Upload a video file in the sidebar."
            dest = cfg.UPLOAD_DIR / a["upload"].name
            dest.write_bytes(a["upload"].getbuffer())
            return CvVideoSource(str(dest)), None
        return CvVideoSource(a["path"]), None
    except Exception as exc:  # noqa: BLE001
        return None, f"Source error: {exc}"


def resolve_weights(weights: str, runtime: str, backend_key: str):
    """Pick the file for the chosen runtime. Returns (path_or_None, error)."""
    default = {"yolov8": "yolov8s.pt", "rtdetr": "rtdetr-l.pt"}[backend_key]
    base = Path(weights.strip() or default)
    if runtime.startswith("PyTorch"):
        return (weights.strip() or None), None
    if base.suffix.lower() == ".onnx" or base.is_dir():
        return str(base), None
    for cand in (base, cfg.WEIGHTS_DIR / base.name):
        found = find_exported(str(cand))
        key = "onnx" if runtime.startswith("ONNX") else "openvino"
        if key in found:
            return found[key], None
    return None, (f"No exported {runtime} model next to {base.name}. Use 'EXPORT MODEL' in the sidebar or "
                  f"`python scripts/export_model.py --weights {base} --format {'onnx' if runtime.startswith('ONNX') else 'openvino'}`.")


def build_detector(backend: str, weights: str, imgsz: int, sahi: bool, tile: int, overlap: float, runtime: str):
    if backend.startswith("Simulated"):
        return SimulatedDetector(), None
    try:
        from src.detector import UltralyticsDetector
        key = "rtdetr" if backend.startswith("RT-DETR") else "yolov8"
        w, err = resolve_weights(weights, runtime, key)
        if err:
            return SimulatedDetector(), err + " Using SIM-ORACLE meanwhile."
        return UltralyticsDetector(key, w, imgsz, sahi, tile, overlap), None
    except Exception as exc:  # noqa: BLE001
        return SimulatedDetector(), f"Detector load failed ({exc}); fell back to SIM-ORACLE."


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
ss = st.session_state
ss.setdefault("pipe", None)
ss.setdefault("src_sig", None)
ss.setdefault("det_sig", None)
ss.setdefault("alert_n", 0)
ss.setdefault("perf", [])
ss.setdefault("bench", evaluation.load_results())
ss.setdefault("custom_zone", None)

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f'<div class="brand" style="font-family:Orbitron;font-weight:900;letter-spacing:.2em;'
                f'color:#00E5FF;font-size:1.15rem">{cfg.APP_TITLE}</div>', unsafe_allow_html=True)

    st.markdown("### DATA SOURCE")
    src_mode = st.selectbox("Input feed", ["Synthetic Sky Simulator", "LIVE DRONE FEED (RTSP / HTTP / UDP)",
                                           "LIVE PHONE CAMERA (Wi-Fi / USB)", "Webcam (laptop)",
                                           "Upload video file", "Local video path"])
    sa = dict(scenario=cfg.SIM_SCENARIOS[0], url="", cam_kind="Wi-Fi URL", cam_index=0, max_w=1280, fps_cap=0,
              upload=None, path="")
    if src_mode.startswith("Synthetic"):
        sa["scenario"] = st.selectbox("Scenario", cfg.SIM_SCENARIOS,
                                      help="Each SIG-* scenario scripts the matching event so you can test signals one by one.")
    elif src_mode.startswith("LIVE DRONE"):
        preset = st.selectbox("Drone link preset", list(cfg.LIVE_PRESETS_DRONE))
        sa["url"] = st.text_input("Drone stream URL", value=cfg.LIVE_PRESETS_DRONE[preset],
                                  key=f"drone_url_{preset}", help="rtsp://, http:// (MJPEG), udp://, rtmp://")
    elif src_mode.startswith("LIVE PHONE"):
        sa["cam_kind"] = st.radio("Connection", ["Wi-Fi URL", "USB / webcam index"], horizontal=True)
        if sa["cam_kind"].startswith("Wi-Fi"):
            preset = st.selectbox("Phone app preset", list(cfg.LIVE_PRESETS_PHONE))
            sa["url"] = st.text_input("Phone camera URL", value=cfg.LIVE_PRESETS_PHONE[preset],
                                      key=f"phone_url_{preset}", help="Replace 192.168.1.50 with the IP shown in the phone app.")
        else:
            sa["cam_index"] = st.number_input("Camera index", 0, 9, 0)
    elif src_mode.startswith("Webcam"):
        sa["cam_index"] = st.number_input("Camera index", 0, 9, 0)
    elif src_mode.startswith("Upload"):
        sa["upload"] = st.file_uploader("Video (mp4/avi/mov)", type=["mp4", "avi", "mov", "mkv"])
    else:
        sa["path"] = st.text_input("Path", value=str(cfg.DATA_DIR / "anti_uav_clip.mp4"))
    is_live_mode = src_mode.startswith(("LIVE", "Webcam"))
    if is_live_mode:
        sa["max_w"] = st.select_slider("Max stream width (px)", options=[640, 960, 1280, 1920], value=960,
                                       help="Frames wider than this are downscaled: lower = faster on a laptop.")
        sa["fps_cap"] = st.slider("Live frame-rate cap (FPS, 0 = unlimited)", 0, 30, 15)

    st.markdown("### DETECTION CORE")
    backend = st.selectbox("Detector", ["Simulated oracle (demo)", "YOLOv8 (Ultralytics)", "RT-DETR (Ultralytics)"],
                           help="Simulated oracle only works on the synthetic feed. Stock COCO weights use the fallback "
                                "mapping (bird, airplane, person, kite~UAV); custom weights with tactical class names are used directly.")
    real_det = not backend.startswith("Simulated")
    weights = st.text_input("Weights (blank = default)", value="", help="e.g. weights/best.pt trained on Anti-UAV / Drone-vs-Bird") if real_det else ""
    runtime = st.radio("Inference runtime", ["PyTorch (.pt)", "ONNX (.onnx)", "OpenVINO"], horizontal=False) if real_det else "PyTorch (.pt)"
    imgsz = st.select_slider("Inference size", options=[640, 800, 960, 1280], value=960)
    sahi = st.toggle("SAHI sliced inference", value=False, help="Tiles the frame so 5-20 px drones keep native resolution.")
    tile = st.select_slider("Slice size", options=[320, 480, 640, 800], value=640, disabled=not sahi)
    overlap = st.slider("Slice overlap", 0.10, 0.50, 0.25, 0.05, disabled=not sahi)
    if real_det:
        with st.expander("Export for faster CPU inference"):
            fmt = st.selectbox("Format", ["onnx", "openvino"])
            if st.button("EXPORT MODEL"):
                try:
                    from src.detector import export_model
                    with st.spinner("Exporting..."):
                        out = export_model(weights.strip() or ("yolov8s.pt" if backend.startswith("YOLO") else "rtdetr-l.pt"),
                                           fmt, imgsz)
                    st.success(f"Exported: {out}")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Export failed: {exc}")

    st.markdown("### DANGER ZONES")
    zone_choices = {z.zone_id: z.name for z in cfg.PRESET_ZONES.values()}
    sel_ids = st.multiselect("Active zones", list(zone_choices), default=list(cfg.DEFAULT_ACTIVE_ZONES),
                             format_func=lambda i: zone_choices[i], help="Toggle any preset restricted area on or off.")
    show_dz = st.checkbox("Draw zones on video", True)
    with st.expander("Custom zone"):
        use_custom = st.checkbox("Enable custom zone", False)
        cz_name = st.text_input("Name", "CUSTOM SECTOR")
        cz_kind = st.selectbox("Type", cfg.ZONE_KINDS, index=4,
                               help="FOREST zones raise SIG-INTRUSION for persons; other types also raise SIG-DANGER-ZONE.")
        cz_mode = st.radio("Define by", ["Box", "Polygon points"], horizontal=True)
        if cz_mode == "Box":
            bx0, bx1 = st.slider("X range", 0.0, 1.0, (0.55, 0.80), 0.01)
            by0, by1 = st.slider("Y range", 0.0, 1.0, (0.20, 0.45), 0.01)
            cz_poly = cfg.box_polygon(bx0, by0, bx1, by1)
        else:
            txt = st.text_area("Vertices x,y; x,y; ... (0..1)", "0.55,0.2; 0.8,0.25; 0.7,0.5")
            cz_poly, perr = cfg.parse_polygon_text(txt)
            if perr:
                st.warning(perr)

    st.markdown("### SIGNAL RULES")
    persistence = st.slider("Intrusion persistence (s)", 3.0, 10.0, cfg.INTRUSION_PERSISTENCE_S, 0.5,
                            help="A suspicious person must be tracked continuously in a zone this long before SIG-INTRUSION fires (minimum 3.0 s).")
    ac_policy = st.selectbox("Aircraft affiliation (demo IFF)", cfg.IFF_AIRCRAFT_POLICIES,
                             help="Stock detectors cannot tell friend from foe. AUTO: speed above "
                                  f"{cfg.JET_SPEED_FRAC_S:.0%} of frame width / s => HOSTILE_JET, else FRIENDLY_AIRCRAFT.")
    pr_policy = st.selectbox("Person affiliation", cfg.PERSON_POLICIES,
                             help="AUTO: person inside an active zone => SUSPICIOUS_PERSON, outside => FRIENDLY_SOLDIER.")
    fr_alert = st.toggle("Friendlies trigger zone alerts", value=False)
    margin = st.slider("Zone approach margin (% of frame)", 2, 15, int(cfg.ZONE_APPROACH_MARGIN_FRAC * 100)) / 100
    tti_h = st.slider("TTI horizon (s)", 2.0, 15.0, cfg.ZONE_TTI_HORIZON_S, 0.5)
    snap_on = st.toggle("Evidence snapshots on CRITICAL", value=True)

    st.markdown("### PROTECTED RING & OVERLAYS")
    zone_frac = st.slider("Ring radius (% of frame)", 6, 30, 14) / 100
    show_trails = st.checkbox("Trajectory trails", True)
    show_pred = st.checkbox("Kalman forecast / TTI markers", True)
    show_zone = st.checkbox("Protected ring", True)

    st.markdown("### AUDIO")
    audio_armed = st.toggle("Signal tones armed", value=True)
    tone = st.selectbox("Test tone", [k for k in ("intrusion", "uav", "airstrike", "zone", "safe")],
                        format_func=lambda k: {"intrusion": "SIG-INTRUSION", "uav": "SIG-UAV", "airstrike": "SIG-AIR-STRIKE",
                                               "zone": "SIG-DANGER-ZONE", "safe": "SIG-SAFE (soft)"}[k])
    test_tone = st.button("TEST TONE")

# --------------------------------------------------------------------------
# (Re)build source / detector when their signature changes
# --------------------------------------------------------------------------
src_sig = (src_mode, sa["scenario"], sa["url"], sa["cam_kind"], sa["cam_index"], sa["max_w"],
           getattr(sa["upload"], "name", None), getattr(sa["upload"], "size", None), sa["path"])
det_sig = (backend, weights, imgsz, sahi, tile, overlap, runtime)

if ss.pipe is None or ss.src_sig != src_sig:
    source, err = build_source(src_mode, sa)
    if err:
        st.sidebar.warning(err)
        source = SyntheticSkySource(scenario=sa["scenario"])
    if ss.pipe is None:
        det, derr = build_detector(backend, weights, imgsz, sahi, tile, overlap, runtime)
        ss.pipe = CounterUASPipeline(source, det)
        ss.det_sig = det_sig
        if derr:
            st.sidebar.warning(derr)
    else:
        ss.pipe.set_source(source)
    ss.src_sig = src_sig
    ss.perf = []

if ss.det_sig != det_sig:
    with st.spinner("Loading detection core..."):
        det, derr = build_detector(backend, weights, imgsz, sahi, tile, overlap, runtime)
    ss.pipe.set_detector(det)
    ss.det_sig = det_sig
    if derr:
        st.sidebar.warning(derr)

pipe: CounterUASPipeline = ss.pipe
if hasattr(pipe.source, "set_fps_limit"):
    pipe.source.set_fps_limit(sa["fps_cap"])
if isinstance(pipe.detector, SimulatedDetector) and not pipe.source.is_synthetic:
    st.sidebar.error("SIM-ORACLE needs the synthetic feed. Pick YOLOv8 / RT-DETR for real or live video.")

# active zones ---------------------------------------------------------------
active_zones = [cfg.PRESET_ZONES[i] for i in sel_ids]
if use_custom and cz_poly:
    active_zones.append(cfg.DangerZone("CUSTOM_1", cz_name.strip().upper() or "CUSTOM SECTOR", cz_kind, cz_poly,
                                       person_breach=(cz_kind != "FOREST")))

# --------------------------------------------------------------------------
# Header + placeholders
# --------------------------------------------------------------------------
st.markdown(header_html(), unsafe_allow_html=True)
banner_ph = st.empty()
status_ph = st.empty()
kpi_ph = st.empty()
crit_style_ph = st.empty()
audio_ph = st.empty()

tab_c2, tab_eval = st.tabs(["GARUDA-EYE Tactical Station", "Model Analytics & Evaluation"])

# ==========================================================================
# TAB 1 :: tactical station
# ==========================================================================
with tab_c2:
    left, right = st.columns([1.55, 1.0], gap="medium")
    with left:
        with st.container(key="glass_left"):
            scope_title_ph = st.empty()
            link_ph = st.empty()
            with st.container(key="scope_video"):
                video_ph = st.empty()

            c1, c2, c3 = st.columns([1.1, 1, 1.4])
            with c1:
                live = st.toggle("ENGAGE LIVE FEED", key="live")
                if st.button("RESET TRACKS"):
                    pipe.reset()
                    ss.alert_n = 0
                    ss.perf = []
            with c2:
                if is_live_mode:
                    st.caption("Frame rate is set by the live-feed cap in the sidebar.")
                    target_fps = 30
                else:
                    target_fps = st.slider("Playback FPS", 5, 30, 20)
            with c3:
                conf = st.slider("Confidence threshold", 0.10, 0.95, 0.50, 0.05,
                                 help="ByteTrack high-confidence threshold. Lower-confidence boxes still rescue existing tracks.")

            st.markdown(panel_title("Sensor Mode", "EO // pseudo-thermal // night vision"), unsafe_allow_html=True)
            sensor = st.radio("Sensor", cfg.SENSOR_MODES, horizontal=True, label_visibility="collapsed",
                              format_func=lambda m: {"EO VISIBLE": "EO", "THERMAL WHITE-HOT": "WHITE-HOT",
                                                     "THERMAL IRONBOW": "IRONBOW", "THERMAL RAINBOW": "RAINBOW",
                                                     "NIGHT VISION": "NIGHT-VIS"}[m])
            scope_title_ph.markdown(panel_title("Tactical Visualizer", f"{sensor} // {src_mode.split(' (')[0].upper()}"),
                                    unsafe_allow_html=True)

            st.markdown(panel_title("Synthetic Weather Stress Test", "adverse-condition robustness"), unsafe_allow_html=True)
            w1, w2, w3, w4 = st.columns(4)
            fog_on, haze_on = w1.toggle("FOG"), w2.toggle("HAZE")
            blur_on, low_on = w3.toggle("DEFOCUS"), w4.toggle("LOW-LUX")
            wx_int = st.slider("Weather intensity", 0.1, 1.0, 0.6, 0.05)

            rad_col, hint_col = st.columns([1.35, 1.0])
            with rad_col:
                st.markdown(panel_title("Polar Tactical Radar", "bearing / range from protected ring"), unsafe_allow_html=True)
                radar_ph = st.empty()
            with hint_col:
                st.markdown(panel_title("Legend"), unsafe_allow_html=True)
                st.markdown(
                    "<div style=\"font-family:'Share Tech Mono',ui-monospace,monospace;font-size:.78rem;line-height:1.85\">"
                    "<span style='color:#FF6B35'>&#9670;</span> HOSTILE UAV<br><span style='color:#FF2A6D'>&#9670;</span> HOSTILE JET<br>"
                    "<span style='color:#FFB020'>&#9650;</span> SUSPICIOUS PERSON<br><span style='color:#00FFA3'>&#9679;</span> FRIENDLY SOLDIER<br>"
                    "<span style='color:#00E5FF'>&#9679;</span> FRIENDLY AIRCRAFT<br><span style='color:#7FA08F'>&#10005;</span> BIRD / CLUTTER<br>"
                    "<span style='color:#fff'>&#9633;&#9633;&#9633;</span> Kalman ghost to T+1.6 s<br>"
                    "<span style='color:#FFB020'>&#9670;</span> zone entry point + TTI<br>"
                    "<span style='color:#FF2A6D'>&#9632;</span> shaded area = danger zone</div>", unsafe_allow_html=True)

    with right:
        with st.container(key="glass_sig"):
            st.markdown(panel_title("Active Signals", "SIG-SAFE / INTRUSION / UAV / AIR-STRIKE / DANGER-ZONE"), unsafe_allow_html=True)
            sig_ph = st.empty()
        with st.container(key="glass_table"):
            st.markdown(panel_title("Active Tracking Matrix", "risk-ranked"), unsafe_allow_html=True)
            table_ph = st.empty()
        with st.container(key="glass_charts"):
            st.markdown(panel_title("Kinematics, Trajectory & Performance", "plotly // dark"), unsafe_allow_html=True)
            tab_speed, tab_traj, tab_perf = st.tabs(["SPEED PROFILE", "TRAJECTORY MAP", "FPS / LATENCY"])
            with tab_speed:
                speed_ph = st.empty()
            with tab_traj:
                traj_ph = st.empty()
            with tab_perf:
                perf_ph = st.empty()
        with st.container(key="glass_log"):
            st.markdown(panel_title("Threat Event Stream", "auto-scroll"), unsafe_allow_html=True)
            log_ph = st.empty()
        with st.container(key="glass_export"):
            st.markdown(panel_title("Intelligence Export", "audit-ready + evidence snapshots"), unsafe_allow_html=True)
            st.download_button("EXPORT TACTICAL INTELLIGENCE BRIEFING", data=lambda: build_bundle(pipe.analytics)[0],
                               file_name=f"GARUDA_Briefing_{pipe.analytics.session.session_id}.zip",
                               mime="application/zip", on_click="ignore", key="dl_brief",
                               help="ZIP: briefing.html (with embedded evidence snapshots), snapshots/, CSV logs, summary.json, MANIFEST.sha256")
            st.download_button("Report only (printable HTML)", data=lambda: build_report_only(pipe.analytics)[0],
                               file_name=f"GARUDA_Briefing_{pipe.analytics.session.session_id}.html",
                               mime="text/html", on_click="ignore", key="dl_html")
            st.caption(f"Snapshots are saved to {cfg.SNAPSHOT_DIR.relative_to(cfg.ROOT_DIR)}/ on every CRITICAL signal.")

# --------------------------------------------------------------------------
# Runtime parameters
# --------------------------------------------------------------------------
params = RuntimeParams(
    conf=conf, fog=wx_int if fog_on else 0.0, haze=wx_int if haze_on else 0.0,
    blur=wx_int if blur_on else 0.0, lowlight=wx_int if low_on else 0.0, sensor=sensor,
    show_trails=show_trails, show_pred=show_pred, show_zone=show_zone, zone_radius_frac=zone_frac,
    zones=tuple(active_zones), show_danger_zones=show_dz, aircraft_policy=ac_policy, person_policy=pr_policy,
    friendly_zone_alerts=fr_alert, persistence_s=persistence, margin_frac=margin, tti_horizon_s=tti_h, snapshots=snap_on,
)

if test_tone:
    ss.alert_n += 1
    with audio_ph:
        embed_html(alert_html(tone, ss.alert_n), height=1)


# ==========================================================================
# Rendering
# ==========================================================================
class Renderer:
    """Throttled updates: cheap widgets every frame, heavy ones less often."""

    CHART_PERIOD_S = 1.2

    def __init__(self):
        self.last_events = -1
        self.last_chart = 0.0

    def render(self, res: FrameResult, live_flag: bool, force: bool = False) -> None:
        n = res.frame_idx
        crit = res.stats.defcon == 1
        show_frame(video_ph, res.frame_bgr)
        info = pipe.source.link_info()
        if pipe.source.is_live:
            link_ph.markdown(link_panel_html(info, pipe.source.name), unsafe_allow_html=True)
        link_chip = (f'<span class="chip">LINK <b>{info["state"]} {info["fps"]:.0f}fps</b></span>' if pipe.source.is_live else "")
        banner_ph.markdown(defcon_banner_html(res.stats, len(res.tracks)), unsafe_allow_html=True)
        status_ph.markdown(status_strip_html(live_flag, pipe.source.name, pipe.detector.name, res.fps, res.latency_ms, n,
                                             datetime.now().strftime("%H:%M:%S"), crit, link_chip), unsafe_allow_html=True)
        kpi_ph.markdown(kpi_html(res.stats, crit), unsafe_allow_html=True)
        crit_style_ph.markdown(critical_style(crit), unsafe_allow_html=True)
        sig_ph.markdown(signal_panel_html(res.stats), unsafe_allow_html=True)
        if force or n % 2 == 0:
            table_ph.markdown(tracking_table_html(res.tracks, res.assessments, signals=res.stats.signals), unsafe_allow_html=True)
        if force or len(pipe.analytics.log) != self.last_events:
            log_ph.markdown(log_html(pipe.analytics.log.display), unsafe_allow_html=True)
            self.last_events = len(pipe.analytics.log)
        if n % 3 == 0 and not res.no_signal:
            ss.perf.append((n, round(res.fps, 1), round(res.latency_ms, 1)))
            ss.perf = ss.perf[-240:]
        now = time.time()
        if force or now - self.last_chart >= self.CHART_PERIOD_S:
            self.last_chart = now
            show_plot(speed_ph, charts.speed_figure(pipe.analytics.telemetry, res.tracks, res.assessments))
            show_plot(traj_ph, charts.trajectory_figure(res.tracks, res.assessments, res.zone, res.size, zones=params.zones))
            show_plot(perf_ph, charts.perf_figure(ss.perf))
            show_plot(radar_ph, charts.radar_figure(res.tracks, res.assessments, res.zone, res.size, res.stats.signals,
                                                    sweep_deg=(n * 6) % 360))


renderer = Renderer()
ALERT_PRIORITY = {"SIG-INTRUSION": 2, "SIG-UAV": 2, "SIG-AIR-STRIKE": 3, "SIG-DANGER-ZONE": 3}
_sound_state = {"until": 0.0, "last": {}}


def maybe_play(res: FrameResult) -> None:
    """Play the tone of the most severe NEW signal (SIG-SAFE is silent). Per-tone cooldown avoids chatter."""
    if not audio_armed:
        return
    cands = [s for s in res.stats.new_signals if cfg.SIGNALS[s.sig]["sound"]]
    if not cands:
        return
    best = max(cands, key=lambda s: (s.rank, ALERT_PRIORITY.get(s.sig, 0)))
    kind = str(cfg.SIGNALS[best.sig]["sound"])
    now = time.time()
    if now - _sound_state["last"].get(kind, 0.0) < 6.0:
        return
    if now < _sound_state["until"] and best.rank < 3:
        return
    _sound_state["last"][kind] = now
    _sound_state["until"] = now + alert_seconds(kind)
    ss.alert_n += 1
    with audio_ph:
        embed_html(alert_html(kind, ss.alert_n), height=1)


# Always paint something first
if pipe.last_result is None:
    primed = pipe.step(params)
    if primed is not None:
        renderer.render(primed, False, force=True)
else:
    renderer.render(pipe.last_result, bool(live), force=True)


# ==========================================================================
# TAB 2 :: Model Analytics & Evaluation  (rendered BEFORE the live loop)
# ==========================================================================
with tab_eval:
    st.markdown(panel_title("Model Analytics & Evaluation", "precision / recall / confusion / robustness"), unsafe_allow_html=True)
    st.info("Benchmark = the full GARUDA-EYE pipeline run headlessly over an identical scripted synthetic scene with exact ground truth, "
            "once per condition (clear, fog, night-vision, thermal). With SIM-ORACLE the numbers characterise tracker + affiliation rules + "
            "degradation model, not a trained network; with YOLOv8 / RT-DETR selected they show that model on synthetic frames. "
            "For real accuracy figures, evaluate on a labelled dataset and save the results to data/benchmarks/results.json.")
    b1, b2, b3 = st.columns([1, 1, 2])
    n_frames = b1.select_slider("Frames / condition", [90, 150, 240, 360], value=150)
    run_bench = b2.button("RUN BENCHMARK", help="Runs 4 conditions; takes ~10-60 s on SIM-ORACLE, longer with a neural detector.")
    if ss.bench and b3.button("Save as data/benchmarks/results.json"):
        evaluation.save_results(ss.bench)
        b3.success("Saved.")
    if run_bench:
        bar = st.progress(0.0, text="Benchmarking...")
        live_det = pipe.detector
        factory = (lambda: SimulatedDetector()) if isinstance(live_det, SimulatedDetector) else (lambda: live_det)
        ss.bench = evaluation.run_benchmark(factory, n_frames=n_frames, zones=tuple(active_zones) or None,
                                            progress=lambda f, name: bar.progress(f, text=f"Finished: {name}"))
        bar.empty()
    bench = ss.bench
    if not bench:
        st.warning("No benchmark results yet. Press RUN BENCHMARK.")
    else:
        names = [c["condition"] for c in bench["conditions"]]
        meta = bench.get("meta", {})
        st.caption(f"Run: {meta.get('created', '--')}  |  frames/condition: {meta.get('frames', '--')}  |  "
                   f"{'SYNTHETIC scene' if meta.get('synthetic', True) else 'external dataset'}  |  detector: {bench['conditions'][0].get('detector', '--')}")
        cond = st.selectbox("Condition", names)
        ov = bench["per_class"][cond].get("__overall__", {})
        k1, k2, k3, k4 = st.columns(4)
        crow = next(c for c in bench["conditions"] if c["condition"] == cond)
        k1.metric("Precision (micro)", f"{ov.get('precision', 0):.3f}")
        k2.metric("Recall (micro)", f"{ov.get('recall', 0):.3f}")
        k3.metric("FPS (pipeline)", f"{crow['fps']:.1f}")
        k4.metric("Inference (ms)", f"{crow['latency_ms']:.1f}")
        e1, e2 = st.columns(2)
        with e1:
            st.markdown(panel_title("Precision / Recall / F1 per class", cond), unsafe_allow_html=True)
            pc = {k: v for k, v in bench["per_class"][cond].items() if k != "__overall__"}
            show_plot(st.empty(), charts.pr_figure(pc))
        with e2:
            st.markdown(panel_title("Multi-class confusion matrix", "rows = truth, cols = predicted"), unsafe_allow_html=True)
            cm = bench["confusion"][cond]
            show_plot(st.empty(), charts.confusion_figure(cm["matrix"], cm["labels"]))
        e3, e4 = st.columns(2)
        with e3:
            st.markdown(panel_title("Drone-vs-Bird", "2x2 confusion, other classes excluded"), unsafe_allow_html=True)
            lab = cm["labels"]
            iu, ib = lab.index(cfg.HOSTILE_UAV), lab.index(cfg.BIRD_CLUTTER)
            m2 = [[cm["matrix"][iu][iu], cm["matrix"][iu][ib]], [cm["matrix"][ib][iu], cm["matrix"][ib][ib]]]
            show_plot(st.empty(), charts.confusion_figure(m2, [cfg.HOSTILE_UAV, cfg.BIRD_CLUTTER], height=300))
        with e4:
            st.markdown(panel_title("FPS / latency / recall", "clear vs fog vs night-vision vs thermal"), unsafe_allow_html=True)
            show_plot(st.empty(), charts.fps_figure(bench["conditions"]))
        st.dataframe([{k: v for k, v in c.items()} for c in bench["conditions"]], hide_index=True)
    st.markdown(panel_title("Live pipeline performance", "this session"), unsafe_allow_html=True)
    show_plot(st.empty(), charts.perf_figure(ss.perf))

# ==========================================================================
# Live loop (a widget change triggers a rerun, which cleanly restarts it)
# ==========================================================================
if live:
    budget = 1.0 / target_fps
    while True:
        t0 = time.perf_counter()
        res = pipe.step(params)
        if res is None:
            st.warning("End of video stream.")
            break
        renderer.render(res, True)
        if not res.no_signal:
            maybe_play(res)
        if not pipe.source.is_live:
            spare = budget - (time.perf_counter() - t0)
            if spare > 0:
                time.sleep(spare)
