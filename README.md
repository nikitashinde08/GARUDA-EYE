# GARUDA-EYE — Multi-Threat Aerial & Perimeter Surveillance Station

Python 3.10+ · OpenCV · PyTorch · Ultralytics YOLOv8 / RT-DETR · ByteTrack-style tracker + Kalman filter · Streamlit.
Runs locally on a laptop. Vision-only (no radar). Research / academic prototype.

## Install & run
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Works out of the box with **zero weights**: the *Synthetic Sky Simulator* + *Simulated oracle* detector exercise every feature.

## What is new in v3 (GARUDA-EYE)
| Area | Files |
|---|---|
| Tactical classes (`HOSTILE_UAV`, `HOSTILE_JET`, `FRIENDLY_AIRCRAFT`, `FRIENDLY_SOLDIER`, `SUSPICIOUS_PERSON`, `BIRD_CLUTTER`) + fallback mapping | `config/settings.py`, `src/detector.py` |
| Live drone feed (RTSP/HTTP/UDP/RTMP) + live phone camera + webcam, auto-reconnect, frame buffer, status, FPS cap | `src/video_sources.py`, `app.py` |
| Danger zones (presets + custom box/polygon, toggle, breach/approach states) | `config/settings.py`, `src/analytics.py`, `src/overlay.py` |
| Signals `SIG-SAFE / INTRUSION / UAV / AIR-STRIKE / DANGER-ZONE` with distinct severity, overlay, audio, log | `src/analytics.py`, `src/audio.py`, `src/overlay.py`, `src/briefing.py`, `app.py` |
| ONNX / OpenVINO inference + latency/FPS display | `src/detector.py`, `scripts/export_model.py`, `app.py` |
| 3.0 s persistence rule + Time-to-Impact | `src/analytics.py` |
| Evidence snapshots → `exports/snapshots/` and embedded in the briefing | `src/analytics.py`, `src/pipeline.py`, `src/briefing.py` |
| Polar tactical radar (Plotly) | `src/charts.py` |
| "Model Analytics & Evaluation" tab (precision/recall, confusion matrices, Drone-vs-Bird, FPS by condition) | `app.py`, `src/evaluation.py`, `src/charts.py` |

## How classification works (important)
*Affiliation (hostile / friendly / suspicious) is not visible in pixels.*
1. **Custom weights** whose class names match the taxonomy (or aliases like `drone`, `enemy_jet`, `soldier`, `intruder`) are used directly. Train with `scripts/train_detector.py` (class order is in its header).
2. **Stock COCO weights / demo mode** → fallback rules (`config/settings.py`, `AffiliationResolver` in `src/detector.py`):
   `bird→BIRD_CLUTTER`, `kite→HOSTILE_UAV` (proxy), `airplane→AIRCRAFT`, `person→PERSON`, then
   * AIRCRAFT faster than **30 % of frame width per second** → `HOSTILE_JET`, otherwise `FRIENDLY_AIRCRAFT` (sidebar can force all-friendly / all-hostile);
   * PERSON **inside an active danger zone** → `SUSPICIOUS_PERSON`, outside → `FRIENDLY_SOLDIER` (or force all-friendly / all-suspicious).
   These are demo heuristics, **not IFF**.

## Signals
| Signal | Severity | Trigger | Sound | Evidence snapshot |
|---|---|---|---|---|
| `SIG-SAFE` | NOMINAL | friendly soldier / aircraft confirmed | none (logged quietly) | no |
| `SIG-INTRUSION` | HIGH | suspicious person inside a zone, **continuously tracked ≥ 3.0 s** (countdown shown on the box) | pulsed two-tone beeps | no |
| `SIG-UAV` | HIGH → CRITICAL | verified hostile UAV; escalates at risk ≥ 85 % or zone breach; trajectory ghosts + log | rising/falling buzz | on CRITICAL |
| `SIG-AIR-STRIKE` | CRITICAL | verified hostile jet; banner + log | slow klaxon wail | yes |
| `SIG-DANGER-ZONE` | CRITICAL | entity **inside** (BREACH) or **heading into** (APPROACH, TTI ≤ horizon / within margin) a zone | triple high beeps | yes |

* Persons inside a `FOREST` zone raise `SIG-INTRUSION` only; inside other zone types they also raise `SIG-DANGER-ZONE` (after the same persistence time).
* Friendlies inside a zone stay `SIG-SAFE` unless *Friendlies trigger zone alerts* is on.
* **TTI** = distance from the target to where its current heading first crosses the zone boundary ÷ speed (straight-line, constant velocity; ignores manoeuvres).
* Birds never raise zone alerts.

## Testing guide

### A. Everything at once, no hardware (2 minutes)
1. `streamlit run app.py` → leave *Synthetic Sky Simulator* + *Simulated oracle*.
2. Scenario **FULL TACTICAL DEMO (rolling)** → toggle **ENGAGE LIVE FEED**. A 60 s loop plays: soldiers (SAFE) → friendly aircraft (SAFE) → intruder (INTRUSION @ ≈3 s) → drone dive (UAV → DANGER-ZONE with TTI → BREACH) → jet (AIR-STRIKE).
3. Turn on **Tones armed** and press **TEST TONE** once (browsers need a click before audio).

### B. Each signal separately (Synthetic Sky Simulator → *Scenario*)
| Scenario | Zones to enable | What you should see |
|---|---|---|
| `SIG-SAFE` | any | green boxes "FRIENDLY"; log lines `SIG-SAFE …`; DEFCON stays 5; **no sound, no snapshot** |
| `SIG-INTRUSION` | **FOREST PERIMETER (WEST)** | soldiers stay green; the intruder walks left into the shaded forest zone, its box reads `SUSPECT VERIFY 0.0/3.0s … 3.0/3.0s`, then `SIG-INTRUSION` banner, beeps, log with timestamp + `GRID` sector. Raise *Intrusion persistence* to 6 s to watch it wait longer. |
| `SIG-UAV` | any | a drone patrols the upper sky; verified after ≈0.3 s → `SIG-UAV` HIGH, ghost trajectory, buzz. Birds stay "BIRD" and silent |
| `SIG-AIR-STRIKE` | any | fast dark jet crosses every 10 s → critical banner, klaxon, snapshot, DEFCON 1 |
| `SIG-DANGER-ZONE` | **SENSITIVE SECTOR ALPHA** | drone dives on the centre sector: amber `ENTRY T+x.xs` marker and `TTI` label → zone turns red (BREACH) → CRITICAL tone + snapshot. Enable **RESTRICTED AIRSPACE (NORTH)** or **BORDER CORRIDOR (EAST)** to see jets trigger it too |

Evidence: every CRITICAL signal writes `exports/snapshots/<session>_<time>_<SIG>_TRK<id>.jpg` (boxes, signal tag, timestamp, sector, TTI). Press **EXPORT TACTICAL INTELLIGENCE BRIEFING** → `briefing.html` embeds the latest 6, the ZIP also contains all of them under `snapshots/`.

### C. Simulated drone stream (tests connection, buffering, reconnect, FPS cap)
```bash
python scripts/simulate_stream.py --port 8090            # terminal 1  (add --video clip.mp4 to loop a real clip)
```
In the app: **Input feed → LIVE DRONE FEED**, preset *Simulated drone feed* (`http://127.0.0.1:8090/video`), detector **YOLOv8** → ENGAGE. The LINK panel shows `LIVE`, RX FPS, latency, dropped frames. Press Ctrl+C in terminal 1 → `RECONNECTING` + NO SIGNAL slate; restart it → returns to `LIVE` by itself. Move the *Live frame-rate cap* slider to see FPS follow it.
*The simulated-oracle detector only works on the in-app simulator.* On a stream use YOLOv8 / RT-DETR; stock YOLO will find few targets in the cartoon scene, so use this test for the **link**, and real footage (below) for detections.

Real drone / gateway: use the matching URL — `rtsp://<ip>:<port>/<path>`, `http://<ip>:<port>/video` (MJPEG), `udp://0.0.0.0:5600` (H.264/MPEG-TS from a ground-station or `ffmpeg … -f mpegts udp://<laptop-ip>:5600`). Credentials in the URL (`rtsp://user:pass@ip/…`) are masked in the UI.

### D. Live phone camera
1. Phone and laptop on the **same Wi-Fi** (guest networks that isolate clients will not work).
2. Android: install **IP Webcam** → *Start server* → note the address, e.g. `http://192.168.1.50:8080`. (iPhone: use an app that exposes MJPEG/RTSP such as *EpocCam/iVCam/Larix*; DroidCam also works.) Check `http://<phone-ip>:8080/video` opens in the laptop's browser first.
3. App: **Input feed → LIVE PHONE CAMERA → Wi-Fi URL**, pick *IP Webcam – MJPEG*, replace the IP, detector **YOLOv8**, ENGAGE. Status shows `CONNECTING → LIVE`. Lower *Max stream width* / FPS cap if the laptop lags. USB tethered phone/webcam: choose *USB / webcam index*.
4. Real-world signal tests with the phone (stock YOLO, `PERSON` rule):
   * Enable a zone that covers part of the frame (use *Custom zone* box, type **FOREST**). Walk **outside** it → `SIG-SAFE` (friendly soldier). Walk **into** it and stay → countdown `x/3.0s` → `SIG-INTRUSION`.
   * Use a **SENSITIVE/BORDER**-type custom zone to also get `SIG-DANGER-ZONE` + snapshot.
   * Point the phone at a monitor playing aircraft / drone footage for `SIG-AIR-STRIKE` / `SIG-UAV` (stock COCO has *airplane* and uses *kite* as a UAV proxy; best results with custom weights).

### E. Faster inference (ONNX / OpenVINO)
```bash
python scripts/export_model.py --weights weights/best.pt --format onnx --imgsz 960 --benchmark
```
Sidebar → *Inference runtime → ONNX*. Live **INFER ms / PIPE FPS** are in the status strip and the *FPS / LATENCY* chart. (Or use *Export for faster CPU inference* in the sidebar.)

### F. Evaluation tab
**Model Analytics & Evaluation → RUN BENCHMARK** runs the full pipeline over an identical scripted scene for CLEAR / FOG / NIGHT-VISION / THERMAL and plots precision/recall/F1, the 6-class confusion matrix, a Drone-vs-Bird 2×2, and FPS/latency/recall per condition. Numbers on the synthetic scene are *not* real-world accuracy (see the note in the tab); put real evaluation results in `data/benchmarks/results.json` (same schema as `evaluation.save_results`).

### Automated tests
```bash
python tests/test_signals.py          # geometry/TTI, every SIG-*, exact 3.0 s persistence, snapshots
python tests/test_live_reconnect.py   # live MJPEG ingest, FPS cap, link loss, auto-reconnect
python tests/test_app_smoke.py        # headless Streamlit run of the whole UI
```

## Project layout
```
app.py                     Streamlit UI (2 tabs)
config/settings.py         classes, zones, signals, tuning
src/detector.py            YOLO/RT-DETR (+ONNX/OpenVINO), affiliation rules, sim detector
src/video_sources.py       simulator, files, threaded live sources
src/tracker.py             ByteTrack-lite + Kalman + drone/bird verifier
src/analytics.py           risk, zone geometry, TTI, signal engine, snapshots, log, DEFCON
src/overlay.py             HUD, danger zones, banners
src/audio.py               per-signal alert tones
src/briefing.py            intelligence report + evidence + ZIP
src/charts.py              Plotly: kinematics, polar radar, evaluation charts
src/evaluation.py          benchmark runner
scripts/                   export_model.py, simulate_stream.py, train_detector.py
tests/                     signal, live-link and UI smoke tests
```

## Limitations
Speed/range are uncalibrated pixel estimates; TTI is straight-line; thermal/night views are pseudo-sensor renderings; risk scoring is heuristic and unvalidated; affiliation uses demo rules unless custom weights supply it. The ONNX/OpenVINO path was written to the Ultralytics export API but could not be executed in the authoring sandbox (no PyTorch there) — run `export_model.py --benchmark` once on your machine to confirm.
