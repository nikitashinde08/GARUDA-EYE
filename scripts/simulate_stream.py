#!/usr/bin/env python3
"""
Simulated drone / camera video stream (MJPEG over HTTP) - no extra software needed.

Serves either the built-in synthetic sky scene or any video file (looped) at
    http://<host>:<port>/video      <- feed this URL to GARUDA-EYE "LIVE DRONE FEED"
    http://<host>:<port>/           <- tiny test page (open in any browser / phone)

Examples
    python scripts/simulate_stream.py                          # synthetic scene, port 8090
    python scripts/simulate_stream.py --scenario SIG-UAV
    python scripts/simulate_stream.py --video clips/drone.mp4 --fps 25 --port 8091
    python scripts/simulate_stream.py --host 0.0.0.0           # reachable from another machine / phone

Tip: stop and restart this script while GARUDA-EYE is connected to watch the automatic reconnect.
NOTE: the SIM-ORACLE detector needs the in-app simulator; on this stream use YOLOv8 / RT-DETR.
"""
import argparse
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import settings as cfg  # noqa: E402
from src.video_sources import SyntheticSkySource  # noqa: E402


def make_frame_iter(args):
    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            sys.exit(f"Cannot open video: {args.video}")

        def it():
            while True:
                ok, fr = cap.read()
                if not ok:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                h, w = fr.shape[:2]
                if w > args.width:
                    fr = cv2.resize(fr, (args.width, int(h * args.width / w)))
                yield fr
        return it()
    src = SyntheticSkySource(scenario=args.scenario, fps=args.fps)

    def it2():
        while True:
            yield src.read()[0]
    return it2()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--video", default="", help="video file to loop instead of the synthetic scene")
    ap.add_argument("--scenario", default=cfg.SIM_SCENARIOS[0], choices=cfg.SIM_SCENARIOS)
    ap.add_argument("--quality", type=int, default=80)
    args = ap.parse_args()

    frames = make_frame_iter(args)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def do_GET(self):
            if self.path.startswith("/video"):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                period = 1.0 / args.fps
                try:
                    while True:
                        t0 = time.time()
                        ok, buf = cv2.imencode(".jpg", next(frames), [cv2.IMWRITE_JPEG_QUALITY, args.quality])
                        if ok:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(buf))
                            self.wfile.write(buf.tobytes())
                            self.wfile.write(b"\r\n")
                        time.sleep(max(0.0, period - (time.time() - t0)))
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
            else:
                body = b"<html><body style='background:#000;color:#0ff;font-family:monospace'>GARUDA-EYE test stream<br><img src='/video' style='max-width:100%'></body></html>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Streaming at http://{args.host}:{args.port}/video  ({args.fps:.0f} fps)  - Ctrl+C to stop")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
