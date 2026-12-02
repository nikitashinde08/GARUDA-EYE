"""Starts the simulated MJPEG stream, connects ThreadedStreamSource, kills + restarts the stream and
checks status transitions, auto-reconnect and frame delivery.   python tests/test_live_reconnect.py"""
import subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.video_sources import ThreadedStreamSource

PORT = 8097
def start():
    return subprocess.Popen([sys.executable, str(ROOT / "scripts/simulate_stream.py"), "--port", str(PORT), "--fps", "20"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def wait_state(src, want, timeout=25):
    t0 = time.time()
    while time.time() - t0 < timeout:
        src.read()
        if src.link_info()["state"] == want:
            return True
    return False

srv = start(); time.sleep(1.5)
src = ThreadedStreamSource(f"http://127.0.0.1:{PORT}/video", "DRONE", fps_limit=15)
assert wait_state(src, "LIVE"), src.link_info()
frames = 0; t0 = time.time()
while time.time() - t0 < 3:
    pkt = src.read()
    if pkt and not pkt[1].get("no_signal"): frames += 1
info = src.link_info(); print("LIVE:", info, "frames in 3s:", frames)
assert 25 <= frames <= 60, frames                      # 15 fps cap
srv.terminate(); srv.wait()
assert wait_state(src, "RECONNECTING"), src.link_info()
pkt = src.read(); assert pkt[1].get("no_signal"), "expected NO SIGNAL slate"
print("link lost ->", src.link_info()["state"], "(NO SIGNAL slate shown)")
srv = start()
assert wait_state(src, "LIVE", 40), src.link_info()
print("recovered:", src.link_info())
assert src.link_info()["reconnects"] >= 1
src.release(); srv.terminate()
print("PASS")
