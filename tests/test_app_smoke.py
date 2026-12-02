"""Headless smoke test: python tests/test_app_smoke.py"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from streamlit.testing.v1 import AppTest

at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
assert not at.exception, at.exception
print("tabs:", [t.label for t in at.tabs])
print("sidebar selectboxes:", [s.label for s in at.sidebar.selectbox][:6])
# switch to each source type and make sure nothing explodes
for mode in ("LIVE DRONE FEED (RTSP / HTTP / UDP)", "LIVE PHONE CAMERA (Wi-Fi / USB)", "Webcam (laptop)", "Synthetic Sky Simulator"):
    at.sidebar.selectbox[0].set_value(mode).run()
    assert not at.exception, (mode, at.exception)
    print("OK:", mode)
print("PASS")
