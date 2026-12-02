"""
Differentiated tactical alert tones (Web Audio API + HTML5 <audio> fallback)
============================================================================
Each signal has its own sound so an operator can tell the threat type by ear:

  intrusion  SIG-INTRUSION     pulsed two-tone square beeps (880 / 660 Hz)          - "someone is there"
  uav        SIG-UAV           fast rising/falling buzz sweep 1.0 <-> 1.5 kHz        - drone-warning warble
  airstrike  SIG-AIR-STRIKE    slow 650 <-> 1150 Hz wail, 4 cycles                   - klaxon
  zone       SIG-DANGER-ZONE   triple high beeps (1.4 kHz) repeated                  - breach alarm
  safe       SIG-SAFE          single soft chirp (optional, off by default)

`alert_html(kind, nonce)` returns a tiny HTML/JS document for a 1-px iframe; a new nonce makes
the browser re-run the script. Primary path = Web Audio oscillator; if the AudioContext stays
suspended (autoplay policy) a pre-rendered WAV of the same pattern plays through <audio>.
Browsers need one user gesture first: pressing ENGAGE or any TEST button counts.
"""
from __future__ import annotations

import base64
import io
import json
import wave
from functools import lru_cache
from typing import Dict, List, Tuple

import numpy as np

# segment = (freq_start_hz, freq_end_hz, seconds, gain); gain 0 = silence
Seg = Tuple[float, float, float, float]


def _rep(seq: List[Seg], n: int) -> List[Seg]:
    return seq * n


PATTERNS: Dict[str, Dict] = {
    "intrusion": {"wave": "square", "segs":
                  _rep([(880, 880, 0.18, 0.22), (0, 0, 0.07, 0), (660, 660, 0.18, 0.22), (0, 0, 0.30, 0)], 3)},
    "uav": {"wave": "sawtooth", "segs": _rep([(1000, 1500, 0.12, 0.20), (1500, 1000, 0.12, 0.20)], 10)},
    "airstrike": {"wave": "sawtooth", "segs": _rep([(650, 1150, 0.40, 0.26), (1150, 650, 0.40, 0.26)], 4)},
    "zone": {"wave": "square", "segs":
             _rep(_rep([(1400, 1400, 0.09, 0.22), (0, 0, 0.06, 0)], 3) + [(0, 0, 0.22, 0)], 4)},
    "safe": {"wave": "sine", "segs": [(600, 900, 0.14, 0.18)]},
}
ALERT_KINDS = tuple(PATTERNS)


def _duration(kind: str) -> float:
    return sum(s[2] for s in PATTERNS[kind]["segs"])


@lru_cache(maxsize=None)
def _wav_b64(kind: str, sr: int = 22050) -> str:
    """Pre-render a pattern as mono 16-bit WAV (base64) for the <audio> fallback."""
    spec = PATTERNS[kind]
    chunks = []
    phase = 0.0
    for f0, f1, dur, g in spec["segs"]:
        n = max(1, int(sr * dur))
        if g == 0:
            chunks.append(np.zeros(n))
            continue
        f = np.linspace(f0, f1, n)
        ph = phase + 2 * np.pi * np.cumsum(f) / sr
        phase = float(ph[-1])
        w = {"sine": np.sin(ph), "square": np.sign(np.sin(ph)) * 0.8,
             "sawtooth": 2 * ((ph / (2 * np.pi)) % 1.0) - 1}[spec["wave"]]
        env = np.minimum(1.0, np.minimum(np.arange(n) / (0.006 * sr), (n - np.arange(n)) / (0.006 * sr)))
        chunks.append(w * env * g)
    pcm = (np.concatenate(chunks) * 32767 * 0.9).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w_:
        w_.setnchannels(1)
        w_.setsampwidth(2)
        w_.setframerate(sr)
        w_.writeframes(pcm.tobytes())
    return base64.b64encode(buf.getvalue()).decode()


def alert_html(kind: str, nonce: int) -> str:
    kind = kind if kind in PATTERNS else "airstrike"
    spec = PATTERNS[kind]
    segs = json.dumps(spec["segs"])
    wav = _wav_b64(kind)
    return f"""<!-- alert {kind} #{nonce} -->
<audio id="fb" src="data:audio/wav;base64,{wav}" preload="auto"></audio>
<script>
(function() {{
  var played = false, segs = {segs};
  window.__garudaAlert = {{nonce: {nonce}, kind: '{kind}', state: 'init', path: 'webaudio'}};
  function fallback() {{
    if (played) return; played = true;
    window.__garudaAlert.path = 'html5-audio';
    var a = document.getElementById('fb'); a.volume = 0.85;
    a.play().then(function() {{ window.__garudaAlert.state = 'fallback-playing'; }})
            .catch(function() {{ window.__garudaAlert.state = 'blocked'; }});
  }}
  try {{
    var AC = window.AudioContext || window.webkitAudioContext;
    var ctx = new AC(); ctx.resume();
    var gain = ctx.createGain(); gain.gain.value = 0; gain.connect(ctx.destination);
    var osc = ctx.createOscillator(); osc.type = '{spec["wave"]}'; osc.connect(gain);
    var t = ctx.currentTime + 0.02;
    osc.frequency.setValueAtTime(segs[0][0] || 440, t);
    segs.forEach(function(s) {{
      var f0 = s[0], f1 = s[1], d = s[2], g = s[3];
      if (g > 0) {{
        osc.frequency.setValueAtTime(f0, t);
        osc.frequency.linearRampToValueAtTime(f1, t + d);
        gain.gain.setValueAtTime(0.0, t);
        gain.gain.linearRampToValueAtTime(g, t + 0.006);
        gain.gain.setValueAtTime(g, t + d - 0.008);
        gain.gain.linearRampToValueAtTime(0.0, t + d);
      }}
      t += d;
    }});
    osc.start(); osc.stop(t + 0.1);
    setTimeout(function() {{
      window.__garudaAlert.state = ctx.state;
      if (ctx.state !== 'running') fallback();
    }}, 250);
  }} catch (e) {{ fallback(); }}
}})();
</script>"""


def siren_html(nonce: int) -> str:
    """Backward-compatible alias: the klaxon used for aerial threats."""
    return alert_html("airstrike", nonce)


def alert_seconds(kind: str) -> float:
    """Length of a pattern, used by the UI to avoid retriggering a sound while it still plays."""
    return _duration(kind) if kind in PATTERNS else 3.2
