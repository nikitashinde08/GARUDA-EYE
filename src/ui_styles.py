"""
GARUDA-EYE :: visual layer
========================
All CSS (glassmorphism, radar rings, scanning grid, LED pulses, hover
elevations) and the HTML builders for the KPI HUD, tracking table, radar
blips, status strip and terminal-style event log.
"""
from __future__ import annotations

import html
from typing import Dict, List

from config import settings as cfg

# ==========================================================================
# CSS
# ==========================================================================
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Rajdhani:wght@400;500;600;700&family=Share+Tech+Mono&display=swap');

:root{
  --bg:#07090E; --cyan:#00E5FF; --green:#00FFA3; --amber:#FFB020;
  --orange:#FF6B35; --red:#FF2A6D; --dim:#6B7C93; --txt:#C8D6E5;
  --glass:rgba(14,21,34,.58); --edge:rgba(0,229,255,.20);
  --mono:'Share Tech Mono','JetBrains Mono',ui-monospace,monospace;
  --disp:'Orbitron','Rajdhani',sans-serif;
}

/* ---------- global canvas ---------- */
html, body, .stApp{font-family:'Rajdhani',system-ui,sans-serif;color:var(--txt);}
.stApp{
  isolation:isolate;
  background:
    radial-gradient(1200px 700px at 10% -10%, #10213a 0%, transparent 60%),
    radial-gradient(900px 600px at 105% 0%, #1b0f26 0%, transparent 55%),
    #07090E;
}
.stApp::before{            /* faint tactical grid across the whole screen */
  content:""; position:fixed; inset:0; z-index:-1; pointer-events:none;
  background-image:
    linear-gradient(rgba(0,229,255,.035) 1px, transparent 1px),
    linear-gradient(90deg, rgba(0,229,255,.035) 1px, transparent 1px);
  background-size:48px 48px;
  -webkit-mask-image:radial-gradient(ellipse at center, #000 35%, transparent 100%);
          mask-image:radial-gradient(ellipse at center, #000 35%, transparent 100%);
}
header[data-testid="stHeader"]{background:transparent;}
#MainMenu, footer{visibility:hidden;}
.block-container{padding-top:1.1rem; padding-bottom:2rem; max-width:1900px;}
h1,h2,h3,h4{font-family:var(--disp)!important; letter-spacing:.14em; color:var(--cyan)!important;}
::-webkit-scrollbar{width:8px;height:8px} ::-webkit-scrollbar-thumb{background:rgba(0,229,255,.28);border-radius:8px}
::-webkit-scrollbar-track{background:transparent}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"]{
  background:linear-gradient(180deg, rgba(9,14,24,.96), rgba(7,9,14,.98));
  border-right:1px solid var(--edge);
}
section[data-testid="stSidebar"] h3{font-size:.8rem!important; margin-top:1.1rem;}
section[data-testid="stSidebar"] label p{font-size:.95rem;}

/* ---------- glass panels (st.container(key="glass_*")) ---------- */
[class*="st-key-glass"]{
  background:var(--glass); border:1px solid var(--edge); border-radius:16px;
  padding:14px 16px; backdrop-filter:blur(14px) saturate(140%);
  -webkit-backdrop-filter:blur(14px) saturate(140%);
  box-shadow:0 8px 32px rgba(0,0,0,.45), inset 0 1px 0 rgba(255,255,255,.04);
  transition:transform .28s ease, box-shadow .28s ease, border-color .28s ease;
  margin-bottom:12px;
}
[class*="st-key-glass"]:hover{
  transform:translateY(-3px); border-color:rgba(0,229,255,.45);
  box-shadow:0 14px 40px rgba(0,0,0,.55), 0 0 24px rgba(0,229,255,.12);
}
.ptitle{
  font-family:var(--disp); font-size:.74rem; letter-spacing:.28em; color:var(--cyan);
  display:flex; align-items:center; gap:10px; margin:2px 0 10px 0; text-transform:uppercase;
}
.ptitle::before{content:""; width:8px; height:8px; background:var(--cyan); box-shadow:0 0 10px var(--cyan); transform:rotate(45deg);}
.ptitle .sub{margin-left:auto; color:var(--dim); font-family:var(--mono); letter-spacing:.08em; font-size:.7rem;}

/* ---------- header ---------- */
.hdr{display:flex; align-items:center; gap:18px; padding:8px 4px 14px 4px;}
.hdr .brand{
  font-family:var(--disp); font-weight:900; font-size:1.9rem; letter-spacing:.22em;
  background:linear-gradient(90deg,#00E5FF,#00FFA3 60%,#00E5FF); background-size:200% auto;
  -webkit-background-clip:text; background-clip:text; color:transparent; animation:shine 6s linear infinite;
  text-shadow:0 0 30px rgba(0,229,255,.35);
}
.hdr .tag{font-family:var(--disp); font-size:.72rem; letter-spacing:.34em; color:var(--dim);}
.hdr .cand{margin-left:auto; font-family:var(--mono); font-size:.72rem; color:var(--dim); letter-spacing:.1em; text-align:right;}
@keyframes shine{to{background-position:200% center}}

.led{display:inline-block; width:10px; height:10px; border-radius:50%; background:var(--green);
     box-shadow:0 0 10px var(--green), 0 0 22px var(--green); animation:ledPulse 1.6s ease-in-out infinite;}
.led.red{background:var(--red); box-shadow:0 0 10px var(--red), 0 0 22px var(--red); animation-duration:.7s;}
.led.amber{background:var(--amber); box-shadow:0 0 10px var(--amber), 0 0 22px var(--amber);}
.led.off{background:#344; box-shadow:none; animation:none;}
@keyframes ledPulse{0%,100%{opacity:1; transform:scale(1)} 50%{opacity:.35; transform:scale(.78)}}

/* ---------- status chips ---------- */
.strip{display:flex; flex-wrap:wrap; gap:8px; margin:2px 0 12px 0;}
.chip{font-family:var(--mono); font-size:.74rem; letter-spacing:.08em; padding:4px 10px; border-radius:999px;
      border:1px solid var(--edge); background:rgba(0,229,255,.06); color:var(--txt); display:flex; align-items:center; gap:7px;}
.chip b{color:var(--cyan); font-weight:400;}

/* ---------- KPI cards ---------- */
.kpis{display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:14px; margin-bottom:14px;}
@media (max-width:1100px){.kpis{grid-template-columns:repeat(2,minmax(0,1fr));}}
.kpi{
  --c:var(--cyan); position:relative; padding:14px 18px 12px 18px; border-radius:16px; overflow:hidden;
  background:linear-gradient(150deg, rgba(20,31,50,.78), rgba(9,14,24,.62));
  border:1px solid color-mix(in srgb, var(--c) 28%, transparent);
  backdrop-filter:blur(12px); box-shadow:0 8px 28px rgba(0,0,0,.45);
  transition:transform .28s ease, box-shadow .28s ease;
}
.kpi:hover{transform:translateY(-5px); box-shadow:0 16px 40px rgba(0,0,0,.6), 0 0 30px color-mix(in srgb, var(--c) 28%, transparent);}
.kpi::before{content:""; position:absolute; left:0; right:0; top:0; height:2px;
             background:linear-gradient(90deg, transparent, var(--c), transparent); animation:sweepbar 3.2s linear infinite;}
.kpi::after{content:""; position:absolute; right:-30px; top:-30px; width:110px; height:110px; border-radius:50%;
            background:radial-gradient(circle, color-mix(in srgb, var(--c) 22%, transparent), transparent 70%);}
@keyframes sweepbar{0%{transform:translateX(-100%)} 100%{transform:translateX(100%)}}
.kpi .lbl{font-family:var(--disp); font-size:.66rem; letter-spacing:.24em; color:var(--dim);}
.kpi .val{font-family:var(--disp); font-weight:700; font-size:2.35rem; line-height:1.15; color:var(--c); text-shadow:0 0 20px var(--c);}
.kpi .val small{font-size:.9rem; letter-spacing:.1em; color:var(--dim); text-shadow:none; margin-left:6px;}
.kpi .sub{font-family:var(--mono); font-size:.72rem; color:var(--dim); letter-spacing:.06em;}
.kpi.alert{animation:critGlow 1s ease-in-out infinite;}
@keyframes critGlow{0%,100%{box-shadow:0 8px 28px rgba(0,0,0,.45), 0 0 0 rgba(255,42,109,0)}
                    50%{box-shadow:0 8px 28px rgba(0,0,0,.45), 0 0 38px rgba(255,42,109,.65); border-color:var(--red)}}

/* ---------- video scope (st.container(key="scope_video")) ---------- */
.st-key-scope_video{position:relative; overflow:hidden; border-radius:12px; border:1px solid rgba(0,229,255,.38);
                    box-shadow:0 0 26px rgba(0,229,255,.16), inset 0 0 40px rgba(0,0,0,.5); background:#04060a; min-height:200px;}
.st-key-scope_video img{width:100%; display:block;}
.st-key-scope_video::before{   /* tactical grid over feed */
  content:""; position:absolute; inset:0; z-index:5; pointer-events:none;
  background-image:linear-gradient(rgba(0,229,255,.07) 1px, transparent 1px),
                   linear-gradient(90deg, rgba(0,229,255,.07) 1px, transparent 1px);
  background-size:60px 60px;
}
.st-key-scope_video::after{    /* animated scan line */
  content:""; position:absolute; left:0; right:0; top:-120px; height:120px; z-index:6; pointer-events:none;
  background:linear-gradient(180deg, transparent, rgba(0,229,255,.10) 55%, rgba(0,229,255,.38) 100%);
  border-bottom:1px solid rgba(0,229,255,.7); animation:scan 4.2s linear infinite;
}
@keyframes scan{0%{top:-120px} 100%{top:100%}}
@keyframes critPulse{0%,100%{box-shadow:0 0 18px rgba(255,42,109,.35), inset 0 0 40px rgba(255,42,109,.12)}
                     50%{box-shadow:0 0 52px rgba(255,42,109,.9), inset 0 0 80px rgba(255,42,109,.35)}}

/* ---------- radar ---------- */
.st-key-radar_box{
  position:relative; width:min(100%, 250px); aspect-ratio:1/1; margin:6px auto; border-radius:50%; overflow:hidden;
  border:1px solid rgba(0,255,163,.55);
  background:
    radial-gradient(circle, rgba(0,255,163,.18) 0%, rgba(0,255,163,.03) 70%),
    repeating-radial-gradient(circle at center, transparent 0, transparent 38px, rgba(0,255,163,.28) 39px, transparent 40px);
  box-shadow:0 0 30px rgba(0,255,163,.25), inset 0 0 40px rgba(0,255,163,.12);
}
.st-key-radar_box::before{   /* crosshair spokes */
  content:""; position:absolute; inset:0; z-index:1; pointer-events:none;
  background:linear-gradient(rgba(0,255,163,.30),rgba(0,255,163,.30)) center/1px 100% no-repeat,
             linear-gradient(rgba(0,255,163,.30),rgba(0,255,163,.30)) center/100% 1px no-repeat;
}
.st-key-radar_box::after{    /* rotating sweep */
  content:""; position:absolute; inset:0; z-index:2; pointer-events:none; border-radius:50%;
  background:conic-gradient(from 0deg, transparent 0deg 270deg, rgba(0,255,163,.55) 359deg, transparent 360deg);
  animation:spin 3.2s linear infinite;
}
@keyframes spin{to{transform:rotate(360deg)}}
.radar-blips{position:relative; width:100%; aspect-ratio:1/1; z-index:3; pointer-events:none;}
.radar-ring{position:absolute; left:50%; top:50%; width:96%; height:96%; transform:translate(-50%,-50%); border-radius:50%;
            border:1px solid rgba(0,255,163,.45); animation:ringPulse 2.6s ease-out infinite;}
.radar-ring.r2{animation-delay:1.3s}
@keyframes ringPulse{0%{transform:translate(-50%,-50%) scale(.05); opacity:.9} 100%{transform:translate(-50%,-50%) scale(1); opacity:0}}
.blip{position:absolute; width:8px; height:8px; margin:-4px 0 0 -4px; border-radius:50%; background:var(--c,#00E5FF);
      box-shadow:0 0 10px var(--c,#00E5FF), 0 0 20px var(--c,#00E5FF);}
.blip.drone::after{content:""; position:absolute; inset:-5px; border-radius:50%; border:1px solid var(--c); animation:ping 1.2s ease-out infinite;}
.blip.bird{width:4px; height:4px; margin:-2px 0 0 -2px; opacity:.6; box-shadow:none;}
.blip.aircraft{width:6px; height:6px; margin:-3px 0 0 -3px; border-radius:1px; transform:rotate(45deg); box-shadow:none;}
.blip.hostile_uav,.blip.hostile_jet{border-radius:2px; transform:rotate(45deg);}
.blip.hostile_uav::after,.blip.hostile_jet::after{content:""; position:absolute; inset:-5px; border-radius:50%; border:1px solid var(--c); animation:ping 1.2s ease-out infinite;}
.blip.bird_clutter{width:4px; height:4px; margin:-2px 0 0 -2px; opacity:.6; box-shadow:none;}
.blip.friendly_aircraft,.blip.friendly_soldier{width:6px; height:6px; margin:-3px 0 0 -3px; box-shadow:none;}
.blip.suspicious_person{border-radius:0; clip-path:polygon(50% 0,100% 100%,0 100%);}
.sigrow{display:flex; align-items:center; gap:10px; padding:6px 10px; margin:4px 0; border-left:3px solid var(--sc,#00E5FF);
  background:rgba(8,16,28,.55); border-radius:4px; font-family:var(--mono,monospace); font-size:.72rem; color:#C8D6E5;}
.sigrow b{color:var(--sc,#00E5FF); letter-spacing:.08em;} .sigrow .sev{margin-left:auto; font-size:.62rem; opacity:.85;}
.sigrow.CRITICAL{animation:critPulse 1.1s ease-in-out infinite;}
.linkbox{display:flex; flex-wrap:wrap; gap:8px 16px; padding:8px 12px; border:1px solid rgba(0,229,255,.25); border-radius:10px;
  background:rgba(8,16,28,.55); font-family:var(--mono,monospace); font-size:.72rem; color:#C8D6E5; margin-bottom:8px;}
.linkbox .st{font-weight:700; letter-spacing:.1em;}
.blip.home{--c:#FF2A6D; border-radius:2px; width:6px; height:6px; margin:-3px 0 0 -3px;}
@keyframes ping{0%{transform:scale(.6); opacity:1} 100%{transform:scale(2.6); opacity:0}}

/* ---------- tracking table ---------- */
.tt-wrap{overflow-x:auto;}
.tt{width:100%; border-collapse:separate; border-spacing:0 4px; font-family:var(--mono); font-size:.72rem;}
.tt th{font-family:var(--disp); font-size:.55rem; letter-spacing:.12em; color:var(--dim); text-align:left; padding:2px 5px; font-weight:500; white-space:nowrap;}
.tt td{padding:6px 5px; white-space:nowrap; background:rgba(0,229,255,.045); color:var(--txt); transition:background .2s;}
.tt tr:hover td{background:rgba(0,229,255,.12);}
.tt td:first-child{border-left:3px solid var(--rc,#00E5FF); border-radius:8px 0 0 8px;}
.tt td:last-child{border-radius:0 8px 8px 0;}
.tt .empty{text-align:center; color:var(--dim); padding:26px; letter-spacing:.2em; border-radius:8px;}
.badge{font-family:var(--disp); font-size:.6rem; letter-spacing:.1em; padding:3px 7px; border-radius:6px; color:#07090E; font-weight:700;}
.badge.LOW{background:#00FFA3; box-shadow:0 0 10px rgba(0,255,163,.5);}
.badge.MEDIUM{background:#FFB020; box-shadow:0 0 10px rgba(255,176,32,.5);}
.badge.HIGH{background:#FF6B35; box-shadow:0 0 12px rgba(255,107,53,.6);}
.badge.CRITICAL{background:#FF2A6D; color:#fff; box-shadow:0 0 16px rgba(255,42,109,.9); animation:badgeBlink .8s ease-in-out infinite;}
@keyframes badgeBlink{50%{opacity:.55}}
.bar{height:5px; border-radius:4px; background:rgba(255,255,255,.08); min-width:70px; overflow:hidden; margin-top:4px;}
.bar i{display:block; height:100%; border-radius:4px; background:var(--rc); box-shadow:0 0 8px var(--rc);}
.cls{font-family:var(--disp); font-size:.62rem; letter-spacing:.14em;}

/* ---------- terminal log ---------- */
.term{
  height:240px; overflow-y:auto; display:flex; flex-direction:column-reverse; padding:10px 12px; border-radius:10px;
  background:linear-gradient(180deg, rgba(1,10,6,.88), rgba(2,12,10,.92)); border:1px solid rgba(0,255,163,.25);
  font-family:var(--mono); font-size:.78rem; line-height:1.5; position:relative;
  box-shadow:inset 0 0 30px rgba(0,255,163,.06);
  background-image:repeating-linear-gradient(0deg, rgba(0,255,163,.035) 0, rgba(0,255,163,.035) 1px, transparent 1px, transparent 3px);
}
.logline{white-space:pre-wrap; word-break:break-word; animation:fadein .35s ease;}
.logline .ts{color:#4e7f6b;} .logline .tag{font-weight:700; margin:0 6px;}
.lvl-INFO{color:#8fd9bf} .lvl-INFO .tag{color:#00E5FF}
.lvl-SYS{color:#7fa0b8} .lvl-SYS .tag{color:#6B7C93}
.lvl-WARN{color:#FFD27A} .lvl-WARN .tag{color:#FFB020}
.lvl-ALERT{color:#FFA57F} .lvl-ALERT .tag{color:#FF6B35}
.lvl-CRITICAL{color:#FF8FB0; text-shadow:0 0 8px rgba(255,42,109,.7)} .lvl-CRITICAL .tag{color:#FF2A6D}
.cursor{color:#00FFA3; animation:blink 1s steps(2) infinite;}
@keyframes blink{50%{opacity:0}}
@keyframes fadein{from{opacity:0; transform:translateX(-6px)} to{opacity:1; transform:none}}

/* ---------- widgets ---------- */
.stButton>button, .stDownloadButton>button{
  font-family:var(--disp); letter-spacing:.16em; font-size:.72rem; text-transform:uppercase; color:var(--cyan);
  background:linear-gradient(180deg, rgba(0,229,255,.12), rgba(0,229,255,.03));
  border:1px solid rgba(0,229,255,.55); border-radius:10px; transition:all .22s ease;
}
.stButton>button:hover, .stDownloadButton>button:hover{
  color:#07090E; background:var(--cyan); box-shadow:0 0 22px rgba(0,229,255,.7); transform:translateY(-2px); border-color:var(--cyan);
}
div[data-testid="stToggle"] label p, div[data-testid="stCheckbox"] label p{font-family:var(--mono); font-size:.8rem; letter-spacing:.06em;}
div[data-testid="stSlider"] label p{font-family:var(--mono); font-size:.78rem; letter-spacing:.08em;}
div[data-baseweb="select"]>div{background:rgba(0,229,255,.05)!important; border-color:var(--edge)!important;}
.stTabs [data-baseweb="tab"]{font-family:var(--disp); font-size:.68rem; letter-spacing:.2em;}
.stTabs [aria-selected="true"]{color:var(--cyan)!important;}

/* ---------- DEFCON posture banner ---------- */
.defbanner{
  --c:#00E5FF; position:relative; overflow:hidden; display:flex; align-items:center; gap:22px; flex-wrap:wrap;
  padding:14px 22px; margin:0 0 14px 0; border-radius:16px;
  background:linear-gradient(100deg, color-mix(in srgb, var(--c) 20%, #070a10) 0%, rgba(8,12,20,.82) 55%, color-mix(in srgb, var(--c) 10%, #070a10) 100%);
  border:1px solid color-mix(in srgb, var(--c) 60%, transparent);
  box-shadow:0 0 28px color-mix(in srgb, var(--c) 30%, transparent), inset 0 0 40px color-mix(in srgb, var(--c) 10%, transparent);
  backdrop-filter:blur(12px); animation:bannerIn .5s ease;
}
@keyframes bannerIn{from{opacity:.0; transform:translateY(-6px)} to{opacity:1; transform:none}}
.defbanner::before{            /* sweeping light bar */
  content:""; position:absolute; top:0; bottom:0; width:160px; left:-160px; pointer-events:none;
  background:linear-gradient(90deg, transparent, color-mix(in srgb, var(--c) 35%, transparent), transparent);
  animation:bannerSweep 3.6s linear infinite;
}
@keyframes bannerSweep{to{left:100%}}
.defbanner.CRITICAL{animation:bannerIn .4s ease, bannerFlash .9s ease-in-out infinite .4s;}
.defbanner.CRITICAL::after{    /* animated hazard stripes along the lower edge */
  content:""; position:absolute; left:0; right:0; bottom:0; height:6px; pointer-events:none;
  background:repeating-linear-gradient(-45deg, #FF2A6D 0 12px, #1a0710 12px 24px); background-size:34px 100%;
  animation:hazard .7s linear infinite;
}
.defbanner.ELEVATED::after{
  content:""; position:absolute; left:0; right:0; bottom:0; height:3px; pointer-events:none;
  background:linear-gradient(90deg, transparent, var(--c), transparent); animation:sweepbar 2.4s linear infinite;
}
@keyframes hazard{to{background-position:34px 0}}
@keyframes bannerFlash{0%,100%{box-shadow:0 0 28px rgba(255,42,109,.35), inset 0 0 40px rgba(255,42,109,.10)}
                       50%{box-shadow:0 0 60px rgba(255,42,109,.9), inset 0 0 70px rgba(255,42,109,.28)}}
.db-id{display:flex; align-items:center; gap:14px; min-width:240px;}
.db-k{font-family:var(--disp); font-size:.6rem; letter-spacing:.34em; color:var(--dim);}
.db-tier{font-family:var(--disp); font-weight:900; font-size:1.9rem; letter-spacing:.26em; color:var(--c); text-shadow:0 0 24px var(--c); line-height:1.1;}
.db-meter{display:flex; gap:6px; flex:1; min-width:260px; max-width:420px;}
.db-seg{flex:1; text-align:center; padding:5px 0 4px; border-radius:6px; font-family:var(--disp); font-size:.62rem; letter-spacing:.14em;
        color:rgba(200,214,229,.35); background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.08);}
.db-seg.on{color:#07090E; font-weight:700; background:var(--sc); border-color:var(--sc); box-shadow:0 0 14px var(--sc);}
.db-info{margin-left:auto; text-align:right; font-family:var(--mono); font-size:.8rem; letter-spacing:.06em; color:var(--txt);}
.db-info b{color:var(--c); font-weight:400;}
.db-info .db-def{font-family:var(--disp); font-size:.72rem; letter-spacing:.24em; color:var(--c); margin-bottom:3px;}

/* ---------- full-screen crimson alert vignette (CRITICAL only; injected by critical_style) ---------- */
@keyframes vignettePulse{0%,100%{box-shadow:inset 0 0 80px rgba(255,42,109,.18)} 50%{box-shadow:inset 0 0 190px rgba(255,42,109,.55)}}

/* ---------- classification verification mark ---------- */
.sd{font-size:.6rem; margin-right:5px;} .sd.lk{color:#00FFA3; text-shadow:0 0 6px #00FFA3;} .sd.co{color:#FFB020; animation:blink 1s steps(2) infinite;}
.vf{font-family:var(--mono); font-size:.7rem; margin-left:4px;}
.vf.ok{color:#00FFA3; text-shadow:0 0 6px #00FFA3;} .vf.pend{color:#FFB020; animation:blink 1s steps(2) infinite;}

/* ---------- sensor selector (st.radio) + briefing export button ---------- */
div[data-testid="stRadio"] label p{font-family:var(--mono); font-size:.76rem; letter-spacing:.05em;}
[class*="st-key-dl_brief"] button{
  width:100%; padding:14px 10px; font-size:.78rem; letter-spacing:.2em;
  background:linear-gradient(180deg, rgba(0,255,163,.20), rgba(0,255,163,.04)); color:#00FFA3; border:1px solid rgba(0,255,163,.7);
  box-shadow:0 0 18px rgba(0,255,163,.18);
}
[class*="st-key-dl_brief"] button:hover{background:#00FFA3!important; color:#07090E!important; box-shadow:0 0 28px rgba(0,255,163,.8);}
[class*="st-key-dl_html"] button{width:100%;}
iframe{border:none;}
"""

# ==========================================================================
# HTML builders
# ==========================================================================


def panel_title(text: str, sub: str = "") -> str:
    s = f'<span class="sub">{html.escape(sub)}</span>' if sub else ""
    return f'<div class="ptitle">{html.escape(text)}{s}</div>'


def header_html() -> str:
    return f"""
    <div class="hdr">
      <span class="led"></span>
      <div>
        <div class="brand">{cfg.APP_TITLE}</div>
        <div class="tag">{cfg.APP_SUBTITLE}</div>
      </div>
      <div class="cand">{cfg.CANDIDATE}<br>VISION-ONLY // LOCAL EXECUTION // MULTI-THREAT C2</div>
    </div>"""


_LINK_COL = {"LIVE": "#00FFA3", "LOCAL": "#00E5FF", "CONNECTING": "#FFB020", "RECONNECTING": "#FFB020",
             "STALLED": "#FF6B35", "STOPPED": "#6B7C93", "ERROR": "#FF2A6D"}


def link_panel_html(info: dict, name: str = "") -> str:
    """Connection indicator for live drone / phone / webcam feeds (state, measured FPS, latency, reconnects)."""
    st = info.get("state", "LOCAL")
    col = _LINK_COL.get(st, "#8FA3BF")
    err = f' &nbsp;<span style="color:#FF6B35">{html.escape(str(info.get("error", "")))}</span>' if info.get("error") else ""
    return (f'<div class="linkbox"><span class="st" style="color:{col}">&#9679; LINK {st}</span>'
            f'<span>{html.escape(name)}</span><span>RX <b>{info.get("fps", 0):.1f}</b> FPS</span>'
            f'<span>LAT <b>{info.get("latency_ms", 0):.0f}</b> ms</span>'
            f'<span>RECONNECTS <b>{info.get("reconnects", 0)}</b></span><span>DROPPED <b>{info.get("dropped", 0)}</b></span>{err}</div>')


def signal_panel_html(stats, max_rows: int = 8) -> str:
    """List of currently active SIG-* signals (highest severity first)."""
    if not stats.signals:
        return '<div class="sigrow" style="--sc:#00E5FF"><b>NO ACTIVE SIGNALS</b><span class="sev">PERIMETER NOMINAL</span></div>'
    rows = []
    for sg in stats.signals[:max_rows]:
        lab = cfg.CLASS_META.get(sg.cls, cfg.CLASS_META["unknown"])["short"]
        extra = f" &middot; {html.escape(sg.zone_name)}" if sg.zone_name else ""
        tti = f" &middot; TTI {sg.tti_s:.1f}s" if (sg.tti_s is not None and sg.state == "APPROACH") else ""
        rows.append(f'<div class="sigrow {sg.severity}" style="--sc:{sg.color}"><b>{sg.sig}</b>'
                    f'<span>TRK-{sg.track_id:03d} {lab}{extra}{tti} &middot; {sg.sector}</span>'
                    f'<span class="sev">{sg.severity}</span></div>')
    return "".join(rows)


def status_strip_html(live: bool, source: str, detector: str, fps: float, latency: float,
                      frame: int, clock: str, critical: bool, link: str = "") -> str:
    led = "red" if critical else ("" if live else "off")
    state = "THREAT" if critical else ("ENGAGED" if live else "STANDBY")
    return f"""
    <div class="strip">
      <span class="chip"><span class="led {led}"></span><b>{state}</b></span>
      <span class="chip">SRC <b>{html.escape(source)}</b></span>{link}
      <span class="chip">CORE <b>{html.escape(detector)}</b></span>
      <span class="chip">PIPE <b>{fps:4.1f} FPS</b></span>
      <span class="chip">INFER <b>{latency:3.0f} ms</b></span>
      <span class="chip">FRM <b>{frame:06d}</b></span>
      <span class="chip">UTC+5:30 <b>{clock}</b></span>
    </div>"""


def kpi_html(stats, critical: bool) -> str:
    name, dcol = cfg.DEFCON_META[stats.defcon]
    hostile = stats.active_drones + stats.active_jets
    air_col = cfg.COLORS["red"] if (stats.max_drone_risk >= 85 or stats.active_jets) else (cfg.COLORS["amber"] if hostile else cfg.COLORS["cyan"])
    per_col = cfg.COLORS["amber"] if stats.active_suspicious else cfg.COLORS["green"]
    top = stats.top_signal
    sig_col = top.color if top else cfg.COLORS["cyan"]
    sig_txt = top.sig if top else "NONE"
    sig_sub = (f"{top.severity} &nbsp;|&nbsp; TRK-{top.track_id:03d}" + (f" &nbsp;|&nbsp; TTI {top.tti_s:.1f}s" if top.tti_s is not None and top.state == "APPROACH" else "")
               if top else "ALL CLEAR")
    alert = " alert" if stats.defcon <= 2 else ""
    action = {1: "ESCALATE TO COMMAND", 2: "PREPARE RESPONSE"}.get(stats.defcon, "PERIMETER MONITORING")
    return f"""
    <div class="kpis">
      <div class="kpi" style="--c:{air_col}">
        <div class="lbl">HOSTILE AIR</div>
        <div class="val">{hostile:02d}<small>{stats.active_drones} UAV / {stats.active_jets} JET</small></div>
        <div class="sub">PEAK RISK {stats.max_drone_risk:4.0f}% &nbsp;|&nbsp; MAX {stats.max_speed_kmh:4.0f} KM/H</div>
      </div>
      <div class="kpi" style="--c:{per_col}">
        <div class="lbl">PERIMETER / GROUND</div>
        <div class="val">{stats.active_suspicious:02d}<small>SUSPECT</small></div>
        <div class="sub">FRIENDLY {stats.active_soldiers} SLDR / {stats.active_friendly_air} A/C &nbsp;|&nbsp; BIRDS FILTERED {stats.birds_filtered_total}</div>
      </div>
      <div class="kpi" style="--c:{sig_col}">
        <div class="lbl">ACTIVE SIGNAL</div>
        <div class="val" style="font-size:1.25rem">{sig_txt}</div>
        <div class="sub">{sig_sub} &nbsp;|&nbsp; ZONE BREACHES {stats.zone_breaches}</div>
      </div>
      <div class="kpi{alert}" style="--c:{dcol}">
        <div class="lbl">SYSTEM DEFCON</div>
        <div class="val">{stats.defcon}<small>{name}</small></div>
        <div class="sub">{action}</div>
      </div>
    </div>"""


def tracking_table_html(tracks, assessments, max_rows: int = 8, signals=()) -> str:
    sig_of = {}
    for sg in signals:
        sig_of.setdefault(sg.track_id, sg)
    rows = []
    items = sorted(tracks, key=lambda t: -assessments[t.id].score)[:max_rows]
    for t in items:
        a = assessments[t.id]
        cls = t.tactical
        uav = cls in (*cfg.HOSTILE_AIR, "unknown")
        rc = cfg.LEVEL_COLORS[a.level] if uav else cfg.CLASS_COLORS.get(cls, "#8FA3BF")
        ccol = cfg.CLASS_COLORS.get(cls, "#FFB020")
        sg = sig_of.get(t.id)
        sigtxt = f'<span style="color:{sg.color}">{sg.sig[4:]}</span>' if sg else "--"
        eta = "IN ZONE" if (a.inside and uav) else (f"{a.eta_s:4.1f}s" if (a.eta_s is not None and uav) else "--")
        sdot = ('<span class="sd co" title="coasting on Kalman prediction">&#9679;</span>' if t.coasting
                else '<span class="sd lk" title="locked on detections">&#9679;</span>')
        vmark = (f'<span class="vf ok" title="verified: kinematic/wing-beat score {t.bird_score:.2f}">&#10003;</span>' if t.verified
                 else '<span class="vf pend" title="verification in progress">&#8230;</span>')
        badge = a.level if uav else {cfg.BIRD_CLUTTER: "NOISE", cfg.SUSPICIOUS_PERSON: "SUSPECT"}.get(cls, "FRIENDLY")
        bcls = a.level if uav else ("MEDIUM" if cls == cfg.SUSPICIOUS_PERSON else "LOW")
        rows.append(f"""
        <tr style="--rc:{rc}">
          <td>{sdot}T{t.id:03d}</td>
          <td><span class="cls" style="color:{ccol}">{cfg.CLASS_META.get(cls, cfg.CLASS_META["unknown"])["label"]}</span>{vmark}</td>
          <td>{t.conf:.2f}</td>
          <td>{a.speed_kmh:4.0f}</td>
          <td>{a.heading:03.0f}&deg;</td>
          <td>{a.dist_px * cfg.PIXEL_SCALE_M:4.0f}m</td>
          <td>{eta}</td>
          <td>{sigtxt}</td>
          <td style="white-space:normal;min-width:84px"><span class="badge {bcls}">{badge}</span> <span style="color:{rc}">{a.score:3.0f}%</span>
              <div class="bar"><i style="width:{min(100, a.score):.0f}%"></i></div></td>
        </tr>""")
    body = "".join(rows) if rows else '<tr><td class="empty" colspan="9">NO CONFIRMED CONTACTS</td></tr>'
    return f"""
    <div class="tt-wrap"><table class="tt">
      <thead><tr><th>ID</th><th>CLASS</th><th>CONF</th><th>KM/H</th><th>HDG</th><th>RANGE</th><th>ETA</th><th>SIG</th><th>RISK</th></tr></thead>
      <tbody>{body}</tbody>
    </table></div>"""


def radar_blips_html(tracks, assessments, zone, frame_size, range_zone_radii: float = 6.0) -> str:
    """Blips positioned relative to the protected zone (centre of the radar)."""
    zx, zy, zr = zone
    R = zr * range_zone_radii
    out = ['<div class="radar-blips"><div class="radar-ring"></div><div class="radar-ring r2"></div>',
           '<div class="blip home" style="left:50%;top:50%"></div>']
    for t in tracks:
        a = assessments.get(t.id)
        if a is None:
            continue
        cx, cy = t.center
        px = 50 + (cx - zx) / R * 50
        py = 50 + (cy - zy) / R * 50
        if not (2 < px < 98 and 2 < py < 98):
            continue
        uav = t.tactical in (*cfg.HOSTILE_AIR, "unknown")
        col = cfg.LEVEL_COLORS[a.level] if uav else cfg.CLASS_COLORS.get(t.tactical, "#8FA3BF")
        kind = t.tactical.lower()
        out.append(f'<div class="blip {kind}" style="left:{px:.1f}%;top:{py:.1f}%;--c:{col}"></div>')
    out.append("</div>")
    return "".join(out)


def log_html(events) -> str:
    """Newest line is last in time but FIRST in DOM; column-reverse pins to bottom."""
    lines = []
    for e in reversed(list(events)):
        lines.append(
            f'<div class="logline lvl-{e.level}"><span class="ts">{e.ts}</span>'
            f'<span class="tag">[{e.level:^8}]</span>{html.escape(e.message)}</div>')
    return '<div class="term"><div class="cursor">&#9611;</div>' + "".join(lines) + "</div>"


def critical_style(on: bool) -> str:
    """Red-flash the video scope and pulse a crimson vignette around the whole screen."""
    if not on:
        return "<style></style>"
    return ("<style>.st-key-scope_video{border-color:#FF2A6D!important; "
            "animation:critPulse .8s ease-in-out infinite!important;}"
            ".stApp::after{content:'';position:fixed;inset:0;pointer-events:none;z-index:999;"
            "animation:vignettePulse 1.1s ease-in-out infinite;}</style>")


_SEG_COLORS = {5: "#00E5FF", 4: "#00E5FF", 3: "#FFB020", 2: "#FF6B35", 1: "#FF2A6D"}


def defcon_banner_html(stats, n_tracks: int = 0) -> str:
    """Posture banner: NOMINAL (cyan) -> ELEVATED (amber/orange) -> CRITICAL (crimson)."""
    tier, col = cfg.POSTURE_TIERS[stats.defcon]
    dname = cfg.DEFCON_META[stats.defcon][0]
    lit = 6 - stats.defcon                      # DEFCON 5 lights 1 segment ... DEFCON 1 lights all 5
    segs = "".join(
        f'<div class="db-seg{" on" if i < lit else ""}" style="--sc:{_SEG_COLORS[5 - i]}">{5 - i}</div>' for i in range(5))
    led = "red" if tier == "CRITICAL" else ("amber" if tier == "ELEVATED" else "")
    top = stats.top_signal
    if top is not None and top.rank >= 2:
        extra = f" &nbsp;|&nbsp; TTI <b>{top.tti_s:.1f}s</b>" if (top.tti_s is not None and top.state == "APPROACH") else ""
        zone = f" &nbsp;|&nbsp; {html.escape(top.zone_name)}" if top.zone_name else ""
        msg = f"<b>{top.sig}</b> &nbsp;|&nbsp; TRK-{top.track_id:03d} &nbsp;|&nbsp; {top.sector}{zone}{extra}"
    elif stats.lead_id is not None:
        parts = [f"LEAD <b>TRK-{stats.lead_id:03d}</b>", f"RISK <b>{stats.max_drone_risk:.0f}%</b>"]
        if stats.lead_inside:
            parts.append("<b>INSIDE PROTECTED ZONE</b>")
        elif stats.lead_breach_s is not None:
            parts.append(f"ZONE BREACH <b>T+{stats.lead_breach_s:.1f}s</b>")
        elif stats.lead_eta_s is not None:
            parts.append(f"ETA <b>{stats.lead_eta_s:.1f}s</b>")
        msg = " &nbsp;|&nbsp; ".join(parts)
    else:
        msg = f"PERIMETER CLEAR &nbsp;|&nbsp; {stats.birds_filtered_total} BIRD/CLUTTER TRACKS FILTERED"
    action = {"NOMINAL": "CONTINUE MONITORING", "ELEVATED": "PREPARE RESPONSE",
              "CRITICAL": "ESCALATE TO COMMAND"}[tier]
    return f"""
    <div class="defbanner {tier}" style="--c:{col}">
      <div class="db-id"><span class="led {led}"></span>
        <div><div class="db-k">THREAT POSTURE</div><div class="db-tier">{tier}</div></div></div>
      <div class="db-meter">{segs}</div>
      <div class="db-info"><div class="db-def">DEFCON {stats.defcon} &middot; {dname} &middot; {action}</div>{msg}</div>
    </div>"""
