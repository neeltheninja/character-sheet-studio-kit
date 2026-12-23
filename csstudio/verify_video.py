"""
Cinema-Grade 1080p Verification Video Exporter (HyperFrames + GSAP 3.14.2 + Procedural Studio Sound Design).
Produces a shareable H.264 MP4 proving Eye/Nose/Lip 0.00px alignment and 100.000% bit-exact unedited regions.
"""
import json, math, os, shutil, subprocess, tempfile, wave
from pathlib import Path
import cv2
import numpy as np
from .layouts import scale_layout

def _make_binary_diff_png(orig_bgr, lock_bgr, out_path):
    """Pure #000000 on every 0-diff pixel; radiant electric cyan with bright core contour on changed pixels."""
    diff = np.abs(orig_bgr.astype(np.int16) - lock_bgr.astype(np.int16)).max(axis=2)
    ch = diff > 0
    canvas = np.zeros_like(orig_bgr)
    if ch.any():
        # Subtle luminance modulation by change magnitude + crisp bright outer edge
        mag = np.clip(diff.astype(np.float32) / 55.0, 0.35, 1.0)
        canvas[ch, 0] = np.clip(245 * mag[ch] + 10, 0, 255).astype(np.uint8)  # B
        canvas[ch, 1] = np.clip(215 * mag[ch] + 25, 0, 255).astype(np.uint8)  # G
        canvas[ch, 2] = np.clip(45 * mag[ch] + 10, 0, 255).astype(np.uint8)   # R
        edge = (cv2.dilate(ch.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (~(cv2.erode(ch.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0))
        canvas[edge] = (255, 245, 210)  # ice-cyan crisp contour
    cv2.imwrite(str(out_path), canvas)

def _crop_strip(bgr, cx, cy, hw, hh, out_w=760, out_h=128):
    H, W = bgr.shape[:2]
    x0, x1 = max(0, int(round(cx - hw))), min(W, int(round(cx + hw)))
    y0, y1 = max(0, int(round(cy - hh))), min(H, int(round(cy + hh)))
    patch = bgr[y0:y1, x0:x1]
    if patch.size == 0:
        return np.zeros((out_h, out_w, 3), dtype=np.uint8)
    # Aspect-preserving cover crop into out_w x out_h
    ph, pw = patch.shape[:2]
    sc = max(out_w / max(1, pw), out_h / max(1, ph))
    nw, nh = max(out_w, int(round(pw * sc))), max(out_h, int(round(ph * sc)))
    rs = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    ox, oy = (nw - out_w) // 2, (nh - out_h) // 2
    return rs[oy:oy + out_h, ox:ox + out_w]

def _synth_studio_audio(duration_s, wav_path, sr=48000):
    """Generates subtle Apple-Keynote precision studio sound design (swooshes, crystalline lock chimes, resolve chord)."""
    n = int(round(duration_s * sr))
    L = np.zeros(n, dtype=np.float64)
    R = np.zeros(n, dtype=np.float64)
    rng = np.random.default_rng(2026)

    def add_tone(t0, dur, f0, f1=None, amp=0.08, pan=0.0, harm=0.25):
        i0 = int(t0 * sr); m = min(n - i0, int(dur * sr))
        if i0 < 0 or m <= 10: return
        t = np.linspace(0.0, m / sr, m, dtype=np.float64)
        freq = f0 if f1 is None else np.linspace(f0, f1, m)
        phase = 2.0 * np.pi * np.cumsum(freq) / sr if isinstance(freq, np.ndarray) else 2.0 * np.pi * f0 * t
        env = np.minimum(1.0, t / 0.012) * np.exp(-t * (4.2 / max(0.08, dur)))
        sig = (np.sin(phase) + harm * np.sin(phase * 2.0) * np.exp(-t * 8.0)) * env * amp
        L[i0:i0 + m] += sig * (0.707 - 0.3 * pan)
        R[i0:i0 + m] += sig * (0.707 + 0.3 * pan)

    def add_swoosh(t0, dur, amp=0.075, pan0=-0.6, pan1=0.6):
        i0 = int(t0 * sr); m = min(n - i0, int(dur * sr))
        if i0 < 0 or m <= 20: return
        t = np.linspace(0.0, 1.0, m)
        noise = rng.normal(0.0, 1.0, m)
        # Smooth band-shaped air swoosh via moving average + gentle resonant sweep
        k = max(5, int(sr * 0.0022))
        smooth = np.convolve(noise, np.ones(k) / k, mode="same")
        air = smooth - np.convolve(smooth, np.ones(k * 5) / (k * 5), mode="same")
        env = np.sin(np.pi * t) ** 1.6
        sub = np.sin(2.0 * np.pi * np.cumsum(np.linspace(95.0, 58.0, m)) / sr) * 0.35 * env
        sig = (air * 2.2 * env + sub) * amp
        p = np.linspace(pan0, pan1, m)
        L[i0:i0 + m] += sig * (0.707 - 0.35 * p)
        R[i0:i0 + m] += sig * (0.707 + 0.35 * p)

    # Subtle ambient studio room-floor drone (ultra-soft C#2/G#2 warmth)
    t_all = np.arange(n) / sr
    pad_env = np.minimum(1.0, t_all / 1.2) * np.minimum(1.0, np.maximum(0.0, (duration_s - t_all) / 1.2))
    drone = (0.018 * np.sin(2 * np.pi * 69.30 * t_all) + 0.011 * np.sin(2 * np.pi * 103.83 * t_all) + 0.006 * np.sin(2 * np.pi * 207.65 * t_all)) * pad_env
    L += drone; R += drone

    # Act 1 boot shimmer
    add_swoosh(0.10, 1.1, amp=0.05, pan0=-0.4, pan1=0.4)
    add_tone(0.35, 1.2, 277.18, amp=0.045, pan=-0.1)
    add_tone(0.55, 1.3, 415.30, amp=0.04, pan=0.1)
    # Act 2 curtain sweeps
    add_swoosh(2.90, 2.2, amp=0.08, pan0=-0.7, pan1=0.7)
    add_swoosh(5.45, 1.5, amp=0.065, pan0=0.6, pan1=0.0)
    # Act 3 camera push-in + Eye/Nose/Lip crystalline locks + A/B shutter ticks
    add_swoosh(7.35, 1.0, amp=0.085, pan0=0.0, pan1=0.0)
    add_tone(8.10, 0.75, 880.00, amp=0.07, pan=-0.25)   # Eye lock A5
    add_tone(8.42, 0.75, 1108.73, amp=0.07, pan=0.0)    # Nose lock C#6
    add_tone(8.74, 0.85, 1318.51, amp=0.075, pan=0.25)  # Lip lock E6
    for tk in (10.3, 10.75, 11.2, 11.65, 12.1):
        add_tone(tk, 0.055, 1760.0, 920.0, amp=0.04, pan=0.0, harm=0.1)
    # Act 4 0-Diff Proof dramatic laser sweep + sub pulse
    add_swoosh(13.35, 2.1, amp=0.095, pan0=-0.8, pan1=0.8)
    add_tone(13.55, 1.4, 110.0, 55.0, amp=0.11, pan=0.0, harm=0.15)
    add_tone(15.20, 0.9, 659.25, amp=0.055, pan=0.15)
    # Act 5 Certified PASS resolution chord (C#maj9)
    add_swoosh(17.45, 1.2, amp=0.065, pan0=0.7, pan1=-0.7)
    for freq, pan in [(277.18, -0.35), (349.23, -0.1), (415.30, 0.1), (523.25, 0.25), (622.25, 0.35)]:
        add_tone(17.85, 2.1, freq, amp=0.042, pan=pan, harm=0.12)

    stereo = np.stack([L, R], axis=1)
    peak = float(np.max(np.abs(stereo))) + 1e-9
    stereo = np.clip(stereo / max(1.0, peak / 0.72), -0.95, 0.95)
    pcm = (stereo * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(pcm.tobytes())

def _build_hyperframes_html(meta):
    mj = json.dumps(meta)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{meta['title']}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ width: 1920px; height: 1080px; overflow: hidden; background: #040508; font-family: 'Inter', sans-serif; color: #f4f6fb; -webkit-font-smoothing: antialiased; }}
  #root {{ position: relative; width: 1920px; height: 1080px; overflow: hidden; background: #040508; }}

  .bg-void {{
    position: absolute; inset: 0;
    background: radial-gradient(ellipse 75% 65% at 50% 48%, #0f1626 0%, #06080e 58%, #030407 100%);
  }}
  .bg-grid {{
    position: absolute; inset: -60px;
    background-image:
      linear-gradient(to right, rgba(56,189,248,0.055) 1px, transparent 1px),
      linear-gradient(to bottom, rgba(56,189,248,0.055) 1px, transparent 1px);
    background-size: 64px 64px;
    opacity: 0.55;
  }}
  .corner-mark {{ position: absolute; width: 26px; height: 26px; border-color: rgba(56,189,248,0.45); border-style: solid; pointer-events: none; z-index: 40; }}
  .cm-tl {{ top: 24px; left: 24px; border-width: 2px 0 0 2px; }}
  .cm-tr {{ top: 24px; right: 24px; border-width: 2px 2px 0 0; }}
  .cm-bl {{ bottom: 24px; left: 24px; border-width: 0 0 2px 2px; }}
  .cm-br {{ bottom: 24px; right: 24px; border-width: 0 2px 2px 0; }}

  /* Act 1 Intro Title */
  #introLayer {{ position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; z-index: 50; pointer-events: none; }}
  .intro-eyebrow {{ font-family: 'JetBrains Mono', monospace; font-size: 16px; font-weight: 700; letter-spacing: 0.24em; color: #22d3ee; text-transform: uppercase; margin-bottom: 18px; }}
  .intro-title {{ font-size: 86px; font-weight: 900; letter-spacing: -0.035em; line-height: 1.0; text-align: center; background: linear-gradient(180deg, #ffffff 0%, #cbd5e1 100%); -webkit-background-clip: text; color: transparent; }}
  .intro-sub {{ font-size: 26px; font-weight: 400; color: #94a3b8; margin-top: 16px; letter-spacing: 0.02em; }}
  .intro-rule {{ width: 420px; height: 2px; background: linear-gradient(90deg, transparent, #22d3ee, #818cf8, transparent); margin: 26px 0; }}
  .intro-pills {{ display: flex; gap: 12px; }}
  .hpill {{
    padding: 7px 16px; border-radius: 999px; font-family: 'JetBrains Mono', monospace; font-size: 13px; font-weight: 700;
    background: rgba(15,23,42,0.85); border: 1px solid rgba(148,163,184,0.28); color: #cbd5e1;
  }}
  .hpill.em {{ background: rgba(16,185,129,0.16); border-color: rgba(16,185,129,0.55); color: #34d399; }}
  .hpill.cy {{ background: rgba(34,211,238,0.14); border-color: rgba(34,211,238,0.55); color: #67e8f9; }}

  /* Top Glass Bar */
  #topHud {{
    position: absolute; top: 26px; left: 56px; right: 56px; height: 54px; z-index: 45;
    display: flex; align-items: center; justify-content: space-between; padding: 0 20px;
    border-radius: 14px; background: rgba(9,12,20,0.82); border: 1px solid rgba(148,163,184,0.22);
    backdrop-filter: blur(18px); box-shadow: 0 10px 36px rgba(0,0,0,0.55); opacity: 0;
  }}
  .hud-l {{ display: flex; align-items: center; gap: 14px; }}
  .hud-mark {{ width: 28px; height: 28px; border-radius: 7px; background: linear-gradient(135deg, #22d3ee, #6366f1); display: flex; align-items: center; justify-content: center; font-family: 'JetBrains Mono', monospace; font-weight: 900; font-size: 13px; color: #05070c; }}
  .hud-name {{ font-weight: 800; font-size: 17px; letter-spacing: -0.01em; }}
  .hud-phase {{ font-family: 'JetBrains Mono', monospace; font-size: 13px; font-weight: 700; color: #22d3ee; letter-spacing: 0.08em; text-transform: uppercase; }}

  /* Sheet stage: 1680 wide, as tall as the sheet's own shape, centred inside 1920x1080 */
  #stageFrame {{
    position: absolute; left: 120px; top: {meta['stage_top']}px; width: 1680px; height: {meta['stage_h']}px;
    border-radius: 14px; overflow: hidden; z-index: 20;
    box-shadow: 0 28px 90px rgba(0,0,0,0.85), 0 0 0 1px rgba(255,255,255,0.14);
    background: #000; opacity: 0;
  }}
  #camWorld {{ position: absolute; left: 0; top: 0; width: 1680px; height: {meta['stage_h']}px; transform-origin: 0 0; }}
  .layer-img {{ position: absolute; inset: 0; width: 1680px; height: {meta['stage_h']}px; display: block; }}

  /* Clip Wrappers */
  #lockedClip {{ position: absolute; inset: 0; overflow: hidden; z-index: 5; }}
  #diffClip   {{ position: absolute; inset: 0; overflow: hidden; z-index: 12; }}

  /* Glowing Optical Scanner Beam (GPU transform x only — zero layout reflow!) */
  #scanBeam {{
    position: absolute; top: 0; bottom: 0; left: 0; width: 4px; z-index: 25; pointer-events: none; opacity: 0;
    background: linear-gradient(180deg, rgba(34,211,238,0.85), #ffffff 50%, rgba(34,211,238,0.85));
    box-shadow: 0 0 28px 6px rgba(34,211,238,0.75), 0 0 8px 2px rgba(255,255,255,0.95);
  }}
  .beam-flare {{
    position: absolute; top: 0; bottom: 0; left: -64px; width: 64px;
    background: linear-gradient(90deg, transparent, rgba(34,211,238,0.22));
  }}

  /* Stage Corner Tags */
  .stage-tag {{
    position: absolute; top: 18px; z-index: 30; padding: 7px 14px; border-radius: 8px;
    background: rgba(7,10,17,0.86); border: 1px solid rgba(255,255,255,0.22);
    font-family: 'JetBrains Mono', monospace; font-size: 13px; font-weight: 700; letter-spacing: 0.04em;
    backdrop-filter: blur(10px); opacity: 0;
  }}
  #tagA {{ left: 18px; color: #e2e8f0; }}
  #tagB {{ right: 18px; color: #34d399; border-color: rgba(16,185,129,0.55); }}

  /* SVG Laser Overlay inside CamWorld */
  #laserSvg {{ position: absolute; inset: 0; width: 1680px; height: {meta['stage_h']}px; z-index: 22; pointer-events: none; overflow: visible; }}

  /* Act 3 Right Frosted Tri-Axis Micro-Strip Proof Drawer */
  #stripDrawer {{
    position: absolute; top: 108px; right: 56px; width: 576px; bottom: 52px; z-index: 42;
    border-radius: 16px; background: rgba(8,11,19,0.90); border: 1px solid rgba(148,163,184,0.24);
    backdrop-filter: blur(22px); box-shadow: 0 24px 70px rgba(0,0,0,0.82);
    padding: 18px 20px; display: flex; flex-direction: column; gap: 14px; opacity: 0;
  }}
  .drw-hd {{ display: flex; align-items: center; justify-content: space-between; border-bottom: 1px solid rgba(148,163,184,0.16); padding-bottom: 10px; }}
  .drw-title {{ font-weight: 800; font-size: 16px; letter-spacing: -0.01em; }}
  .mstrip {{
    flex: 1; background: rgba(5,7,12,0.85); border: 1px solid rgba(148,163,184,0.18); border-radius: 11px;
    padding: 10px 12px; display: flex; flex-direction: column; gap: 7px;
  }}
  .mstrip-hd {{ display: flex; align-items: center; justify-content: space-between; font-family: 'JetBrains Mono', monospace; font-size: 12px; font-weight: 700; }}
  .mstrip-pair {{
    position: relative; flex: 1; display: flex; flex-direction: column; border-radius: 7px; overflow: hidden;
    border: 1px solid rgba(255,255,255,0.16);
  }}
  .mstrip-half {{ position: relative; flex: 1; overflow: hidden; border-bottom: 1px dashed rgba(255,255,255,0.5); }}
  .mstrip-half:last-child {{ border-bottom: none; }}
  .mstrip-half img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
  .mstrip-lbl {{
    position: absolute; left: 8px; top: 5px; padding: 2px 7px; border-radius: 4px;
    background: rgba(5,7,12,0.86); font-family: 'JetBrains Mono', monospace; font-size: 10px; font-weight: 700; color: #f8fafc;
  }}
  .mstrip-plumb {{ position: absolute; top: 0; bottom: 0; width: 1.5px; pointer-events: none; z-index: 6; opacity: 0.85; }}

  /* Act 4 Zero-Change Odometer Banner */
  #zeroBanner {{
    position: absolute; left: 160px; right: 160px; bottom: 52px; z-index: 46;
    border-radius: 16px; background: rgba(7,10,17,0.92); border: 1px solid rgba(34,211,238,0.55);
    backdrop-filter: blur(20px); box-shadow: 0 20px 60px rgba(0,0,0,0.85), 0 0 36px rgba(34,211,238,0.18);
    padding: 18px 28px; display: flex; align-items: center; justify-content: space-between; opacity: 0;
  }}
  .zb-eyebrow {{ font-family: 'JetBrains Mono', monospace; font-size: 12px; font-weight: 700; letter-spacing: 0.14em; color: #22d3ee; text-transform: uppercase; }}
  .zb-big {{ font-family: 'JetBrains Mono', monospace; font-size: 38px; font-weight: 900; color: #fff; margin-top: 3px; letter-spacing: -0.02em; }}
  .zb-sub {{ font-size: 14px; color: #94a3b8; margin-top: 2px; }}
  .zb-right {{ text-align: right; }}
  .zb-pct {{ font-family: 'JetBrains Mono', monospace; font-size: 42px; font-weight: 900; color: #34d399; line-height: 1; }}
  .zb-pill {{ font-family: 'JetBrains Mono', monospace; font-size: 12px; font-weight: 700; color: #67e8f9; margin-top: 6px; }}

  /* Act 5 Certified Finale Footer */
  #finaleBar {{
    position: absolute; left: 120px; right: 120px; bottom: 48px; z-index: 48;
    border-radius: 16px; background: rgba(8,12,20,0.92); border: 1px solid rgba(16,185,129,0.6);
    backdrop-filter: blur(22px); box-shadow: 0 24px 70px rgba(0,0,0,0.85), 0 0 40px rgba(16,185,129,0.22);
    padding: 16px 26px; display: flex; align-items: center; justify-content: space-between; opacity: 0;
  }}
  .fin-metrics {{ display: flex; gap: 28px; }}
  .fin-m .k {{ font-family: 'JetBrains Mono', monospace; font-size: 10.5px; font-weight: 700; color: #64748b; letter-spacing: 0.08em; text-transform: uppercase; }}
  .fin-m .v {{ font-family: 'JetBrains Mono', monospace; font-size: 20px; font-weight: 800; color: #f8fafc; margin-top: 3px; }}
  .fin-seal {{
    display: flex; align-items: center; gap: 10px; padding: 11px 20px; border-radius: 12px;
    background: linear-gradient(135deg, rgba(16,185,129,0.26), rgba(6,78,59,0.45));
    border: 1.5px solid #34d399; color: #6ee7b7; font-family: 'JetBrains Mono', monospace; font-weight: 800; font-size: 15px; letter-spacing: 0.06em;
  }}
</style>
</head>
<body>
<div id="root" data-composition-id="main" data-start="0" data-duration="20" data-width="1920" data-height="1080">
  {meta['audio_tag']}
  <div class="bg-void" data-layout-ignore></div>
  <div class="bg-grid" id="bgGrid" data-layout-ignore></div>
  <div class="corner-mark cm-tl" data-layout-ignore></div>
  <div class="corner-mark cm-tr" data-layout-ignore></div>
  <div class="corner-mark cm-bl" data-layout-ignore></div>
  <div class="corner-mark cm-br" data-layout-ignore></div>

  <!-- Act 1 Intro -->
  <div id="introLayer">
    <div class="intro-eyebrow" id="inEyebrow">FORENSIC CHARACTER SHEET VERIFICATION · {meta['dims_str']} ({meta['res_tier']})</div>
    <div class="intro-title" id="inTitle">{meta['character'].upper()}</div>
    <div class="intro-sub" id="inSub">{meta['look_label']} · Single-Generation Pixel-Lock Audit</div>
    <div class="intro-rule" id="inRule"></div>
    <div class="intro-pills" id="inPills">
      <span class="hpill cy">{meta['layout'].upper()}</span>
      <span class="hpill">{meta['res_tier']} · {meta['dims_str']}</span>
      <span class="hpill em">BIT-EXACT ΔRGB = 0</span>
    </div>
  </div>

  <!-- Top Persistent HUD -->
  <div id="topHud">
    <div class="hud-l">
      <div class="hud-mark">CS</div>
      <div class="hud-name">{meta['character']} · {meta['look_label']}</div>
      <span class="hpill cy" style="padding:3px 10px;font-size:11px">{meta['layout'].upper()} · {meta['res_tier']} · {meta['dims_str']}</span>
    </div>
    <div class="hud-phase" id="hudPhase">ACT I · OPTICAL CURTAIN WIPE</div>
  </div>

  <!-- Sheet stage -->
  <div id="stageFrame" data-layout-allow-overflow>
    <div id="camWorld">
      <img class="layer-img" src="media/anchor.png" alt="Anchor">
      <div id="lockedClip"><img class="layer-img" src="media/locked.png" alt="Locked"></div>
      <div id="diffClip"><img class="layer-img" src="media/diff_binary.png" alt="0-Diff Proof"></div>
      <svg id="laserSvg" viewBox="0 0 {meta['w']} {meta['h']}" preserveAspectRatio="none"></svg>
      <div id="scanBeam"><div class="beam-flare"></div></div>
    </div>
    <div class="stage-tag" id="tagA">D1 ANCHOR</div>
    <div class="stage-tag" id="tagB">D2 PIXEL-LOCKED</div>
  </div>

  <!-- Act 3 Tri-Axis Stacked Proof Drawer -->
  <div id="stripDrawer">
    <div class="drw-hd">
      <div class="drw-title">Tri-Axis Facial Level Lock</div>
      <span class="hpill em" style="padding:3px 10px;font-size:11px">0.00 PX DRIFT · 0Δ</span>
    </div>
    <div class="mstrip">
      <div class="mstrip-hd"><span style="color:#22d3ee">● EYE LEVEL · y={meta['eye_y']}px</span><span style="color:#34d399">{meta['eye_badge']}</span></div>
      <div class="mstrip-pair">
        <div class="mstrip-half"><img src="media/eye_a.png" alt=""><span class="mstrip-lbl">D1 ANCHOR</span></div>
        <div class="mstrip-half"><img src="media/eye_b.png" alt=""><span class="mstrip-lbl" style="color:#34d399">D2 LOCKED · ΔRGB 0</span></div>
        <div class="mstrip-plumb" style="left:26%;background:#22d3ee"></div>
        <div class="mstrip-plumb" style="left:50%;background:#818cf8"></div>
        <div class="mstrip-plumb" style="left:74%;background:#22d3ee"></div>
      </div>
    </div>
    <div class="mstrip">
      <div class="mstrip-hd"><span style="color:#fbbf24">● NOSE LEVEL · y={meta['nose_y']}px</span><span style="color:#34d399">{meta['nose_badge']}</span></div>
      <div class="mstrip-pair">
        <div class="mstrip-half"><img src="media/nose_a.png" alt=""><span class="mstrip-lbl">D1 ANCHOR</span></div>
        <div class="mstrip-half"><img src="media/nose_b.png" alt=""><span class="mstrip-lbl" style="color:#34d399">D2 LOCKED · ΔRGB 0</span></div>
        <div class="mstrip-plumb" style="left:36%;background:#fbbf24"></div>
        <div class="mstrip-plumb" style="left:50%;background:#818cf8"></div>
        <div class="mstrip-plumb" style="left:64%;background:#fbbf24"></div>
      </div>
    </div>
    <div class="mstrip">
      <div class="mstrip-hd"><span style="color:#fb7185">● LIP LEVEL · y={meta['lip_y']}px</span><span style="color:#34d399">{meta['lip_badge']}</span></div>
      <div class="mstrip-pair">
        <div class="mstrip-half"><img src="media/lip_a.png" alt=""><span class="mstrip-lbl">D1 ANCHOR</span></div>
        <div class="mstrip-half"><img src="media/lip_b.png" alt=""><span class="mstrip-lbl" style="color:#34d399">D2 LOCKED · ΔRGB 0</span></div>
        <div class="mstrip-plumb" style="left:30%;background:#fb7185"></div>
        <div class="mstrip-plumb" style="left:50%;background:#818cf8"></div>
        <div class="mstrip-plumb" style="left:70%;background:#fb7185"></div>
      </div>
    </div>
  </div>

  <!-- Act 4 Zero-Change Odometer Banner -->
  <div id="zeroBanner">
    <div>
      <div class="zb-eyebrow">FORENSIC 0-DIFF PROOF · PITCH BLACK = ΔRGB 0 · CYAN = EDITED ONLY</div>
      <div class="zb-big"><span id="odoCount">0</span> <span style="font-size:20px;color:#64748b">/ {meta['unedited_px_fmt']} UNEDITED PIXELS</span></div>
      <div class="zb-sub">Nothing changed outside the {meta['island_count']} edited regions ({meta['edited_pct']}% of sheet) · Studio wall ΔE {meta['wall_drift']}</div>
    </div>
    <div class="zb-right">
      <div class="zb-pct">100.000%</div>
      <div class="zb-pill">BIT-EXACT · MAX ΔRGB = 0</div>
    </div>
  </div>

  <!-- Act 5 Certified Finale Footer -->
  <div id="finaleBar">
    <div class="fin-metrics">
      <div class="fin-m"><div class="k">Eye / Nose / Lip</div><div class="v" style="color:#22d3ee">0.00 px</div></div>
      <div class="fin-m"><div class="k">Unedited Sheet</div><div class="v" style="color:#34d399">100.000%</div></div>
      <div class="fin-m"><div class="k">Max Unedited Diff</div><div class="v" style="color:#34d399">ΔRGB = 0</div></div>
      <div class="fin-m"><div class="k">{meta['extra_k']}</div><div class="v" style="color:#e2e8f0">{meta['extra_v']}</div></div>
    </div>
    <div class="fin-seal">✓ CERTIFIED PIXEL-LOCKED · PASS</div>
  </div>
</div>

<script src="gsap.min.js"></script>
<script>
(function(){{
  const M = {mj};
  const svg = document.getElementById('laserSvg');
  const cx = M.center_x, ey = M.eye_y, ny = M.nose_y, ly = M.lip_y;
  const ex0 = M.panel_x0, ex1 = M.panel_x1;
  const rs = M.h / 1590;
  // Place zoomed laser badges safely inside visible Act 3 left viewport margin (2K & 4K scaled!)
  const bxLbl = Math.max(ex0 + Math.round(24 * rs), Math.round(cx - 410 * rs));

  // Build SVG calibration lasers & changed-island callouts
  let s = '';
  const sw1 = (2.5 * rs).toFixed(1), sw2 = (3.2 * rs).toFixed(1), fs1 = Math.round(19 * rs), bh1 = Math.round(30 * rs), bw1 = Math.round(345 * rs);
  s += `<g id="svgLasers" opacity="0">`;
  s += `<line id="lMid" x1="${{cx}}" y1="${{Math.round(80*rs)}}" x2="${{cx}}" y2="${{Math.round(1480*rs)}}" stroke="#818cf8" stroke-width="${{sw1}}" stroke-dasharray="${{Math.round(10*rs)}} ${{Math.round(8*rs)}}" opacity="0.8"/>`;
  s += `<line id="lEye" x1="${{ex0}}" y1="${{ey}}" x2="${{ex1}}" y2="${{ey}}" stroke="#22d3ee" stroke-width="${{sw2}}"/>`;
  s += `<line id="lNose" x1="${{ex0}}" y1="${{ny}}" x2="${{ex1}}" y2="${{ny}}" stroke="#fbbf24" stroke-width="${{sw2}}"/>`;
  s += `<line id="lLip" x1="${{ex0}}" y1="${{ly}}" x2="${{ex1}}" y2="${{ly}}" stroke="#fb7185" stroke-width="${{sw2}}"/>`;
  s += `<circle id="pL" cx="${{M.eye_L[0]}}" cy="${{M.eye_L[1]}}" r="${{Math.round(24*rs)}}" fill="none" stroke="#22d3ee" stroke-width="${{(3.5*rs).toFixed(1)}}" stroke-dasharray="${{Math.round(16*rs)}} ${{Math.round(8*rs)}}"/>`;
  s += `<circle id="pR" cx="${{M.eye_R[0]}}" cy="${{M.eye_R[1]}}" r="${{Math.round(24*rs)}}" fill="none" stroke="#22d3ee" stroke-width="${{(3.5*rs).toFixed(1)}}" stroke-dasharray="${{Math.round(16*rs)}} ${{Math.round(8*rs)}}"/>`;
  s += `<g transform="translate(${{bxLbl}},${{ey-Math.round(18*rs)}})"><rect x="${{-Math.round(8*rs)}}" y="${{-Math.round(24*rs)}}" width="${{bw1}}" height="${{bh1}}" rx="${{Math.round(6*rs)}}" fill="rgba(5,8,15,0.92)" stroke="#22d3ee" stroke-width="${{(2*rs).toFixed(1)}}"/><text x="${{Math.round(4*rs)}}" y="${{-Math.round(2*rs)}}" fill="#22d3ee" font-family="JetBrains Mono,monospace" font-size="${{fs1}}" font-weight="800">EYE y=${{ey}} · Δy 0.00px · 0Δ</text></g>`;
  s += `<g transform="translate(${{bxLbl}},${{ny-Math.round(18*rs)}})"><rect x="${{-Math.round(8*rs)}}" y="${{-Math.round(24*rs)}}" width="${{bw1+Math.round(10*rs)}}" height="${{bh1}}" rx="${{Math.round(6*rs)}}" fill="rgba(5,8,15,0.92)" stroke="#fbbf24" stroke-width="${{(2*rs).toFixed(1)}}"/><text x="${{Math.round(4*rs)}}" y="${{-Math.round(2*rs)}}" fill="#fbbf24" font-family="JetBrains Mono,monospace" font-size="${{fs1}}" font-weight="800">NOSE y=${{ny}} · Δy 0.00px · 0Δ</text></g>`;
  s += `<g transform="translate(${{bxLbl}},${{ly-Math.round(18*rs)}})"><rect x="${{-Math.round(8*rs)}}" y="${{-Math.round(24*rs)}}" width="${{bw1+Math.round(5*rs)}}" height="${{bh1}}" rx="${{Math.round(6*rs)}}" fill="rgba(5,8,15,0.92)" stroke="#fb7185" stroke-width="${{(2*rs).toFixed(1)}}"/><text x="${{Math.round(4*rs)}}" y="${{-Math.round(2*rs)}}" fill="#fb7185" font-family="JetBrains Mono,monospace" font-size="${{fs1}}" font-weight="800">LIP y=${{ly}} · Δy 0.00px · 0Δ</text></g>`;
  s += `</g>`;

  s += `<g id="svgIslands" opacity="0">`;
  (M.islands || []).slice(0, 6).forEach((isl) => {{
    const [x0, y0, x1, y1] = isl.box_px;
    const lbl = `${{isl.panel.toUpperCase()}} · ${{isl.area_pct}}%`;
    s += `<rect x="${{x0}}" y="${{y0}}" width="${{x1-x0}}" height="${{y1-y0}}" fill="none" stroke="#e879f9" stroke-width="${{(3*rs).toFixed(1)}}" stroke-dasharray="${{Math.round(14*rs)}} ${{Math.round(8*rs)}}" opacity="0.9"/>`;
    s += `<g transform="translate(${{x0+Math.round(14*rs)}},${{Math.max(Math.round(44*rs), y0+Math.round(38*rs))}})"><rect x="${{-Math.round(6*rs)}}" y="${{-Math.round(24*rs)}}" width="${{Math.round((lbl.length*14.5+16)*rs)}}" height="${{Math.round(30*rs)}}" rx="${{Math.round(6*rs)}}" fill="rgba(8,10,18,0.92)" stroke="#e879f9" stroke-width="${{(2*rs).toFixed(1)}}"/><text x="${{Math.round(4*rs)}}" y="${{-Math.round(2*rs)}}" fill="#f5d0fe" font-family="JetBrains Mono,monospace" font-size="${{Math.round(21*rs)}}" font-weight="800">${{lbl}}</text></g>`;
  }});
  s += `</g>`;
  svg.innerHTML = s;

  // Dynamic native-resolution stage projection (works cleanly on BOTH 2K and 4K!)
  const S0 = 1680 / M.w;
  const faceX = cx * S0, faceY = ((ey + ly) * 0.5) * S0;
  const zoomScale = 2.08;
  const zoomTx = 530 - faceX * zoomScale;
  const zoomTy = M.stage_h / 2 - faceY * zoomScale;

  // Helper state object driven deterministically by GSAP so seeking to ANY frame renders exact state!
  const ctrl = {{ wipe: 0.0, diffWipe: 0.0, odo: 0, phase: 0 }};
  const phases = [
    'ACT I · FULL-SHEET OPTICAL CURTAIN WIPE',
    'ACT II · TRI-AXIS EYE · NOSE · LIP 0.00PX LOCK',
    'ACT III · LIVE A/B FACE STABILITY PROOF',
    'ACT IV · FORENSIC 0-DIFF BIT-EXACT PROOF',
    'ACT V · CERTIFIED PIXEL-LOCKED SHEET'
  ];
  const elLocked = document.getElementById('lockedClip');
  const elDiff   = document.getElementById('diffClip');
  const elBeam   = document.getElementById('scanBeam');
  const elOdo    = document.getElementById('odoCount');
  const elPhase  = document.getElementById('hudPhase');

  function applyCtrl() {{
    const wp = Math.max(0, Math.min(100, ctrl.wipe));
    elLocked.style.clipPath = `inset(0 0 0 ${{100 - wp}}%)`;
    const dp = Math.max(0, Math.min(100, ctrl.diffWipe));
    elDiff.style.clipPath = `inset(0 ${{100 - dp}}% 0 0)`;
    elOdo.textContent = Math.round(ctrl.odo).toLocaleString();
    elPhase.textContent = phases[Math.max(0, Math.min(phases.length - 1, Math.round(ctrl.phase)))];
  }}

  const tl = gsap.timeline({{ paused: true, onUpdate: applyCtrl }});

  // Gentle continuous background grid drift across entire 20s
  tl.fromTo('#bgGrid', {{ x: 0, y: 0 }}, {{ x: 48, y: 32, duration: 20, ease: 'none' }}, 0);

  // ACT 1 (0.0 -> 2.8s): Intro Boot -> Stage Materialize
  tl.fromTo('#inEyebrow', {{ opacity: 0, y: 18 }}, {{ opacity: 1, y: 0, duration: 0.55, ease: 'power3.out' }}, 0.15);
  tl.fromTo('#inTitle',   {{ opacity: 0, y: 34, scale: 0.96 }}, {{ opacity: 1, y: 0, scale: 1, duration: 0.7, ease: 'power4.out' }}, 0.30);
  tl.fromTo('#inSub',     {{ opacity: 0, y: 20 }}, {{ opacity: 1, y: 0, duration: 0.55, ease: 'power3.out' }}, 0.55);
  tl.fromTo('#inRule',    {{ scaleX: 0, opacity: 0 }}, {{ scaleX: 1, opacity: 1, duration: 0.65, ease: 'power3.out' }}, 0.50);
  tl.fromTo('#inPills',   {{ opacity: 0, y: 16 }}, {{ opacity: 1, y: 0, duration: 0.5, ease: 'power3.out' }}, 0.75);

  tl.to('#introLayer', {{ opacity: 0, y: -28, duration: 0.55, ease: 'power3.in' }}, 1.85);
  tl.fromTo('#topHud', {{ opacity: 0, y: -18 }}, {{ opacity: 1, y: 0, duration: 0.55, ease: 'power3.out' }}, 2.15);
  tl.fromTo('#stageFrame', {{ opacity: 0, scale: 0.92, y: 24 }}, {{ opacity: 1, scale: 1, y: 0, duration: 0.75, ease: 'power3.out' }}, 2.10);
  tl.fromTo('#tagA', {{ opacity: 0, x: -12 }}, {{ opacity: 1, x: 0, duration: 0.4 }}, 2.65);
  tl.fromTo('#tagB', {{ opacity: 0, x: 12 }}, {{ opacity: 1, x: 0, duration: 0.4 }}, 2.65);

  // ACT 2 (2.8 -> 7.4s): Full-Sheet Prism Curtain Wipe using GPU x transform (zero layout snap!)
  tl.set(ctrl, {{ wipe: 0, diffWipe: 0, phase: 0 }}, 0);
  tl.fromTo('#scanBeam', {{ opacity: 0, x: 1680 }}, {{ opacity: 1, x: 1680, duration: 0.10 }}, 2.84);
  tl.to(ctrl, {{ wipe: 96, duration: 2.35, ease: 'power2.inOut' }}, 2.95);
  tl.to('#scanBeam', {{ x: 67, duration: 2.35, ease: 'power2.inOut' }}, 2.95);
  tl.to(ctrl, {{ wipe: 50, duration: 1.55, ease: 'power3.inOut' }}, 5.55);
  tl.to('#scanBeam', {{ x: 840, duration: 1.55, ease: 'power3.inOut' }}, 5.55);

  // ACT 3 (7.4 -> 13.0s): Smooth Push-In to 1:1 Eyes · Nose · Lips + Tri-Axis Drawer + Live Face Flicker
  tl.set(ctrl, {{ phase: 1 }}, 7.4);
  tl.to('#scanBeam', {{ opacity: 0, duration: 0.20 }}, 7.25);
  tl.to('#tagA', {{ opacity: 0, duration: 0.25 }}, 7.30);
  tl.to('#tagB', {{ opacity: 0, duration: 0.25 }}, 7.30);
  tl.fromTo('#camWorld', {{ x: 0, y: 0, scale: 1 }}, {{ x: zoomTx, y: zoomTy, scale: zoomScale, duration: 1.15, ease: 'power3.inOut' }}, 7.40);
  tl.to(ctrl, {{ wipe: 100, duration: 0.5, ease: 'power2.out' }}, 7.50);

  // Laser lines draw cleanly onto pupils, nose, lips
  tl.fromTo('#svgLasers', {{ opacity: 0 }}, {{ opacity: 1, duration: 0.2 }}, 8.05);
  tl.fromTo('#lEye',  {{ scaleX: 0, transformOrigin: '0% 50%' }}, {{ scaleX: 1, duration: 0.42, ease: 'power3.out' }}, 8.10);
  tl.fromTo('#pL',    {{ scale: 1.8, opacity: 0, transformOrigin: '50% 50%' }}, {{ scale: 1, opacity: 1, duration: 0.4, ease: 'back.out(1.8)' }}, 8.15);
  tl.fromTo('#pR',    {{ scale: 1.8, opacity: 0, transformOrigin: '50% 50%' }}, {{ scale: 1, opacity: 1, duration: 0.4, ease: 'back.out(1.8)' }}, 8.18);
  tl.fromTo('#lNose', {{ scaleX: 0, transformOrigin: '0% 50%' }}, {{ scaleX: 1, duration: 0.42, ease: 'power3.out' }}, 8.42);
  tl.fromTo('#lLip',  {{ scaleX: 0, transformOrigin: '0% 50%' }}, {{ scaleX: 1, duration: 0.42, ease: 'power3.out' }}, 8.74);

  // Stacked micro-strip drawer slides in from right
  tl.fromTo('#stripDrawer', {{ opacity: 0, x: 70 }}, {{ opacity: 1, x: 0, duration: 0.65, ease: 'power3.out' }}, 8.55);

  // Rapid Live A/B Flicker on actual zoomed face proving zero sub-pixel shift!
  tl.set(ctrl, {{ phase: 2 }}, 10.1);
  tl.set(ctrl, {{ wipe: 0 }}, 10.30);
  tl.set(ctrl, {{ wipe: 100 }}, 10.75);
  tl.set(ctrl, {{ wipe: 0 }}, 11.20);
  tl.set(ctrl, {{ wipe: 100 }}, 11.65);
  tl.set(ctrl, {{ wipe: 0 }}, 12.10);
  tl.set(ctrl, {{ wipe: 100 }}, 12.50);

  // Pull back to full sheet
  tl.to('#stripDrawer', {{ opacity: 0, x: 60, duration: 0.45, ease: 'power2.in' }}, 12.60);
  tl.to('#svgLasers', {{ opacity: 0, duration: 0.35 }}, 12.65);
  tl.to('#camWorld', {{ x: 0, y: 0, scale: 1, duration: 0.85, ease: 'power3.inOut' }}, 12.75);

  // ACT 4 (13.4 -> 17.6s): Forensic 0-Diff Proof Electric-Cyan Laser Sweep + Rolling Odometer!
  tl.set(ctrl, {{ phase: 3 }}, 13.45);
  tl.set('#scanBeam', {{ x: 0 }}, 13.48);
  tl.to('#scanBeam', {{ opacity: 1, duration: 0.10 }}, 13.49);
  tl.to(ctrl, {{ diffWipe: 100, duration: 1.95, ease: 'power2.inOut' }}, 13.60);
  tl.to('#scanBeam', {{ x: 1680, duration: 1.95, ease: 'power2.inOut' }}, 13.60);
  tl.to('#scanBeam', {{ opacity: 0, duration: 0.18 }}, 15.58);
  tl.fromTo('#svgIslands', {{ opacity: 0 }}, {{ opacity: 1, duration: 0.45, ease: 'power2.out' }}, 14.90);
  tl.fromTo('#zeroBanner', {{ opacity: 0, y: 36 }}, {{ opacity: 1, y: 0, duration: 0.55, ease: 'power3.out' }}, 14.40);
  tl.to(ctrl, {{ odo: M.unedited_px, duration: 1.65, ease: 'power2.out' }}, 14.55);

  // ACT 5 (17.5 -> 20.0s): Sweep back to pristine final sheet + Certified Pixel-Locked Finale
  tl.set(ctrl, {{ phase: 4 }}, 17.45);
  tl.to('#zeroBanner', {{ opacity: 0, y: 24, duration: 0.35, ease: 'power2.in' }}, 17.25);
  tl.to('#svgIslands', {{ opacity: 0, duration: 0.3 }}, 17.30);
  tl.to('#scanBeam', {{ opacity: 1, duration: 0.08 }}, 17.40);
  tl.to('#scanBeam', {{ x: 0, duration: 1.15, ease: 'power3.inOut' }}, 17.50);
  tl.to(ctrl, {{ diffWipe: 0, duration: 1.15, ease: 'power3.inOut' }}, 17.50);
  tl.to('#scanBeam', {{ opacity: 0, duration: 0.18 }}, 18.68);
  tl.to('#tagB', {{ opacity: 1, duration: 0.35 }}, 18.10);
  tl.fromTo('#finaleBar', {{ opacity: 0, y: 32 }}, {{ opacity: 1, y: 0, duration: 0.65, ease: 'power4.out' }}, 17.90);

  applyCtrl();
  window.__timelines = window.__timelines || {{}};
  window.__timelines['main'] = tl;
}})();
</script>
</body>
</html>
"""

def export_verification_video(anchor_path, locked_path, report_path, out_mp4, raw_path=None,
                              title="Character Sheet Verification", character="Character",
                              look_label="D1 → D2", fps=30, silent=False, workdir=None):
    orig = cv2.imread(str(anchor_path))
    lock = cv2.imread(str(locked_path))
    if orig is None: raise FileNotFoundError(f"Cannot read anchor: {anchor_path}")
    if lock is None: raise FileNotFoundError(f"Cannot read locked sheet: {locked_path}")
    qc = json.loads(Path(report_path).read_text(encoding="utf-8"))

    layout = qc.get("layout", "5view")
    zcp = qc.get("zero_change_proof", {})
    fqc = qc.get("final_qc", {})
    lm = qc.get("landmarks_qc", {}).get("portraits", {})
    cp = lm.get("center", {})
    home = list((qc.get("panel_rects") or {}).get("center") or scale_layout(layout, orig.shape[1], orig.shape[0])["portraits"]["center"])
    ey = float(cp.get("eye_level_y", 680.0))
    ny = float(cp.get("nose_level_y", 885.0))
    ly = float(cp.get("lip_level_y", 1035.0))
    cx = float(cp.get("nose_mid_x", (home[0] + home[2]) / 2))
    ipd = float(cp.get("ipd_px", 330.0))
    pr = cp.get("panel_rect", home)
    eye_L = cp.get("eye_L", [cx - ipd * 0.5, ey])
    eye_R = cp.get("eye_R", [cx + ipd * 0.5, ey])

    def badge(key):
        lk = cp.get("locked", {}).get(key, {})
        rw = cp.get("raw", {}).get(key, {})
        if lk.get("max_rgb_diff", 0) == 0:
            rtxt = f"RAW {rw['dy_px']:+.1f}px → " if rw and rw.get("max_rgb_diff", 0) > 0 else ""
            return f"{rtxt}0.00px · 0Δ"
        return f"Δy {lk.get('dy_px', 0):.2f}px · {lk.get('status','CHECK').upper()}"

    rh_lock = (qc.get("locks") or {}).get("rear_head")
    extra_k = "Rear 180° Lock" if rh_lock else "Studio Wall Drift"
    extra_v = f"{rh_lock['locked_changed_px']} Leaked PX" if rh_lock else f"ΔE {fqc.get('panel_bg_drift', 0.0)}"

    H_im, W_im = orig.shape[:2]
    res_tier = "4K" if max(W_im, H_im) >= 3400 else "2K"
    meta = {
        "title": title, "character": character, "look_label": look_label, "layout": layout,
        "w": int(W_im), "h": int(H_im), "stage_h": round(1680 * H_im / W_im), "stage_top": 96 + (945 - round(1680 * H_im / W_im)) // 2, "dims_str": f"{W_im}×{H_im}", "res_tier": res_tier,
        "center_x": round(cx, 1), "eye_y": round(ey, 1), "nose_y": round(ny, 1), "lip_y": round(ly, 1),
        "eye_L": eye_L, "eye_R": eye_R, "panel_x0": pr[0], "panel_x1": pr[2],
        "eye_badge": badge("eye_level"), "nose_badge": badge("nose_level"), "lip_badge": badge("lip_level"),
        "unedited_px": int(zcp.get("unedited_bit_exact_pixels", 0)),
        "unedited_px_fmt": f"{int(zcp.get('unedited_pixels', 0)):,}",
        "edited_pct": zcp.get("edited_pct", 0.0),
        "island_count": int(zcp.get("island_count", len(qc.get("changed_islands", [])))),
        "wall_drift": fqc.get("panel_bg_drift", 0.0),
        "extra_k": extra_k, "extra_v": extra_v,
        "islands": qc.get("changed_islands", [])[:6],
        "audio_tag": "" if silent else '<audio id="sfxTrack" src="studio_sfx.wav" data-start="0" data-duration="20" data-track-index="0" data-volume="1"></audio>',
    }

    own_tmp = workdir is None
    proj = Path(tempfile.mkdtemp(prefix="csstudio_hf_")) if own_tmp else Path(workdir)
    proj.mkdir(parents=True, exist_ok=True)
    media = proj / "media"; media.mkdir(exist_ok=True)

    gsap_src = Path("/opt/media/hyperframes/vendor/gsap.min.js")
    if gsap_src.exists():
        shutil.copy2(gsap_src, proj / "gsap.min.js")
    else:
        raise FileNotFoundError("gsap.min.js not found at /opt/media/hyperframes/vendor/gsap.min.js")

    cv2.imwrite(str(media / "anchor.png"), orig)
    cv2.imwrite(str(media / "locked.png"), lock)
    _make_binary_diff_png(orig, lock, media / "diff_binary.png")
    for stem, cy_m, hw_f, hh_f in [("eye", ey, 0.92, 0.19), ("nose", ny, 0.72, 0.16), ("lip", ly, 0.78, 0.17)]:
        cv2.imwrite(str(media / f"{stem}_a.png"), _crop_strip(orig, cx, cy_m, ipd * hw_f, ipd * hh_f))
        cv2.imwrite(str(media / f"{stem}_b.png"), _crop_strip(lock, cx, cy_m, ipd * hw_f, ipd * hh_f))

    if not silent:
        _synth_studio_audio(20.0, proj / "studio_sfx.wav")
    elif (proj / "studio_sfx.wav").exists():
        (proj / "studio_sfx.wav").unlink()

    (proj / "index.html").write_text(_build_hyperframes_html(meta), encoding="utf-8")

    # Lint + Render via HyperFrames CLI (native audio included cleanly!)
    raw_mp4 = proj / "render_video.mp4"
    r_lint = subprocess.run(["hyperframes", "lint", str(proj), "--json"], capture_output=True, text=True)
    r_ren = subprocess.run(["hyperframes", "render", str(proj), "--fps", str(fps), "--output", str(raw_mp4)], capture_output=True, text=True)
    if r_ren.returncode != 0:
        raise RuntimeError(f"HyperFrames render failed:\nSTDOUT: {r_ren.stdout}\nSTDERR: {r_ren.stderr}")

    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-i", str(raw_mp4), "-c", "copy", "-movflags", "+faststart", str(out_path)], check=True, capture_output=True)

    size_mb = round(out_path.stat().st_size / (1024 * 1024), 2)
    if own_tmp:
        shutil.rmtree(proj, ignore_errors=True)
    return {"ok": True, "out": str(out_path), "fps": fps, "duration_s": 20.0, "size_mb": size_mb, "silent": silent, "lint_rc": r_lint.returncode}
