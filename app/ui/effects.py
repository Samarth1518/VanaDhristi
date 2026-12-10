"""Interactive forest visual effects with strict 60fps throttling and reduced-motion fallbacks."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import streamlit.components.v1 as components


# Shared JS snippet that detects slow devices, coarse pointers, and reduced motion.
_PERF_GUARD_JS = """
const isSlowOrReduced = () => {
  if (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) return true;
  if (window.matchMedia && window.matchMedia('(pointer: coarse)').matches) return true;
  if (navigator.hardwareConcurrency && navigator.hardwareConcurrency <= 4) return true;
  if (navigator.deviceMemory && navigator.deviceMemory <= 4) return true;
  return false;
};
"""


def render_home_hero(species_names: list[str], effects_enabled: bool = True) -> None:
    """Render the full-width Western Ghats forest hero with fireflies, follow-text, and flashlight mode."""
    species_json = json.dumps(species_names)
    enabled_js = "true" if effects_enabled else "false"

    logo_path = Path(__file__).resolve().parent.parent.parent / "assets" / "logos" / "logo_transparent.png"
    logo_html = ""
    if logo_path.exists():
        b64 = base64.b64encode(logo_path.read_bytes()).decode("ascii")
        logo_html = (
            f'<div class="hero-logo-wrap">'
            f'<img src="data:image/png;base64,{b64}" alt="VanaDrishti logo" class="hero-logo" />'
            f"</div>"
        )

    html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500&family=Oleo+Script:wght@400;700&display=swap');
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background: transparent;
    overflow: hidden;
  }}
  .hero {{
    position: relative;
    width: 100%;
    height: 490px;
    border-radius: 20px;
    overflow: hidden;
    background: linear-gradient(175deg, #07140E 0%, #0B1F17 42%, #12301F 78%, #1F4D36 100%);
    box-shadow: 0 18px 42px rgba(7, 20, 14, 0.28);
    color: #F6F3EA;
    user-select: none;
  }}
  .hero.flashlight-on {{
    background: #030705;
  }}
  .parallax-svg {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
    transition: opacity 0.35s ease;
  }}
  .hero.flashlight-on .parallax-svg {{
    opacity: 0.14;
  }}
  canvas#fireflies {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
  }}
  .hero-content {{
    position: relative;
    z-index: 3;
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: center;
    padding: 2.2rem 2.6rem;
    max-width: 960px;
    pointer-events: none;
  }}
  .brand-row {{
    display: flex;
    align-items: center;
    gap: 1.35rem;
    flex-wrap: wrap;
    margin: 0.25rem 0 0.35rem 0;
  }}
  .hero-logo-wrap {{
    background: rgba(246, 243, 234, 0.14);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border: 1px solid rgba(127, 176, 105, 0.45);
    border-radius: 20px;
    padding: 14px 18px;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.32);
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .hero-logo {{
    width: 148px;
    height: auto;
    display: block;
    filter: drop-shadow(0 0 5px rgba(246, 243, 234, 0.78)) drop-shadow(0 4px 12px rgba(0, 0, 0, 0.45));
  }}
  .eyebrow {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #7FB069;
    margin-bottom: 0.65rem;
  }}
  .hero-title {{
    font-family: 'Haglos', 'Oleo Script', 'Fraunces', cursive, serif;
    font-size: clamp(3.0rem, 6.2vw, 4.8rem);
    font-weight: 700;
    line-height: 1.06;
    letter-spacing: 0.005em;
    color: #F6F3EA;
    text-shadow: 0 6px 22px rgba(0, 0, 0, 0.45);
    display: inline-flex;
    flex-wrap: wrap;
  }}
  .hero-letter {{
    display: inline-block;
    transition: transform 0.18s ease-out;
    will-change: transform;
  }}
  .tagline {{
    font-family: 'Fraunces', Georgia, serif;
    font-size: clamp(1.1rem, 2vw, 1.45rem);
    color: #E0A030;
    margin-top: 0.5rem;
    font-weight: 600;
  }}
  .subline {{
    font-size: 0.98rem;
    color: rgba(232, 241, 234, 0.88);
    margin-top: 0.65rem;
    max-width: 560px;
    line-height: 1.55;
  }}
  .controls {{
    position: absolute;
    top: 1.15rem;
    right: 1.25rem;
    z-index: 6;
    display: flex;
    gap: 0.55rem;
    flex-wrap: wrap;
  }}
  .ctrl-btn {{
    pointer-events: auto;
    cursor: pointer;
    font-family: 'Inter', sans-serif;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 0.45rem 0.9rem;
    border-radius: 999px;
    border: 1px solid rgba(127, 176, 105, 0.45);
    background: rgba(11, 31, 23, 0.72);
    color: #F6F3EA;
    transition: background-color 0.2s ease, border-color 0.2s ease;
  }}
  .ctrl-btn:hover {{
    background: rgba(62, 124, 84, 0.85);
    border-color: #7FB069;
  }}
  .ctrl-btn.active {{
    background: #E0A030;
    color: #07140E;
    border-color: #E0A030;
  }}
  .flashlight-layer {{
    position: absolute;
    inset: 0;
    z-index: 4;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.28s ease;
    background: #030705;
  }}
  .hero.flashlight-on .flashlight-layer {{
    opacity: 1;
  }}
  .hidden-species-grid {{
    position: absolute;
    inset: 0;
    padding: 4.5rem 2.2rem 2rem 2.2rem;
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.85rem;
    align-items: center;
  }}
  .glint-card {{
    background: rgba(18, 48, 31, 0.55);
    border: 1px solid rgba(224, 160, 48, 0.35);
    border-radius: 12px;
    padding: 0.7rem 0.6rem;
    text-align: center;
    color: #F6F3EA;
  }}
  .eye-glints {{
    display: flex;
    justify-content: center;
    gap: 6px;
    margin-bottom: 0.35rem;
  }}
  .eye-dot {{
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #E0A030;
    box-shadow: 0 0 8px #E0A030;
  }}
  .glint-name {{
    font-family: 'Fraunces', serif;
    font-size: 0.88rem;
    font-weight: 600;
  }}
  .flash-mask {{
    position: absolute;
    inset: 0;
    background: radial-gradient(circle 180px at var(--mx, 50%) var(--my, 50%), transparent 0%, rgba(3, 7, 5, 0.45) 55%, rgba(3, 7, 5, 0.98) 100%);
    pointer-events: none;
  }}
  .flash-tip {{
    position: absolute;
    bottom: 1rem;
    right: 1.25rem;
    z-index: 6;
    font-size: 0.78rem;
    color: #E0A030;
    background: rgba(7, 20, 14, 0.82);
    padding: 0.35rem 0.8rem;
    border-radius: 999px;
    border: 1px solid rgba(224, 160, 48, 0.35);
    display: none;
    pointer-events: none;
  }}
  .hero.flashlight-on .flash-tip {{
    display: block;
  }}
  @media (max-width: 720px) {{
    .hidden-species-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .hero-content {{ padding: 1.5rem; }}
  }}
</style>
</head>
<body>
<div class="hero" id="hero">
  <div class="controls">
    <button type="button" class="ctrl-btn" id="flashlightBtn" aria-pressed="false">Night Patrol: flashlight mode</button>
    <button type="button" class="ctrl-btn" id="skipBtn">Skip animation</button>
  </div>

  <!-- 3-layer Western Ghats inline SVG silhouette -->
  <svg class="parallax-svg" viewBox="0 0 1200 500" preserveAspectRatio="none" aria-hidden="true">
    <defs>
      <radialGradient id="canopyGlow" cx="76%" cy="24%" r="55%">
        <stop offset="0%" stop-color="#E0A030" stop-opacity="0.24"/>
        <stop offset="55%" stop-color="#7FB069" stop-opacity="0.09"/>
        <stop offset="100%" stop-color="#07140E" stop-opacity="0"/>
      </radialGradient>
    </defs>
    <rect width="1200" height="500" fill="url(#canopyGlow)" />
    <path id="layer1" d="M0,330 Q180,250 380,310 T760,285 T1200,320 L1200,500 L0,500 Z" fill="#12301F" opacity="0.72"/>
    <path id="layer2" d="M0,385 L80,340 L140,375 L220,315 L290,375 L370,335 L450,380 L540,325 L620,382 L710,330 L795,380 L890,318 L980,378 L1080,332 L1200,385 L1200,500 L0,500 Z" fill="#0E2619" opacity="0.88"/>
    <path id="layer3" d="M0,430 L60,395 L110,428 L175,380 L235,432 L310,390 L380,435 L465,392 L540,438 L630,395 L720,440 L810,388 L900,434 L1000,396 L1100,438 L1200,405 L1200,500 L0,500 Z" fill="#07140E"/>
  </svg>

  <canvas id="fireflies" aria-hidden="true"></canvas>

  <div class="hero-content" id="heroContent">
    <div class="eyebrow">Western Ghats &bull; Indian Wildlife Camera-Trap AI</div>
    <div class="brand-row">
      {logo_html}
      <h1 class="hero-title" id="heroTitle" aria-label="VanaDrishti"></h1>
    </div>
    <div class="tagline">Eyes of the Indian forest.</div>
    <p class="subline">Identify wildlife. Explain every decision. Understand when animals move.</p>
  </div>

  <!-- Effect B: Flashlight mode hidden species layer -->
  <div class="flashlight-layer" id="flashLayer" aria-hidden="true">
    <div class="hidden-species-grid" id="speciesGrid"></div>
    <div class="flash-mask" id="flashMask"></div>
  </div>
  <div class="flash-tip">Move your cursor like a camera-trap flash.</div>
</div>

<script>
(() => {{
  {_PERF_GUARD_JS}
  const speciesList = {species_json};
  const hero = document.getElementById('hero');
  const titleEl = document.getElementById('heroTitle');
  const gridEl = document.getElementById('speciesGrid');
  const flashlightBtn = document.getElementById('flashlightBtn');
  const skipBtn = document.getElementById('skipBtn');
  const canvas = document.getElementById('fireflies');
  const ctx = canvas.getContext('2d');

  // Build letter spans for Effect A
  const titleText = 'VanaDrishti';
  const letters = [];
  for (const ch of titleText) {{
    const span = document.createElement('span');
    span.className = 'hero-letter';
    span.textContent = ch;
    titleEl.appendChild(span);
    letters.push(span);
  }}

  // Build species eye-glint cards for Effect B
  speciesList.forEach(name => {{
    const card = document.createElement('div');
    card.className = 'glint-card';
    card.innerHTML = '<div class="eye-glints"><span class="eye-dot"></span><span class="eye-dot"></span></div><div class="glint-name">' + name + '</div>';
    gridEl.appendChild(card);
  }});

  let animationsActive = {enabled_js} && !isSlowOrReduced();
  let flashlightOn = false;
  let mx = 0.5, my = 0.5;
  let dirtyPointer = false;
  let isVisible = true;

  // Firefly setup (~25 glowing particles)
  const fireflies = Array.from({{length: 25}}, () => ({{
    x: Math.random(),
    y: Math.random() * 0.85,
    r: 1.5 + Math.random() * 2.2,
    vx: (Math.random() - 0.5) * 0.00045,
    vy: (Math.random() - 0.5) * 0.00035,
    phase: Math.random() * Math.PI * 2,
  }}));

  function resizeCanvas() {{
    const rect = hero.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.min(1400, Math.floor(rect.width * dpr));
    canvas.height = Math.min(700, Math.floor(rect.height * dpr));
  }}
  resizeCanvas();
  window.addEventListener('resize', resizeCanvas);

  hero.addEventListener('mousemove', (e) => {{
    const rect = hero.getBoundingClientRect();
    mx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    my = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    dirtyPointer = true;
  }});

  flashlightBtn.addEventListener('click', () => {{
    flashlightOn = !flashlightOn;
    hero.classList.toggle('flashlight-on', flashlightOn);
    flashlightBtn.classList.toggle('active', flashlightOn);
    flashlightBtn.setAttribute('aria-pressed', String(flashlightOn));
    document.getElementById('heroContent').style.opacity = flashlightOn ? '0.15' : '1';
  }});

  function disableAnimations() {{
    animationsActive = false;
    skipBtn.textContent = 'Animations paused';
    letters.forEach(l => {{ l.style.transform = 'none'; }});
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }}

  skipBtn.addEventListener('click', disableAnimations);
  if (!animationsActive) {{
    skipBtn.textContent = 'Still mode';
  }}

  const io = new IntersectionObserver((entries) => {{
    isVisible = entries[0] ? entries[0].isIntersecting : true;
  }}, {{ threshold: 0.05 }});
  io.observe(hero);

  let frameCount = 0;
  let slowCheckStart = performance.now();

  function tick(now) {{
    if (!document.hidden && isVisible) {{
      if (dirtyPointer) {{
        dirtyPointer = false;
        if (flashlightOn) {{
          hero.style.setProperty('--mx', (mx * 100).toFixed(1) + '%');
          hero.style.setProperty('--my', (my * 100).toFixed(1) + '%');
        }}
        if (animationsActive && !flashlightOn) {{
          const dx = (mx - 0.5) * 2;
          const dy = (my - 0.5) * 2;
          letters.forEach((span, idx) => {{
            const factor = 1 - Math.min(0.6, idx * 0.04);
            const rot = (dx * 8 * factor).toFixed(2);
            const tx = (dx * 5 * factor).toFixed(2);
            const ty = (dy * 4 * factor).toFixed(2);
            span.style.transform = `translate3d(${{tx}}px, ${{ty}}px, 0) rotate(${{rot}}deg)`;
          }});
        }}
      }}

      if (animationsActive && !flashlightOn) {{
        frameCount++;
        if (frameCount === 60) {{
          const avgMs = (now - slowCheckStart) / 60.0;
          if (avgMs > 24.0) {{
            disableAnimations();
            return;
          }}
        }}
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        for (const f of fireflies) {{
          f.x = (f.x + f.vx + 1) % 1;
          f.y = Math.max(0.05, Math.min(0.88, f.y + f.vy));
          f.phase += 0.03;
          const alpha = 0.25 + 0.55 * (0.5 + 0.5 * Math.sin(f.phase));
          ctx.beginPath();
          ctx.arc(f.x * canvas.width, f.y * canvas.height, f.r, 0, Math.PI * 2);
          ctx.fillStyle = `rgba(224, 160, 48, ${{alpha.toFixed(2)}})`;
          ctx.fill();
        }}
      }}
    }}
    requestAnimationFrame(tick);
  }}
  requestAnimationFrame(tick);
}})();
</script>
</body>
</html>
"""
    components.html(html, height=505, scrolling=False)


def render_sunset_scroll(effects_enabled: bool = True) -> None:
    """Render Effect C: 'A day in the forest' scroll/time-lapse diel cycle."""
    enabled_js = "true" if effects_enabled else "false"
    html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600&display=swap');
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Inter', sans-serif; background: transparent; }}
  .day-box {{
    position: relative;
    height: 330px;
    border-radius: 18px;
    overflow: hidden;
    padding: 1.5rem 1.8rem;
    color: #FFFFFF;
    box-shadow: 0 12px 30px rgba(7, 20, 14, 0.18);
    background: linear-gradient(180deg, var(--sky-top, #E0A030) 0%, var(--sky-bot, #3E7C54) 100%);
    transition: background 0.35s linear;
  }}
  .stars {{
    position: absolute;
    inset: 0;
    opacity: var(--star-op, 0.15);
    pointer-events: none;
    background-image:
      radial-gradient(2px 2px at 15% 22%, #FFF 80%, transparent),
      radial-gradient(1.5px 1.5px at 38% 14%, #FFF 80%, transparent),
      radial-gradient(2px 2px at 62% 26%, #FFF 80%, transparent),
      radial-gradient(1.5px 1.5px at 84% 18%, #FFF 80%, transparent),
      radial-gradient(1.5px 1.5px at 72% 35%, #FFF 80%, transparent);
  }}
  .celestial {{
    position: absolute;
    width: 44px;
    height: 44px;
    border-radius: 50%;
    left: var(--orb-x, 20%);
    top: var(--orb-y, 28%);
    background: var(--orb-color, #FFD166);
    box-shadow: 0 0 28px var(--orb-color, #FFD166);
    pointer-events: none;
    transform: translate(-50%, -50%);
  }}
  .header-row {{
    position: relative;
    z-index: 2;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
  }}
  h3 {{
    font-family: 'Fraunces', serif;
    font-size: 1.45rem;
    color: #FFFFFF;
    text-shadow: 0 2px 8px rgba(0,0,0,0.35);
  }}
  .phase-pills {{
    display: flex;
    gap: 0.4rem;
    flex-wrap: wrap;
  }}
  .pill {{
    cursor: pointer;
    border: 1px solid rgba(255,255,255,0.45);
    background: rgba(7,20,14,0.35);
    color: #FFFFFF;
    border-radius: 999px;
    padding: 0.28rem 0.72rem;
    font-size: 0.76rem;
    font-weight: 600;
  }}
  .pill.active {{
    background: #F6F3EA;
    color: #0B1F17;
  }}
  .stops-grid {{
    position: relative;
    z-index: 2;
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin-top: 4.5rem;
  }}
  .stop-card {{
    background: rgba(7, 20, 14, 0.52);
    border: 1px solid rgba(255, 255, 255, 0.22);
    border-radius: 12px;
    padding: 0.75rem 0.85rem;
    transition: transform 0.25s ease, border-color 0.25s ease, background-color 0.25s ease;
  }}
  .stop-card.active {{
    background: rgba(7, 20, 14, 0.82);
    border-color: #E0A030;
    transform: translateY(-4px);
  }}
  .stop-title {{
    font-family: 'Fraunces', serif;
    font-size: 0.95rem;
    color: #E0A030;
    margin-bottom: 0.25rem;
  }}
  .stop-text {{
    font-size: 0.8rem;
    line-height: 1.42;
    color: #F6F3EA;
  }}
  @media (max-width: 720px) {{
    .day-box {{ height: auto; min-height: 360px; }}
    .stops-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); margin-top: 2.5rem; }}
  }}
</style>
</head>
<body>
<div class="day-box" id="dayBox">
  <div class="stars"></div>
  <div class="celestial" id="orb"></div>
  <div class="header-row">
    <h3>A day in the forest</h3>
    <div class="phase-pills">
      <button class="pill active" data-p="0">Dawn</button>
      <button class="pill" data-p="1">Day</button>
      <button class="pill" data-p="2">Dusk</button>
      <button class="pill" data-p="3">Night</button>
    </div>
  </div>

  <div class="stops-grid">
    <div class="stop-card active" data-stop="0">
      <div class="stop-title">Dawn (05:00–08:00)</div>
      <div class="stop-text">Crepuscular species like the leopard begin to move</div>
    </div>
    <div class="stop-card" data-stop="1">
      <div class="stop-title">Day (08:00–17:00)</div>
      <div class="stop-text">Diurnal herds such as chital graze</div>
    </div>
    <div class="stop-card" data-stop="2">
      <div class="stop-title">Dusk (17:00–20:00)</div>
      <div class="stop-text">Activity peaks for many predators</div>
    </div>
    <div class="stop-card" data-stop="3">
      <div class="stop-title">Night (20:00–05:00)</div>
      <div class="stop-text">Nocturnal animals, where camera traps and infrared matter most</div>
    </div>
  </div>
</div>

<script>
(() => {{
  {_PERF_GUARD_JS}
  const box = document.getElementById('dayBox');
  const cards = Array.from(document.querySelectorAll('.stop-card'));
  const pills = Array.from(document.querySelectorAll('.pill'));

  const phases = [
    {{ top: '#C86D51', bot: '#E0A030', star: '0.1', x: '18%', y: '34%', orb: '#FFD166' }},
    {{ top: '#2E6F8E', bot: '#5FA37D', star: '0.0', x: '48%', y: '18%', orb: '#FFF3B0' }},
    {{ top: '#4A2C5A', bot: '#D9822B', star: '0.35', x: '78%', y: '34%', orb: '#FF9F1C' }},
    {{ top: '#07140E', bot: '#12263A', star: '0.95', x: '84%', y: '22%', orb: '#E8F1EA' }},
  ];

  let currentPhase = 0;
  let manualLock = false;
  let isVisible = true;

  function applyPhase(idx) {{
    currentPhase = idx;
    const p = phases[idx];
    box.style.setProperty('--sky-top', p.top);
    box.style.setProperty('--sky-bot', p.bot);
    box.style.setProperty('--star-op', p.star);
    box.style.setProperty('--orb-x', p.x);
    box.style.setProperty('--orb-y', p.y);
    box.style.setProperty('--orb-color', p.orb);
    cards.forEach((c, i) => c.classList.toggle('active', i === idx));
    pills.forEach((b, i) => b.classList.toggle('active', i === idx));
  }}

  pills.forEach(btn => {{
    btn.addEventListener('click', () => {{
      manualLock = true;
      applyPhase(Number(btn.dataset.p));
    }});
  }});

  const animate = {enabled_js} && !isSlowOrReduced();
  if (!animate) {{
    // Static dusk/night scene for reduced motion
    applyPhase(2);
    return;
  }}

  // Try parent scroll listener on Streamlit's [data-testid="stMain"] (same-origin); fallback to 12s time-lapse
  let parentScrollBound = false;
  try {{
    const pWin = window.parent;
    if (pWin && pWin.document) {{
      const scEl = pWin.document.querySelector('[data-testid="stMain"]') || pWin.document.querySelector('section.main');
      const scrollTarget = scEl || pWin;
      let ticking = false;
      scrollTarget.addEventListener('scroll', () => {{
        if (manualLock || ticking || document.hidden || !isVisible) return;
        ticking = true;
        requestAnimationFrame(() => {{
          const maxScroll = scEl
            ? Math.max(1, scEl.scrollHeight - scEl.clientHeight)
            : Math.max(1, pWin.document.documentElement.scrollHeight - pWin.innerHeight);
          const curY = scEl ? scEl.scrollTop : pWin.scrollY;
          const ratio = Math.min(1, Math.max(0, curY / maxScroll));
          const idx = Math.min(3, Math.floor(ratio * 4));
          applyPhase(idx);
          ticking = false;
        }});
      }}, {{ passive: true }});
      parentScrollBound = true;
    }}
  }} catch (e) {{
    parentScrollBound = false;
  }}

  const io = new IntersectionObserver((entries) => {{
    isVisible = entries[0] ? entries[0].isIntersecting : true;
  }}, {{ threshold: 0.1 }});
  io.observe(box);

  // 12-second time-lapse loop (3s per phase) when not manually overridden
  setInterval(() => {{
    if (document.hidden || !isVisible || manualLock) return;
    applyPhase((currentPhase + 1) % 4);
  }}, 3000);
}})();
</script>
</body>
</html>
"""
    components.html(html, height=345, scrolling=False)


def render_pond_ripple(effects_enabled: bool = True, pulse_on_load: bool = False) -> None:
    """Render Effect D: lightweight 2D pond ripple strip above the Identify uploader."""
    enabled_js = "true" if effects_enabled else "false"
    pulse_js = "true" if pulse_on_load else "false"
    html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: transparent; overflow: hidden; }}
  .pond-wrap {{
    position: relative;
    width: 100%;
    height: 74px;
    border-radius: 14px;
    overflow: hidden;
    background: linear-gradient(135deg, #12301F 0%, #1F4D36 55%, #2B5E4A 100%);
    border: 1px solid rgba(127, 176, 105, 0.35);
    display: flex;
    align-items: center;
    padding: 0 1.1rem;
    color: #E8F1EA;
    font-family: 'Inter', sans-serif;
    font-size: 0.85rem;
  }}
  canvas#pondCanvas {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
  }}
  .pond-label {{
    position: relative;
    z-index: 2;
    pointer-events: none;
    font-weight: 500;
  }}
</style>
</head>
<body>
<div class="pond-wrap" id="pondWrap">
  <canvas id="pondCanvas" aria-hidden="true"></canvas>
  <span class="pond-label">Identify Species &mdash; drop a wildlife photo below to scan &amp; explain</span>
</div>
<script>
(() => {{
  {_PERF_GUARD_JS}
  const wrap = document.getElementById('pondWrap');
  const canvas = document.getElementById('pondCanvas');
  const ctx = canvas.getContext('2d');
  const animate = {enabled_js} && !isSlowOrReduced();

  function resize() {{
    const r = wrap.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.min(1000, Math.floor(r.width * dpr));
    canvas.height = Math.min(160, Math.floor(r.height * dpr));
  }}
  resize();
  window.addEventListener('resize', resize);

  if (!animate) return;

  const rings = [];
  function spawn(xNorm, yNorm) {{
    if (rings.length > 12) rings.shift();
    rings.push({{ x: xNorm * canvas.width, y: yNorm * canvas.height, r: 4, alpha: 0.65 }});
  }}

  if ({pulse_js}) {{
    spawn(0.5, 0.5);
    setTimeout(() => spawn(0.5, 0.5), 180);
  }}

  let lastSpawn = 0;
  wrap.addEventListener('mousemove', (e) => {{
    const now = performance.now();
    if (now - lastSpawn < 90) return;
    lastSpawn = now;
    const rect = wrap.getBoundingClientRect();
    spawn((e.clientX - rect.left) / rect.width, (e.clientY - rect.top) / rect.height);
  }});

  function tick() {{
    if (!document.hidden && rings.length > 0) {{
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      for (let i = rings.length - 1; i >= 0; i--) {{
        const rg = rings[i];
        rg.r += 1.6;
        rg.alpha -= 0.018;
        if (rg.alpha <= 0) {{
          rings.splice(i, 1);
          continue;
        }}
        ctx.beginPath();
        ctx.arc(rg.x, rg.y, rg.r, 0, Math.PI * 2);
        ctx.strokeStyle = `rgba(127, 176, 105, ${{rg.alpha.toFixed(2)}})`;
        ctx.lineWidth = 2;
        ctx.stroke();
      }}
    }}
    requestAnimationFrame(tick);
  }}
  requestAnimationFrame(tick);
}})();
</script>
</body>
</html>
"""
    components.html(html, height=82, scrolling=False)
