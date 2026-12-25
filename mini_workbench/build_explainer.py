"""Build the standalone visual HTML explainer for the Mini-Workbench study.

Generates ``research/mini_workbench_explainer.html`` directly from the saved
Stage 1 and Stage 2 benchmark JSON files using crisp inline vector SVGs
matching the SO-101 editorial report style.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np


# Visual palette harmonizing with research/ppo_fixes.html
METHOD_STYLE: dict[str, dict[str, str]] = {
    "scratch_ppo": {"label": "Scratch PPO (no Stage 1)", "short": "Scratch PPO", "color": "#8a99a4", "dash": "5 4", "group": "scratch"},
    "ppo": {"label": "PPO (plain transfer)", "short": "PPO (plain)", "color": "#1e293b", "dash": "", "group": "ppo"},
    "ppo_rnd_batchnorm": {"label": "PPO + RND (batch-norm)", "short": "PPO + RND (BN)", "color": "#b83b28", "dash": "7 3 2 3", "group": "curiosity"},
    "ppo_rnd": {"label": "PPO + RND (decaying)", "short": "PPO + RND (decay)", "color": "#006e68", "dash": "", "group": "curiosity"},
    "ppo_episodic": {"label": "PPO + Episodic (RE3)", "short": "PPO + RE3", "color": "#7c3aed", "dash": "2 3", "group": "curiosity"},
    "ppo_episodic_gated": {"label": "PPO + Gated RE3", "short": "PPO + Gated RE3", "color": "#b83280", "dash": "7 2 2 2", "group": "curiosity"},
    "ppo_noveld": {"label": "PPO + Decaying NovelD", "short": "PPO + NovelD", "color": "#0d9488", "dash": "4 2", "group": "curiosity"},
    "ppo_sil": {"label": "PPO + SIL (success replay)", "short": "PPO + SIL", "color": "#c58b00", "dash": "", "group": "ppo"},
    "ppo_rnd_sil": {"label": "PPO + RND + SIL", "short": "PPO + RND + SIL", "color": "#2f855a", "dash": "6 3", "group": "curiosity"},
    "sac": {"label": "Off-policy SAC (uniform)", "short": "SAC (uniform)", "color": "#d97706", "dash": "5 4", "group": "sac"},
    "sac_rnd": {"label": "Off-policy SAC + RND", "short": "SAC + RND", "color": "#0284c7", "dash": "7 3 2 3", "group": "sac"},
    "sac_rnd_suc": {"label": "Off-policy SAC + RND + SucReplay", "short": "SAC + RND + Suc", "color": "#0369a1", "dash": "", "group": "sac"},
}


def _interp_curves(runs: list[dict], key: str, grid_x: np.ndarray) -> np.ndarray:
    curves = []
    for r in runs:
        hist = r["history"]
        xs = np.array([pt["env_steps"] for pt in hist], dtype=np.float64)
        ys = np.array([pt[key] for pt in hist], dtype=np.float64)
        curves.append(np.interp(grid_x, xs, ys))
    return np.stack(curves, axis=0)


def _fmt_k(vals: list[float]) -> str:
    arr = [v for v in vals if not np.isnan(v)]
    if not arr:
        return "—"
    return f"{np.median(arr) / 1000.0:.0f}k"


def _fmt_int(vals: list[float]) -> str:
    arr = [v for v in vals if not np.isnan(v)]
    if not arr:
        return "—"
    return f"{np.median(arr):.0f}"


def _svg_workbench_diagram() -> str:
    """Two-panel vector illustration of the Mini-Workbench locked vs unlocked+open."""
    return """
    <svg viewBox="0 0 960 390" role="img" aria-label="Mini-Workbench initial locked state versus unlocked open state with 5-step causal chain">
      <defs>
        <marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#006e68"/>
        </marker>
      </defs>
      <rect x="0" y="0" width="960" height="390" fill="#ffffff"/>

      <!-- PANEL A: INITIAL LOCKED -->
      <rect x="16" y="14" width="452" height="362" rx="6" fill="#faf9f4" stroke="#d9dcd7"/>
      <text x="34" y="38" font-family="JetBrains Mono,monospace" font-size="11.5" fill="#4e6067" font-weight="bold">A · INITIAL STATE (LOCKED DRAWER, HIDDEN BLOCK &amp; SW-B)</text>

      <!-- Arena A: x in [56, 428], y in [54, 344] -->
      <rect x="56" y="54" width="372" height="290" rx="4" fill="#f3f4f6" stroke="#101d26" stroke-width="1.4"/>

      <!-- Goal Tray A -->
      <rect x="78" y="256" width="84" height="58" rx="3" fill="#d7f3e3" stroke="#006e68" stroke-width="2"/>
      <text x="120" y="290" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="11" fill="#006e68" font-weight="bold">GOAL TRAY</text>

      <!-- Cabinet + closed drawer A -->
      <rect x="278" y="68" width="124" height="72" rx="3" fill="#4a5568" stroke="#101d26" stroke-width="1.8"/>
      <circle cx="382" cy="86" r="7" fill="#b83b28" stroke="#101d26" stroke-width="1.2"/>
      <text x="328" y="90" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10.5" fill="#ffffff" font-weight="bold">LOCKED</text>
      <text x="340" y="122" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="11" fill="#cbd5e0">SwB + Block masked</text>
      <line x1="316" y1="143" x2="364" y2="143" stroke="#101d26" stroke-width="5" stroke-linecap="round"/>

      <!-- Switch A (OFF) -->
      <circle cx="116" cy="112" r="22" fill="#cbd5e0" stroke="#101d26" stroke-width="1.8"/>
      <text x="116" y="116" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="11" fill="#101d26" font-weight="bold">SwA</text>
      <text x="116" y="148" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="10.5" fill="#4e6067">OFF (lock 1)</text>

      <!-- Button C (Distractor) -->
      <circle cx="116" cy="196" r="19" fill="#e2e8f0" stroke="#4e6067" stroke-width="1.5" stroke-dasharray="3 2"/>
      <text x="116" y="200" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10.5" fill="#4e6067">BtnC</text>
      <text x="116" y="228" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="10" fill="#7c3aed">distractor</text>

      <!-- Slider (left) -->
      <line x1="278" y1="286" x2="394" y2="286" stroke="#a0aec0" stroke-width="6" stroke-linecap="round"/>
      <rect x="272" y="274" width="22" height="24" rx="3" fill="#4299e1" stroke="#1a365d" stroke-width="1.5"/>
      <text x="336" y="316" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="10.5" fill="#2b6cb0">Slider (lock 2 on 5-step)</text>

      <!-- End-effector A -->
      <circle cx="222" cy="204" r="16" fill="none" stroke="#0284c7" stroke-width="2.6"/>
      <circle cx="222" cy="204" r="4" fill="#0284c7"/>
      <text x="222" y="236" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10.5" fill="#0284c7">agent (x,y,grip)</text>

      <!-- PANEL B: UNLOCKED & OPEN + 5-STEP CHAIN -->
      <rect x="492" y="14" width="452" height="362" rx="6" fill="#faf9f4" stroke="#d9dcd7"/>
      <text x="510" y="38" font-family="JetBrains Mono,monospace" font-size="11.5" fill="#006e68" font-weight="bold">B · UNLOCKED &amp; OPEN (5-STEP CAUSAL CHAIN)</text>

      <rect x="532" y="54" width="372" height="290" rx="4" fill="#f3f4f6" stroke="#101d26" stroke-width="1.4"/>

      <!-- Goal Tray B -->
      <rect x="554" y="256" width="84" height="58" rx="3" fill="#d7f3e3" stroke="#006e68" stroke-width="2"/>
      <text x="596" y="276" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10" fill="#006e68" font-weight="bold">5. PLACE</text>
      <text x="596" y="294" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10.5" fill="#006e68" font-weight="bold">+1.0 WIN</text>

      <!-- Open drawer tray + Cabinet B -->
      <rect x="760" y="138" width="112" height="84" rx="2" fill="#e7dcc8" stroke="#8c6d46" stroke-width="1.6"/>
      <rect x="754" y="68" width="124" height="72" rx="3" fill="#4a5568" stroke="#101d26" stroke-width="1.8"/>
      <circle cx="858" cy="86" r="7" fill="#38a169" stroke="#101d26" stroke-width="1.2"/>
      <text x="802" y="90" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10.5" fill="#ffffff" font-weight="bold">UNLOCKED</text>
      <line x1="792" y1="222" x2="840" y2="222" stroke="#101d26" stroke-width="5" stroke-linecap="round"/>

      <!-- Revealed Switch B & Block inside drawer -->
      <circle cx="788" cy="176" r="14" fill="#ffd649" stroke="#101d26" stroke-width="1.4"/>
      <text x="788" y="180" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10" fill="#101d26" font-weight="bold">SwB</text>
      <rect x="826" y="162" width="28" height="28" rx="3" fill="#ed8936" stroke="#7b341e" stroke-width="1.8"/>
      <text x="840" y="180" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="9.5" fill="#ffffff" font-weight="bold">Blk</text>

      <!-- Switch A (ON) -->
      <circle cx="592" cy="112" r="22" fill="#38a169" stroke="#101d26" stroke-width="1.8"/>
      <text x="592" y="116" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="11" fill="#ffffff" font-weight="bold">SwA</text>
      <text x="592" y="148" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10" fill="#006e68" font-weight="bold">1. FLIP ON</text>

      <!-- Button C -->
      <circle cx="592" cy="196" r="19" fill="#e2e8f0" stroke="#4e6067" stroke-width="1.4" stroke-dasharray="3 2"/>
      <text x="592" y="200" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10.5" fill="#4e6067">BtnC</text>

      <!-- Slider (RIGHT) -->
      <line x1="754" y1="286" x2="870" y2="286" stroke="#a0aec0" stroke-width="6" stroke-linecap="round"/>
      <rect x="854" y="274" width="22" height="24" rx="3" fill="#006e68" stroke="#101d26" stroke-width="1.5"/>
      <text x="812" y="316" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10" fill="#006e68" font-weight="bold">2. SLIDE RIGHT</text>

      <!-- Causal flow arrows -->
      <path d="M 616 122 Q 700 182 848 272" fill="none" stroke="#006e68" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#arr-teal)"/>
      <path d="M 862 270 Q 876 244 844 226" fill="none" stroke="#006e68" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#arr-teal)"/>
      <text x="886" y="250" text-anchor="end" font-family="JetBrains Mono,monospace" font-size="9.5" fill="#006e68" font-weight="bold">3. OPEN</text>
      <path d="M 822 184 Q 726 226 644 274" fill="none" stroke="#b83b28" stroke-width="2.2" marker-end="url(#arr-teal)"/>
      <rect x="688" y="218" width="76" height="19" rx="3" fill="#ffffff" stroke="#d9dcd7"/>
      <text x="726" y="231" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="9.5" fill="#b83b28" font-weight="bold">4. PICK→CARRY</text>
    </svg>"""


def _svg_stage1_bars(stage1: dict) -> str:
    """Horizontal bar chart of Stage 1 16-tick deterministic success across all 8 skills."""
    eval_map: dict[str, float] = stage1["eval_16ticks"]
    skills = list(eval_map.keys())
    W, H = 960, 260
    left, right, top = 195, 860, 44
    bar_h = 18
    gap = 25
    parts = [
        f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Stage 1 atomic skill deterministic success rates">',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="20" y="26" font-family="JetBrains Mono,monospace" font-size="11.5" fill="#006e68" font-weight="bold">STAGE 1 · ONE MULTI-TASK CONTINUOUS POLICY (16-TICK DETERMINISTIC EVAL, 128 STARTS/SKILL)</text>',
    ]
    # Vertical grid lines
    for frac in (0.0, 0.25, 0.50, 0.75, 1.0):
        x = left + frac * (right - left)
        parts.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{top + len(skills) * gap - 4}" stroke="#e2e6e1" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{top + len(skills) * gap + 12}" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10.5" fill="#4e6067">{int(frac * 100)}%</text>')

    for i, sk in enumerate(skills):
        sr = float(eval_map[sk])
        y = top + i * gap
        bw = sr * (right - left)
        fill = "#006e68" if sr >= 0.90 else "#c58b00"
        parts.append(f'<text x="{left - 12}" y="{y + 13}" text-anchor="end" font-family="JetBrains Mono,monospace" font-size="12" fill="#101d26">{html.escape(sk)}</text>')
        parts.append(f'<rect x="{left}" y="{y}" width="{right - left}" height="{bar_h}" rx="3" fill="#eceee9"/>')
        parts.append(f'<rect x="{left}" y="{y}" width="{bw:.1f}" height="{bar_h}" rx="3" fill="{fill}"/>')
        parts.append(f'<text x="{right + 12}" y="{y + 13}" font-family="JetBrains Mono,monospace" font-size="12" font-weight="bold" fill="{fill}">{100 * sr:5.1f}%</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_rnd_diagram(v2: dict) -> str:
    """Two-panel figure: Panel A RND architecture & normalization split; Panel B real intrinsic decay curves."""
    W, H = 960, 340
    # Compute real intrinsic curves on double_lock_pick_place
    grid_x = np.linspace(0, int(v2["total_env_steps"]), 50)
    t_runs = [r for r in v2["runs"] if r["summary"]["task"] == "double_lock_pick_place"]
    curiosity_methods = ["ppo_episodic", "ppo_rnd_batchnorm", "ppo_rnd", "sac_rnd"]

    # Panel B plot area: x in [556, 926], y in [56, 250]
    px0, px1, py0, py1 = 556, 926, 56, 250
    max_y = 0.14

    def map_x(step: float) -> float:
        return px0 + (step / float(v2["total_env_steps"])) * (px1 - px0)

    def map_y(val: float) -> float:
        return py1 - (min(val, max_y) / max_y) * (py1 - py0)

    curve_svgs = []
    for m in curiosity_methods:
        m_runs = [r for r in t_runs if r["summary"]["method"] == m]
        arr = _interp_curves(m_runs, "intrinsic_mean", grid_x)
        mean_y = arr.mean(axis=0)
        pts = " ".join(f"{map_x(x):.1f},{map_y(y):.1f}" for x, y in zip(grid_x, mean_y))
        st = METHOD_STYLE[m]
        dash = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
        curve_svgs.append(f'<polyline fill="none" stroke="{st["color"]}" stroke-width="2.5"{dash} points="{pts}"/>')

    # Y ticks for Panel B
    y_ticks = []
    for v in (0.0, 0.04, 0.08, 0.12):
        yy = map_y(v)
        y_ticks.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="#e4e7e2" stroke-width="1"/>')
        y_ticks.append(f'<text x="{px0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="JetBrains Mono,monospace" font-size="10.5" fill="#4e6067">{v:.2f}</text>')

    x_ticks = []
    for k in (0, 200, 400, 600):
        xx = map_x(k * 1000.0)
        x_ticks.append(f'<text x="{xx:.1f}" y="{py1 + 16}" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10.5" fill="#4e6067">{k}k</text>')

    return f"""
    <svg viewBox="0 0 {W} {H}" role="img" aria-label="How RND works and real intrinsic bonus decay curves">
      <defs>
        <marker id="arr-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#101d26"/>
        </marker>
      </defs>
      <rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>

      <!-- Panel A: RND mechanism -->
      <rect x="16" y="14" width="462" height="312" rx="6" fill="#faf9f4" stroke="#d9dcd7"/>
      <text x="32" y="37" font-family="JetBrains Mono,monospace" font-size="11.5" fill="#006e68" font-weight="bold">A · RANDOM NETWORK DISTILLATION &amp; NORMALIZATION SPLIT</text>

      <!-- State box -->
      <rect x="32" y="120" width="70" height="44" rx="5" fill="#ffffff" stroke="#101d26" stroke-width="1.6"/>
      <text x="67" y="139" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="11" fill="#101d26" font-weight="bold">obs s'</text>
      <text x="67" y="155" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="10" fill="#4e6067">25 dims</text>

      <!-- Frozen Target -->
      <rect x="132" y="64" width="124" height="54" rx="5" fill="#edf2f7" stroke="#4a5568" stroke-width="1.6"/>
      <text x="194" y="86" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="11" fill="#101d26" font-weight="bold">Target f(s')</text>
      <text x="194" y="103" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="10.5" fill="#4e6067">random · frozen</text>

      <!-- Learned Predictor -->
      <rect x="132" y="162" width="124" height="54" rx="5" fill="#e6f3f1" stroke="#006e68" stroke-width="1.8"/>
      <text x="194" y="184" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="11" fill="#006e68" font-weight="bold">Predictor f̂(s')</text>
      <text x="194" y="201" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="10.5" fill="#006e68">trained via MSE</text>

      <!-- Arrows obs -> nets -->
      <path d="M 102 136 L 128 96" fill="none" stroke="#101d26" stroke-width="1.5" marker-end="url(#arr-ink)"/>
      <path d="M 102 148 L 128 184" fill="none" stroke="#101d26" stroke-width="1.5" marker-end="url(#arr-ink)"/>

      <!-- Error node -->
      <rect x="282" y="116" width="76" height="52" rx="5" fill="#fbf4d7" stroke="#c58b00" stroke-width="1.6"/>
      <text x="320" y="137" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="11" fill="#101d26" font-weight="bold">e(s') MSE</text>
      <text x="320" y="154" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="10" fill="#6e5700">drops 300×</text>

      <path d="M 256 92 L 280 128" fill="none" stroke="#101d26" stroke-width="1.5" marker-end="url(#arr-ink)"/>
      <path d="M 256 188 L 280 156" fill="none" stroke="#101d26" stroke-width="1.5" marker-end="url(#arr-ink)"/>

      <!-- Split to Decaying vs Batch-Norm -->
      <rect x="374" y="58" width="92" height="72" rx="5" fill="#e6f3f1" stroke="#006e68" stroke-width="1.8"/>
      <text x="420" y="77" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10" fill="#006e68" font-weight="bold">DECAYING</text>
      <text x="420" y="96" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10.5" fill="#101d26">e / rms₀</text>
      <text x="420" y="116" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="10" fill="#006e68">→ 0.0001</text>

      <rect x="374" y="156" width="92" height="76" rx="5" fill="#fbece9" stroke="#b83b28" stroke-width="1.8"/>
      <text x="420" y="175" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10" fill="#b83b28" font-weight="bold">BATCH-NORM</text>
      <text x="420" y="194" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10" fill="#101d26">(e−μ)/σ</text>
      <text x="420" y="214" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="10" fill="#b83b28">flat 0.055!</text>

      <path d="M 358 130 L 372 98" fill="none" stroke="#006e68" stroke-width="1.6" marker-end="url(#arr-ink)"/>
      <path d="M 358 154 L 372 188" fill="none" stroke="#b83b28" stroke-width="1.6" marker-end="url(#arr-ink)"/>

      <text x="32" y="264" font-family="Liberation Sans,Arial,sans-serif" font-size="11.5" fill="#101d26">Both fit <tspan font-family="JetBrains Mono,Liberation Mono,monospace">f̂(s')</tspan> identically. Only dividing by fixed <tspan font-family="JetBrains Mono,Liberation Mono,monospace">rms₀</tspan></text>
      <text x="32" y="281" font-family="Liberation Sans,Arial,sans-serif" font-size="11.5" fill="#101d26">lets shrinking MSE turn the bonus off.</text>
      <text x="32" y="306" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" fill="#4e6067">Dual PPO critics: A = A_ext(episodic) + A_int(non-episodic)</text>

      <!-- Panel B: Real intrinsic bonus decay -->
      <rect x="494" y="14" width="450" height="312" rx="6" fill="#faf9f4" stroke="#d9dcd7"/>
      <text x="510" y="37" font-family="JetBrains Mono,monospace" font-size="11.5" fill="#b83b28" font-weight="bold">B · MEASURED BONUS PER MACRO-STEP (5-STEP, 5 SEEDS)</text>

      <rect x="{px0}" y="{py0}" width="{px1 - px0}" height="{py1 - py0}" fill="#ffffff" stroke="#d9dcd7"/>
      {"".join(y_ticks)}
      <line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" stroke="#101d26" stroke-width="1.2"/>
      <line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py1}" stroke="#101d26" stroke-width="1.2"/>
      {"".join(x_ticks)}
      {"".join(curve_svgs)}

      <!-- Inline legend in Panel B footer -->
      <g font-family="Liberation Sans,Arial,sans-serif" font-size="11" fill="#101d26">
        <line x1="516" y1="292" x2="540" y2="292" stroke="#006e68" stroke-width="2.5"/>
        <text x="546" y="296">PPO + RND (decay: 0.0001)</text>
        <line x1="726" y1="292" x2="750" y2="292" stroke="#b83b28" stroke-width="2.5" stroke-dasharray="7 3 2 3"/>
        <text x="756" y="296">PPO + RND (BN: 0.052)</text>
        <line x1="516" y1="312" x2="540" y2="312" stroke="#7c3aed" stroke-width="2.5" stroke-dasharray="2 3"/>
        <text x="546" y="316">PPO + RE3 (flat: 0.107)</text>
        <line x1="726" y1="312" x2="750" y2="312" stroke="#0284c7" stroke-width="2.5" stroke-dasharray="7 3 2 3"/>
        <text x="756" y="316">SAC + RND (decay: 0.002)</text>
      </g>
    </svg>"""


def _svg_learning_curves(v2: dict) -> str:
    """2-panel crisp vector SVG learning curves (mean ± SEM across 5 seeds) with group data attributes."""
    W, H = 960, 405
    total_steps = int(v2["total_env_steps"])
    grid_x = np.linspace(0, total_steps, 60)
    tasks = [
        ("unlock_open_pick_place", "A · 4-STEP: unlock_open_pick_place (0.32% random prior)", 66, 456),
        ("double_lock_pick_place", "B · 5-STEP: double_lock_pick_place (0.015% random prior)", 538, 928),
    ]
    py0, py1 = 56, 294

    parts = [
        f'<svg id="curves-svg" viewBox="0 0 {W} {H}" role="img" aria-label="Greedy evaluation success rate learning curves for 4-step and 5-step sparse chains">',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
    ]

    for task, title, px0, px1 in tasks:
        t_runs = [r for r in v2["runs"] if r["summary"]["task"] == task]
        parts.append(f'<text x="{px0}" y="34" font-family="JetBrains Mono,monospace" font-size="11.5" fill="#101d26" font-weight="bold">{html.escape(title)}</text>')
        parts.append(f'<rect x="{px0}" y="{py0}" width="{px1 - px0}" height="{py1 - py0}" fill="#faf9f4" stroke="#d9dcd7"/>')

        def mx(s: float) -> float:
            return px0 + (s / total_steps) * (px1 - px0)

        def my(v: float) -> float:
            return py1 - v * (py1 - py0)

        # Grid lines
        for frac in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            yy = my(frac)
            stroke = "#b83b28" if abs(frac - 0.8) < 1e-6 else "#e3e6e0"
            dash = ' stroke-dasharray="4 3"' if abs(frac - 0.8) < 1e-6 else ""
            parts.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>')
            parts.append(f'<text x="{px0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="JetBrains Mono,monospace" font-size="10.5" fill="#4e6067">{int(frac * 100)}%</text>')
        parts.append(f'<text x="{px1 - 4}" y="{my(0.8) - 5:.1f}" text-anchor="end" font-family="JetBrains Mono,monospace" font-size="9.5" fill="#b83b28">80% gate</text>')

        for k in (0, 150, 300, 450, 600):
            xx = mx(k * 1000.0)
            parts.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py1}" stroke="#eceee9" stroke-width="1"/>')
            parts.append(f'<text x="{xx:.1f}" y="{py1 + 17}" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10.5" fill="#4e6067">{k}k</text>')
        parts.append(f'<text x="{(px0 + px1) / 2:.1f}" y="{py1 + 33}" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="11" fill="#4e6067">Continuous Environment Steps</text>')

        # Axes
        parts.append(f'<line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" stroke="#101d26" stroke-width="1.2"/>')
        parts.append(f'<line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py1}" stroke="#101d26" stroke-width="1.2"/>')

        # Curves + shaded SEM bands
        for m in v2["methods"]:
            m_runs = [r for r in t_runs if r["summary"]["method"] == m]
            arr = _interp_curves(m_runs, "eval_success", grid_x)
            mean_v = arr.mean(axis=0)
            sem_v = arr.std(axis=0) / np.sqrt(max(1, arr.shape[0]))
            hi = np.clip(mean_v + sem_v, 0.0, 1.0)
            lo = np.clip(mean_v - sem_v, 0.0, 1.0)
            st = METHOD_STYLE[m]
            poly_pts = " ".join(f"{mx(x):.1f},{my(y):.1f}" for x, y in zip(grid_x, hi)) + " " + " ".join(
                f"{mx(x):.1f},{my(y):.1f}" for x, y in zip(reversed(grid_x), reversed(lo))
            )
            line_pts = " ".join(f"{mx(x):.1f},{my(y):.1f}" for x, y in zip(grid_x, mean_v))
            dash = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
            sw = "2.8" if m == "ppo_rnd" else "2.1"
            parts.append(
                f'<g class="series" data-group="{st["group"]}" data-method="{m}">'
                f'<polygon points="{poly_pts}" fill="{st["color"]}" fill-opacity="0.11"/>'
                f'<polyline fill="none" stroke="{st["color"]}" stroke-width="{sw}"{dash} points="{line_pts}"/>'
                f"</g>"
            )

    # Legend (2 neat rows of 5 items)
    leg_y0 = 352
    col_w = 182
    for idx, m in enumerate(v2["methods"]):
        row = idx // 5
        col = idx % 5
        lx = 30 + col * col_w
        ly = leg_y0 + row * 24
        st = METHOD_STYLE[m]
        dash = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
        parts.append(f'<g class="legend-item" data-group="{st["group"]}">')
        parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="{st["color"]}" stroke-width="2.6"{dash}/>')
        parts.append(f'<text x="{lx + 28}" y="{ly + 4}" font-family="Liberation Sans,Arial,sans-serif" font-size="11.5" fill="#101d26">{html.escape(st["short"])}</text>')
        parts.append("</g>")

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_bottlenecks(v2: dict, task: str, title: str) -> str:
    """3-column bottleneck breakdown SVG (Discovery, Credit Assignment, Retention) for one task."""
    W, H = 960, 344
    methods: list[str] = v2["methods"]
    t_runs = [r for r in v2["runs"] if r["summary"]["task"] == task]

    # Column bounds
    label_x = 182
    cols = [
        ("1. DISCOVERY (≥1 WIN)", 196, 396),
        ("2. CONVERSION (≥80% EVAL)", 462, 662),
        ("3. RETENTION (PEAK vs FINAL)", 726, 920),
    ]
    top = 56
    row_step = 26

    parts = [
        f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Three-bottleneck breakdown for {html.escape(task)}">',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="16" y="24" font-family="JetBrains Mono,monospace" font-size="12" fill="#006e68" font-weight="bold">{html.escape(title)}</text>',
    ]
    for col_title, cx0, cx1 in cols:
        parts.append(f'<text x="{cx0}" y="44" font-family="JetBrains Mono,monospace" font-size="10.5" fill="#4e6067" font-weight="bold">{html.escape(col_title)}</text>')
        for frac in (0.0, 0.5, 1.0):
            gx = cx0 + frac * (cx1 - cx0)
            parts.append(f'<line x1="{gx:.1f}" y1="{top - 4}" x2="{gx:.1f}" y2="{top + len(methods) * row_step - 4}" stroke="#e5e8e2" stroke-width="1"/>')
            parts.append(f'<text x="{gx:.1f}" y="{top + len(methods) * row_step + 12}" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="9.5" fill="#4e6067">{int(frac * 100)}%</text>')

    for i, m in enumerate(methods):
        ms = [r["summary"] for r in t_runs if r["summary"]["method"] == m]
        n = len(ms)
        disc_r = float(np.mean([float(s["discovered"]) for s in ms]))
        conv_r = float(np.mean([float(s["converted_80"]) for s in ms]))
        peak_r = float(np.mean([float(s["peak_eval_success"]) for s in ms]))
        last3_r = float(np.mean([float(s["last3_eval_success"]) for s in ms]))
        coll_n = sum(1 for s in ms if s["collapsed"])
        med_1st = _fmt_k([float(s["steps_to_first_success"]) for s in ms])
        med_w80 = _fmt_int([float(s["successes_before_eval_80"]) for s in ms])
        st = METHOD_STYLE[m]
        y = top + i * row_step

        parts.append(f'<text x="{label_x}" y="{y + 13}" text-anchor="end" font-family="Liberation Sans,Arial,sans-serif" font-size="11.5" fill="#101d26" font-weight="{"bold" if m == "ppo_rnd" else "normal"}">{html.escape(st["short"])}</text>')

        # Col 1: Discovery
        c1x0, c1x1 = cols[0][1], cols[0][2]
        w1 = c1x1 - c1x0
        parts.append(f'<rect x="{c1x0}" y="{y + 2}" width="{w1}" height="15" rx="2" fill="#eceee9"/>')
        if disc_r > 0:
            parts.append(f'<rect x="{c1x0}" y="{y + 2}" width="{disc_r * w1:.1f}" height="15" rx="2" fill="{st["color"]}" fill-opacity="0.88"/>')
        parts.append(f'<text x="{c1x1 + 6}" y="{y + 13}" font-family="JetBrains Mono,monospace" font-size="9.5" fill="#4e6067">{med_1st}</text>')

        # Col 2: Conversion
        c2x0, c2x1 = cols[1][1], cols[1][2]
        w2 = c2x1 - c2x0
        parts.append(f'<rect x="{c2x0}" y="{y + 2}" width="{w2}" height="15" rx="2" fill="#eceee9"/>')
        if conv_r > 0:
            parts.append(f'<rect x="{c2x0}" y="{y + 2}" width="{conv_r * w2:.1f}" height="15" rx="2" fill="{st["color"]}" fill-opacity="0.88"/>')
        w80_lbl = f"{med_w80}w" if med_w80 != "—" else "—"
        parts.append(f'<text x="{c2x1 + 6}" y="{y + 13}" font-family="JetBrains Mono,monospace" font-size="9.5" fill="#4e6067">{w80_lbl}</text>')

        # Col 3: Retention (Peak translucent upper half, Final solid lower half)
        c3x0, c3x1 = cols[2][1], cols[2][2]
        w3 = c3x1 - c3x0
        parts.append(f'<rect x="{c3x0}" y="{y + 1}" width="{w3}" height="17" rx="2" fill="#eceee9"/>')
        if peak_r > 0:
            parts.append(f'<rect x="{c3x0}" y="{y + 1}" width="{peak_r * w3:.1f}" height="8" rx="1" fill="{st["color"]}" fill-opacity="0.32"/>')
        if last3_r > 0:
            parts.append(f'<rect x="{c3x0}" y="{y + 9}" width="{last3_r * w3:.1f}" height="9" rx="1" fill="{st["color"]}" fill-opacity="0.95"/>')
        if coll_n > 0:
            parts.append(f'<text x="{c3x1 + 5}" y="{y + 13}" font-family="JetBrains Mono,monospace" font-size="9.5" fill="#b83b28" font-weight="bold">−{coll_n}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_distractor_and_seed_matrix(v2: dict) -> str:
    """Two-panel figure: Panel A Late Distractor Rate on solved PPO curiosity methods; Panel B 100-seed outcome heatmap."""
    W, H = 960, 366
    methods: list[str] = v2["methods"]
    seeds: list[int] = v2["seeds"]

    # Panel A: Late distractor rate among PPO transfer variants (all 5 solve 4-step)
    hack_methods = ["ppo", "ppo_rnd", "ppo_rnd_sil", "ppo_rnd_batchnorm", "ppo_episodic"]
    parts = [
        f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Late distractor rate and 100-seed outcome matrix">',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
        '<rect x="16" y="14" width="424" height="338" rx="6" fill="#faf9f4" stroke="#d9dcd7"/>',
        '<text x="32" y="38" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11.5" fill="#b83b28" font-weight="bold">A · LATE DISTRACTOR DETOURS (4-STEP SOLVED)</text>',
        '<text x="32" y="56" font-family="Liberation Sans,Arial,sans-serif" font-size="11" fill="#4e6067">All 5 solve 4-step (5/5), yet non-decaying bonuses still detour.</text>',
    ]

    ax0, ax1 = 148, 344
    ay0 = 84
    row_h = 46
    max_pct = 32.0
    for pct in (0, 10, 20, 30):
        gx = ax0 + (pct / max_pct) * (ax1 - ax0)
        parts.append(f'<line x1="{gx:.1f}" y1="{ay0 - 8}" x2="{gx:.1f}" y2="{ay0 + len(hack_methods) * row_h - 12}" stroke="#e2e6e0" stroke-width="1"/>')
        parts.append(f'<text x="{gx:.1f}" y="{ay0 + len(hack_methods) * row_h + 6}" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" fill="#4e6067">{pct}%</text>')

    runs_4 = [r["summary"] for r in v2["runs"] if r["summary"]["task"] == "unlock_open_pick_place"]
    runs_5 = [r["summary"] for r in v2["runs"] if r["summary"]["task"] == "double_lock_pick_place"]

    for i, m in enumerate(hack_methods):
        st = METHOD_STYLE[m]
        d4 = 100.0 * float(np.mean([float(s["late_distractor_rate"]) for s in runs_4 if s["method"] == m]))
        d5 = 100.0 * float(np.mean([float(s["late_distractor_rate"]) for s in runs_5 if s["method"] == m]))
        y = ay0 + i * row_h
        parts.append(f'<text x="{ax0 - 10}" y="{y + 16}" text-anchor="end" font-family="Liberation Sans,Arial,sans-serif" font-size="11.5" fill="#101d26">{html.escape(st["short"])}</text>')
        bw4 = min(d4, max_pct) / max_pct * (ax1 - ax0)
        parts.append(f'<rect x="{ax0}" y="{y}" width="{ax1 - ax0}" height="15" rx="2" fill="#eceee9"/>')
        if bw4 > 0.5:
            parts.append(f'<rect x="{ax0}" y="{y}" width="{bw4:.1f}" height="15" rx="2" fill="{st["color"]}"/>')
        parts.append(f'<text x="{ax1 + 8}" y="{y + 11.5}" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" fill="#101d26" font-weight="bold">4s: {d4:4.1f}%</text>')
        bw5 = min(d5, max_pct) / max_pct * (ax1 - ax0)
        parts.append(f'<rect x="{ax0}" y="{y + 18}" width="{ax1 - ax0}" height="8" rx="2" fill="#eceee9"/>')
        if bw5 > 0.5:
            parts.append(f'<rect x="{ax0}" y="{y + 18}" width="{bw5:.1f}" height="8" rx="2" fill="{st["color"]}" fill-opacity="0.45"/>')
        parts.append(f'<text x="{ax1 + 8}" y="{y + 25.5}" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="9.5" fill="#4e6067">5s: {d5:4.1f}%</text>')

    # Panel B: 100-seed outcome matrix (10 methods x [5 seeds 4-step | 5 seeds 5-step])
    parts.append('<rect x="458" y="14" width="486" height="338" rx="6" fill="#faf9f4" stroke="#d9dcd7"/>')
    parts.append('<text x="474" y="38" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11.5" fill="#006e68" font-weight="bold">B · EVERY INDIVIDUAL SEED (100 RUNS AT A GLANCE)</text>')
    parts.append('<text x="665" y="58" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.5" fill="#101d26" font-weight="bold">4-STEP (s0–s4)</text>')
    parts.append('<text x="843" y="58" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.5" fill="#101d26" font-weight="bold">5-STEP (s0–s4)</text>')

    lookup = {(r["summary"]["task"], r["summary"]["method"], r["summary"]["seed"]): r["summary"] for r in v2["runs"]}

    def cell_state(s: dict) -> tuple[str, str]:
        if not s["discovered"]:
            return "#e2e6e1", "none"
        if not s["converted_80"]:
            return "#d97706", "D"
        if s["collapsed"]:
            return "#b83b28", "C"
        return "#006e68", "ok"

    my0 = 68
    m_step = 23.5
    cell_w, cell_h = 26, 18
    for i, m in enumerate(methods):
        y = my0 + i * m_step
        st = METHOD_STYLE[m]
        parts.append(f'<text x="588" y="{y + 13:.1f}" text-anchor="end" font-family="Liberation Sans,Arial,sans-serif" font-size="11" fill="#101d26" font-weight="{"bold" if m == "ppo_rnd" else "normal"}">{html.escape(st["short"])}</text>')
        for t_idx, task in enumerate(("unlock_open_pick_place", "double_lock_pick_place")):
            base_x = 598 if t_idx == 0 else 776
            for si, seed in enumerate(seeds):
                cx = base_x + si * (cell_w + 3)
                s = lookup[(task, m, seed)]
                bg, sym = cell_state(s)
                parts.append(f'<rect x="{cx}" y="{y:.1f}" width="{cell_w}" height="{cell_h}" rx="3" fill="{bg}"/>')
                if sym == "ok":
                    # Vector checkmark (zero font dependency)
                    parts.append(
                        f'<polyline fill="none" stroke="#ffffff" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" '
                        f'points="{cx + 8.5:.1f},{y + 9.5:.1f} {cx + 11.8:.1f},{y + 12.8:.1f} {cx + 18.0:.1f},{y + 5.8:.1f}"/>'
                    )
                elif sym == "none":
                    parts.append(f'<circle cx="{cx + cell_w / 2:.1f}" cy="{y + cell_h / 2:.1f}" r="2.0" fill="#9aa5b1"/>')
                else:
                    parts.append(f'<text x="{cx + cell_w / 2:.1f}" y="{y + 13:.1f}" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.5" font-weight="bold" fill="#ffffff">{sym}</text>')

    # Legend for matrix with crisp vector checkmark and ample spacing
    parts.append("""
      <g font-family="Liberation Sans,Arial,sans-serif" font-size="11" fill="#101d26">
        <rect x="474" y="318" width="16" height="16" rx="3" fill="#006e68"/>
        <polyline fill="none" stroke="#ffffff" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" points="478.5,326.5 481.2,329.2 486.5,323.0"/>
        <text x="496" y="330">Solved &amp; retained</text>
        <rect x="612" y="318" width="16" height="16" rx="3" fill="#b83b28"/>
        <text x="620" y="330" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" font-weight="bold" fill="#ffffff">C</text>
        <text x="634" y="330">Collapsed</text>
        <rect x="708" y="318" width="16" height="16" rx="3" fill="#d97706"/>
        <text x="716" y="330" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" font-weight="bold" fill="#ffffff">D</text>
        <text x="730" y="330">Disc. only</text>
        <rect x="810" y="318" width="16" height="16" rx="3" fill="#e2e6e1"/>
        <circle cx="818" cy="326" r="2.0" fill="#9aa5b1"/>
        <text x="832" y="330">Never disc.</text>
      </g>
    """)
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_sac_comparison(v1: dict, v2: dict) -> str:
    """Compare Discrete SAC v1 (uncapped alpha <= 1.0) vs v2 (bounded alpha <= 0.08) on 4-step."""
    W, H = 960, 290
    total_steps = int(v2["total_env_steps"])
    grid_x = np.linspace(0, total_steps, 55)
    panels = [
        ("A · BEFORE FIX: UNCAPPED AUTO-α (α ≤ 1.0, H_targ = 0.65 log K)", v1, 66, 456, "7/10 collapses as α → 1.0"),
        ("B · AFTER FIX: BOUNDED AUTO-α (α ≤ 0.08, H_targ = 0.30 log K)", v2, 538, 928, "0/10 collapses · 1.00 final"),
    ]
    py0, py1 = 56, 232
    sac_methods = ["sac", "sac_rnd", "sac_rnd_suc"]

    parts = [
        f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Discrete SAC uncapped alpha collapse versus bounded alpha retention">',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
    ]
    for title, data, px0, px1, note in panels:
        t_runs = [r for r in data["runs"] if r["summary"]["task"] == "unlock_open_pick_place"]
        parts.append(f'<text x="{px0}" y="34" font-family="JetBrains Mono,monospace" font-size="11" fill="#101d26" font-weight="bold">{html.escape(title)}</text>')
        parts.append(f'<rect x="{px0}" y="{py0}" width="{px1 - px0}" height="{py1 - py0}" fill="#faf9f4" stroke="#d9dcd7"/>')

        def mx(s: float) -> float:
            return px0 + (s / total_steps) * (px1 - px0)

        def my(v: float) -> float:
            return py1 - v * (py1 - py0)

        for frac in (0.0, 0.5, 1.0):
            yy = my(frac)
            parts.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="#e3e6e0" stroke-width="1"/>')
            parts.append(f'<text x="{px0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="JetBrains Mono,monospace" font-size="10" fill="#4e6067">{int(frac * 100)}%</text>')
        for k in (0, 200, 400, 600):
            xx = mx(k * 1000.0)
            parts.append(f'<text x="{xx:.1f}" y="{py1 + 16}" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10" fill="#4e6067">{k}k</text>')

        for m in sac_methods:
            m_runs = [r for r in t_runs if r["summary"]["method"] == m]
            arr = _interp_curves(m_runs, "eval_success", grid_x)
            mean_v = arr.mean(axis=0)
            sem_v = arr.std(axis=0) / np.sqrt(max(1, arr.shape[0]))
            hi = np.clip(mean_v + sem_v, 0.0, 1.0)
            lo = np.clip(mean_v - sem_v, 0.0, 1.0)
            st = METHOD_STYLE[m]
            poly_pts = " ".join(f"{mx(x):.1f},{my(y):.1f}" for x, y in zip(grid_x, hi)) + " " + " ".join(
                f"{mx(x):.1f},{my(y):.1f}" for x, y in zip(reversed(grid_x), reversed(lo))
            )
            line_pts = " ".join(f"{mx(x):.1f},{my(y):.1f}" for x, y in zip(grid_x, mean_v))
            dash = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
            parts.append(f'<polygon points="{poly_pts}" fill="{st["color"]}" fill-opacity="0.13"/>')
            parts.append(f'<polyline fill="none" stroke="{st["color"]}" stroke-width="2.4"{dash} points="{line_pts}"/>')

        badge_col = "#b83b28" if "BEFORE" in title else "#006e68"
        parts.append(f'<text x="{px1 - 8}" y="{py0 + 18}" text-anchor="end" font-family="JetBrains Mono,monospace" font-size="10.5" fill="{badge_col}" font-weight="bold">{html.escape(note)}</text>')

    # Legend
    parts.append("""
      <g font-family="Liberation Sans,Arial,sans-serif" font-size="11.5" fill="#101d26">
        <line x1="210" y1="272" x2="236" y2="272" stroke="#d97706" stroke-width="2.4" stroke-dasharray="5 4"/>
        <text x="242" y="276">SAC (uniform replay)</text>
        <line x1="416" y1="272" x2="442" y2="272" stroke="#0284c7" stroke-width="2.4" stroke-dasharray="7 3 2 3"/>
        <text x="448" y="276">SAC + RND (fresh)</text>
        <line x1="600" y1="272" x2="626" y2="272" stroke="#0369a1" stroke-width="2.6"/>
        <text x="632" y="276">SAC + RND + Success Replay</text>
      </g>
    """)
    parts.append("</svg>")
    return "\n".join(parts)


def _html_table(v2: dict, task: str) -> str:
    t_runs = [r["summary"] for r in v2["runs"] if r["summary"]["task"] == task]
    rows_html = []
    for m in v2["methods"]:
        ms = [s for s in t_runs if s["method"] == m]
        n = len(ms)
        disc_n = sum(1 for s in ms if s["discovered"])
        conv_n = sum(1 for s in ms if s["converted_80"])
        coll_n = sum(1 for s in ms if s["collapsed"])
        med_1st = _fmt_k([float(s["steps_to_first_success"]) for s in ms])
        med_d80 = _fmt_k([float(s["steps_from_discovery_to_80"]) for s in ms])
        med_w80 = _fmt_int([float(s["successes_before_eval_80"]) for s in ms])
        peak = float(np.mean([float(s["peak_eval_success"]) for s in ms]))
        last3 = float(np.mean([float(s["last3_eval_success"]) for s in ms]))
        dist = 100.0 * float(np.mean([float(s["late_distractor_rate"]) for s in ms]))
        intr = float(np.mean([float(s["late_intrinsic_mean"]) for s in ms]))
        st = METHOD_STYLE[m]
        row_cls = ' class="winner"' if m == "ppo_rnd" else ""
        coll_cls = ' class="num warn"' if coll_n > 0 else ' class="num"'
        dist_cls = ' class="num warn"' if (conv_n == n and dist >= 5.0) else ' class="num"'
        rows_html.append(
            f"<tr{row_cls}>"
            f'<td><span class="swatch" style="background:{st["color"]}"></span>{html.escape(st["label"])}</td>'
            f'<td class="num">{disc_n}/{n}</td>'
            f'<td class="num">{med_1st}</td>'
            f'<td class="num">{conv_n}/{n}</td>'
            f'<td class="num">{med_d80}</td>'
            f'<td class="num">{med_w80}</td>'
            f'<td class="num">{peak:.2f}</td>'
            f'<td class="num"><strong>{last3:.2f}</strong></td>'
            f"<td{coll_cls}>{coll_n}/{n}</td>"
            f"<td{dist_cls}>{dist:.1f}%</td>"
            f'<td class="num">{intr:.4f}</td>'
            f"</tr>"
        )
    return (
        '<div class="table-wrap"><table><thead><tr>'
        "<th>Method</th><th class='num'>Disc.</th><th class='num'>1st Win</th>"
        "<th class='num'>Conv. ≥80%</th><th class='num'>ΔSteps→80%</th><th class='num'>Wins→80%</th>"
        "<th class='num'>Peak</th><th class='num'>Final (last 3)</th><th class='num'>Collapses</th>"
        "<th class='num'>Late Distr.</th><th class='num'>Late Intr.</th>"
        "</tr></thead><tbody>"
        + "\n".join(rows_html)
        + "</tbody></table></div>"
    )


def _svg_randomized_results(rand: dict) -> str:
    """Two-row figure: Row 1 randomized learning curves (4-step & 5-step); Row 2 intrinsic bonus decay (showing Gated RE3 shutting off to 0)."""
    W, H = 960, 560
    total_steps = int(rand["total_env_steps"])
    grid_x = np.linspace(0, total_steps, 60)
    tasks = [
        ("unlock_open_pick_place", "A · RANDOMIZED 4-STEP (85.9% open-loop oracle)", 66, 456, 0.859),
        ("double_lock_pick_place", "B · RANDOMIZED 5-STEP (65.6% open-loop oracle)", 538, 928, 0.656),
    ]
    # Top row: eval success (y in 54..242), Bottom row: intrinsic bonus (y in 312..474)
    py0, py1 = 54, 242
    iy0, iy1 = 312, 474
    max_intr = 0.12

    parts = [
        f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Randomized-layout learning curves and intrinsic bonus attenuation">',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
    ]

    for task, title, px0, px1, oracle in tasks:
        t_runs = [r for r in rand["runs"] if r["summary"]["task"] == task]
        parts.append(f'<text x="{px0}" y="34" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11.2" fill="#101d26" font-weight="bold">{html.escape(title)}</text>')
        parts.append(f'<rect x="{px0}" y="{py0}" width="{px1 - px0}" height="{py1 - py0}" fill="#faf9f4" stroke="#d9dcd7"/>')

        def mx(s: float) -> float:
            return px0 + (s / total_steps) * (px1 - px0)

        def my(v: float) -> float:
            return py1 - v * (py1 - py0)

        for frac in (0.0, 0.25, 0.50, 0.75, 1.0):
            yy = my(frac)
            parts.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="#e3e6e0" stroke-width="1"/>')
            parts.append(f'<text x="{px0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" fill="#4e6067">{int(frac * 100)}%</text>')
        # Open-loop oracle line
        oy = my(oracle)
        parts.append(f'<line x1="{px0}" y1="{oy:.1f}" x2="{px1}" y2="{oy:.1f}" stroke="#006e68" stroke-width="1.2" stroke-dasharray="4 3"/>')
        parts.append(f'<text x="{px1 - 4}" y="{oy - 9:.1f}" text-anchor="end" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="9.2" fill="#006e68">open-loop oracle ({int(round(oracle * 100))}%)</text>')

        for k in (0, 200, 400, 600):
            xx = mx(k * 1000.0)
            parts.append(f'<text x="{xx:.1f}" y="{py1 + 15}" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" fill="#4e6067">{k}k</text>')

        parts.append(f'<line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" stroke="#101d26" stroke-width="1.2"/>')
        parts.append(f'<line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py1}" stroke="#101d26" stroke-width="1.2"/>')

        for m in rand["methods"]:
            m_runs = [r for r in t_runs if r["summary"]["method"] == m]
            arr = _interp_curves(m_runs, "eval_success", grid_x)
            mean_v = arr.mean(axis=0)
            sem_v = arr.std(axis=0) / np.sqrt(max(1, arr.shape[0]))
            hi = np.clip(mean_v + sem_v, 0.0, 1.0)
            lo = np.clip(mean_v - sem_v, 0.0, 1.0)
            st = METHOD_STYLE[m]
            poly_pts = " ".join(f"{mx(x):.1f},{my(y):.1f}" for x, y in zip(grid_x, hi)) + " " + " ".join(
                f"{mx(x):.1f},{my(y):.1f}" for x, y in zip(reversed(grid_x), reversed(lo))
            )
            line_pts = " ".join(f"{mx(x):.1f},{my(y):.1f}" for x, y in zip(grid_x, mean_v))
            dash = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
            sw = "2.7" if m in ("ppo_episodic_gated", "ppo_rnd") else "1.9"
            parts.append(f'<polygon points="{poly_pts}" fill="{st["color"]}" fill-opacity="0.10"/>')
            parts.append(f'<polyline fill="none" stroke="{st["color"]}" stroke-width="{sw}"{dash} points="{line_pts}"/>')

        # Bottom row: intrinsic bonus per macro-step
        intr_title = "C · INTRINSIC BONUS (4-STEP RANDOMIZED)" if "unlock" in task else "D · INTRINSIC BONUS (5-STEP RANDOMIZED)"
        parts.append(f'<text x="{px0}" y="294" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11.2" fill="#4e6067" font-weight="bold">{intr_title}</text>')
        parts.append(f'<rect x="{px0}" y="{iy0}" width="{px1 - px0}" height="{iy1 - iy0}" fill="#faf9f4" stroke="#d9dcd7"/>')

        def imy(v: float) -> float:
            return iy1 - (min(v, max_intr) / max_intr) * (iy1 - iy0)

        for v in (0.0, 0.04, 0.08, 0.12):
            yy = imy(v)
            parts.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="#e3e6e0" stroke-width="1"/>')
            parts.append(f'<text x="{px0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" fill="#4e6067">{v:.2f}</text>')
        for k in (0, 200, 400, 600):
            xx = mx(k * 1000.0)
            parts.append(f'<text x="{xx:.1f}" y="{iy1 + 15}" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" fill="#4e6067">{k}k</text>')

        parts.append(f'<line x1="{px0}" y1="{iy1}" x2="{px1}" y2="{iy1}" stroke="#101d26" stroke-width="1.2"/>')
        parts.append(f'<line x1="{px0}" y1="{iy0}" x2="{px0}" y2="{iy1}" stroke="#101d26" stroke-width="1.2"/>')

        for m in ("ppo_episodic", "ppo_episodic_gated", "ppo_rnd_batchnorm", "ppo_rnd", "ppo_noveld", "sac_rnd_suc"):
            m_runs = [r for r in t_runs if r["summary"]["method"] == m]
            if not m_runs:
                continue
            arr = _interp_curves(m_runs, "intrinsic_mean", grid_x)
            mean_v = arr.mean(axis=0)
            st = METHOD_STYLE[m]
            line_pts = " ".join(f"{mx(x):.1f},{imy(y):.1f}" for x, y in zip(grid_x, mean_v))
            dash = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
            sw = "2.6" if m in ("ppo_episodic_gated", "ppo_rnd") else "2.0"
            parts.append(f'<polyline fill="none" stroke="{st["color"]}" stroke-width="{sw}"{dash} points="{line_pts}"/>')

    # Legend (2 neat rows of 5 items)
    leg_y0 = 514
    col_w = 184
    for idx, m in enumerate(rand["methods"]):
        row = idx // 5
        col = idx % 5
        lx = 26 + col * col_w
        ly = leg_y0 + row * 22
        st = METHOD_STYLE[m]
        dash = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
        parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="{st["color"]}" stroke-width="2.5"{dash}/>')
        parts.append(f'<text x="{lx + 28}" y="{ly + 4}" font-family="Liberation Sans,Arial,sans-serif" font-size="11.2" fill="#101d26">{html.escape(st["short"])}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _html_randomized_table(rand: dict, task: str, solved_thresh: float) -> str:
    t_runs = [r for r in rand["runs"] if r["summary"]["task"] == task]
    rows_html = []
    for m in rand["methods"]:
        mr = [r for r in t_runs if r["summary"]["method"] == m]
        ms = [r["summary"] for r in mr]
        n = len(ms)
        disc_n = sum(1 for s in ms if s["discovered"])
        solv_n = sum(1 for s in ms if float(s["peak_eval_success"]) >= solved_thresh)
        med_1st = _fmt_k([float(s["steps_to_first_success"]) for s in ms])
        d_steps = []
        for r in mr:
            f = float(r["summary"]["steps_to_first_success"])
            if np.isnan(f):
                continue
            for pt in r["history"]:
                if float(pt["eval_success"]) >= solved_thresh:
                    d_steps.append(max(0.0, float(pt["env_steps"]) - f))
                    break
        med_ds = _fmt_k(d_steps)
        peak = float(np.mean([float(s["peak_eval_success"]) for s in ms]))
        last3 = float(np.mean([float(s["last3_eval_success"]) for s in ms]))
        dist = 100.0 * float(np.mean([float(s["late_distractor_rate"]) for s in ms]))
        intr = float(np.mean([float(s["late_intrinsic_mean"]) for s in ms]))
        st = METHOD_STYLE[m]
        row_cls = ' class="winner"' if m in ("ppo_episodic_gated", "ppo_rnd") else ""
        dist_cls = ' class="num warn"' if (solv_n == n and dist >= 3.0) else ' class="num"'
        rows_html.append(
            f"<tr{row_cls}>"
            f'<td><span class="swatch" style="background:{st["color"]}"></span>{html.escape(st["label"])}</td>'
            f'<td class="num">{disc_n}/{n}</td>'
            f'<td class="num">{med_1st}</td>'
            f'<td class="num">{solv_n}/{n}</td>'
            f'<td class="num">{med_ds}</td>'
            f'<td class="num">{peak:.2f}</td>'
            f'<td class="num"><strong>{last3:.2f}</strong></td>'
            f"<td{dist_cls}>{dist:.1f}%</td>"
            f'<td class="num">{intr:.4f}</td>'
            f"</tr>"
        )
    gate_pct = int(round(solved_thresh * 100))
    return (
        '<div class="table-wrap"><table><thead><tr>'
        f"<th>Method</th><th class='num'>Disc.</th><th class='num'>1st Win</th>"
        f"<th class='num'>Solved ≥{gate_pct}%</th><th class='num'>ΔSteps→{gate_pct}%</th>"
        "<th class='num'>Peak</th><th class='num'>Final (last 3)</th>"
        "<th class='num'>Late Distr.</th><th class='num'>Late Intr.</th>"
        "</tr></thead><tbody>"
        + "\n".join(rows_html)
        + "</tbody></table></div>"
    )


def build_explainer(
    stage1_path: Path,
    v1_path: Path,
    v2_path: Path,
    rand_path: Path,
    out_html: Path,
) -> Path:
    stage1 = json.loads(stage1_path.read_text())
    v1 = json.loads(v1_path.read_text())
    v2 = json.loads(v2_path.read_text())
    rand = json.loads(rand_path.read_text())

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mini-Workbench · Sparse Compositional Exploration Explainer</title>
<style>
:root {{
  --paper:#f8f7f1;
  --card:#ffffff;
  --ink:#101d26;
  --muted:#4e6067;
  --rule:#ccd1cc;
  --sea:#006e68;
  --sea-soft:#e6f3f1;
  --gold:#ffd649;
  --gold-soft:#fbf4d7;
  --warn:#b83b28;
  --warn-soft:#fbece9;
  --night:#101922;
  --mono:"JetBrains Mono","Liberation Mono",monospace;
  --serif:"Times New Roman","Liberation Serif",serif;
}}
* {{box-sizing:border-box}}
body {{margin:0;background:var(--paper);color:var(--ink);font:16px/1.6 "Liberation Sans","Helvetica Neue",Arial,sans-serif}}
.wrap {{width:min(93%,1160px);margin:auto}}
a {{color:var(--sea);text-underline-offset:.2em;text-decoration-thickness:1px}}
h1,h2,h3,h4,p,figure {{margin:0}}
h1,h2 {{font:normal clamp(30px,3.4vw,48px)/1.06 var(--serif);letter-spacing:-.028em;text-wrap:balance}}
h1 {{font-size:clamp(40px,4.5vw,60px);line-height:1.0}}
h1 em {{font-style:normal;background:linear-gradient(transparent 74%,var(--gold) 74% 91%,transparent 91%)}}
h2 {{margin-bottom:12px}}
h3 {{font-size:17.5px;line-height:1.3;letter-spacing:-.015em;margin-bottom:8px}}
p+p {{margin-top:.85em}}
ul {{margin:10px 0 0;padding-left:20px}}
li {{margin:5px 0}}
code {{font:13px/1.4 var(--mono);background:#ecebe3;padding:2px 5px;border-radius:3px}}
.kicker,small,figcaption {{font:12px/1.5 var(--mono);letter-spacing:.03em}}
.kicker {{display:flex;align-items:center;gap:12px;color:var(--sea);text-transform:uppercase;letter-spacing:.09em;font-weight:bold;margin-bottom:10px}}
.kicker:before {{content:"";width:28px;height:2px;background:currentColor}}
.muted {{color:var(--muted)}}
header {{border-bottom:1px solid var(--ink);padding:15px 0;position:sticky;top:0;background:rgba(248,247,241,.96);backdrop-filter:blur(6px);z-index:10}}
header .wrap,nav {{display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap}}
.brand {{font-size:16.5px;font-weight:bold;letter-spacing:-.03em}}
.brand span {{font-weight:normal;border-left:1px solid var(--rule);padding-left:12px;margin-left:10px;color:var(--muted)}}
nav a {{color:var(--ink);text-decoration:none;font-size:13px}}
nav a:hover {{color:var(--sea);text-decoration:underline}}
.hero {{padding:36px 0 32px;border-bottom:1px solid var(--rule)}}
.hero-grid {{display:grid;grid-template-columns:1.25fr 1fr;gap:30px;align-items:end}}
.lead {{font-size:17.5px;line-height:1.5;color:#273842;margin-top:14px}}
.summary-box {{background:var(--card);border:1px solid var(--rule);border-left:4px solid var(--sea);padding:16px 18px;border-radius:4px}}
.summary-box li {{font-size:14px}}
section {{padding:40px 0;border-bottom:1px solid var(--rule);scroll-margin-top:76px}}
.grid-2 {{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:18px}}
.grid-3 {{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-top:18px}}
.card {{background:var(--card);border:1px solid var(--rule);border-radius:6px;padding:18px 20px}}
.card.bad {{border-top:3px solid var(--warn)}}
.card.good {{border-top:3px solid var(--sea)}}
.card.note {{border-top:3px solid #c58b00}}
.badge {{display:inline-block;font:11px/1.2 var(--mono);text-transform:uppercase;letter-spacing:.08em;padding:3px 7px;border-radius:3px;margin-bottom:8px;font-weight:bold}}
.badge.bad {{background:var(--warn-soft);color:var(--warn)}}
.badge.good {{background:var(--sea-soft);color:var(--sea)}}
.badge.note {{background:var(--gold-soft);color:#6e5700}}
.metrics {{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-top:22px}}
.metric {{background:var(--card);border:1px solid var(--rule);border-radius:6px;padding:14px 16px}}
.metric strong {{display:block;font:normal 28px/1.08 var(--serif);letter-spacing:-.02em;margin:4px 0}}
.metric strong.bad {{color:var(--warn)}}
.metric strong.good {{color:var(--sea)}}
figure {{margin-top:18px;background:var(--card);border:1px solid var(--rule);border-radius:6px;padding:16px}}
figcaption {{color:var(--muted);margin-top:10px}}
svg {{width:100%;height:auto;display:block}}
.toolbar {{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:12px}}
.toolbar span {{font:bold 11.5px/1 var(--mono);color:var(--muted);text-transform:uppercase;margin-right:4px}}
.toolbar button {{font:12.5px/1.2 var(--mono);padding:6px 11px;border-radius:4px;border:1px solid var(--rule);background:#faf9f4;color:var(--ink);cursor:pointer}}
.toolbar button.active {{background:var(--ink);color:#ffffff;border-color:var(--ink)}}
.table-wrap {{overflow-x:auto;margin-top:16px}}
table {{width:100%;border-collapse:collapse;font-size:13.5px;background:var(--card);border:1px solid var(--rule);font-variant-numeric:tabular-nums}}
th,td {{text-align:left;padding:8px 10px;border-bottom:1px solid var(--rule);white-space:nowrap}}
th {{background:#f0efe7;font:bold 11px/1.3 var(--mono);text-transform:uppercase;letter-spacing:.04em;color:#334155}}
th.num,td.num {{text-align:right}}
td.warn {{color:var(--warn);font-weight:bold}}
tr.winner {{background:#edf8f6}}
.swatch {{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:7px;vertical-align:-1px}}
.callout {{margin-top:18px;padding:15px 18px;border-radius:6px;background:var(--gold-soft);border:1px solid #dfd3a4;font-size:14.5px}}
.callout.sea {{background:var(--sea-soft);border-color:#a8d5cf}}
footer {{padding:24px 0 42px;font-size:13px;color:var(--muted)}}
@media (max-width:860px) {{
  .hero-grid,.grid-2,.grid-3,.metrics {{grid-template-columns:1fr}}
}}
</style>
</head>
<body>

<header>
  <div class="wrap">
    <div class="brand">Mini-Workbench RL <span>Sparse Compositional Exploration · 25 Dec 2026</span></div>
    <nav>
      <a href="#setup">0. Workbench</a>
      <a href="#rnd">1. How RND Works</a>
      <a href="#curves">2. Success Curves</a>
      <a href="#bottlenecks">3. Three Bottlenecks</a>
      <a href="#hacking">4. Reward Hacking</a>
      <a href="#sac">5. On- vs Off-Policy</a>
      <a href="#randomized">6. Randomized Layouts</a>
      <a href="#takeaways">7. Takeaways</a>
    </nav>
  </div>
</header>

<main class="wrap">
  <div class="hero">
    <div class="kicker">Fast Compositional-Skill Testbed · 100-Run Local Study</div>
    <div class="hero-grid">
      <div>
        <h1>Composing atomic skills under <em>sparse rewards</em></h1>
        <p class="lead">
          Once a policy has basic manipulation "common sense" (opening drawers, flipping switches,
          picking and placing objects), what exploration and credit-assignment methods let it solve
          unseen 4–5 step chains with <strong>terminal-success-only reward</strong>—without collapsing
          or reward-hacking intrinsic bonuses?
        </p>
      </div>
      <div class="summary-box">
        <div class="badge good">Headline Result · 5 Seeds × 10 Methods × 2 Chains</div>
        <ul>
          <li><strong>Atomic prior is decisive:</strong> Scratch PPO gets <strong>0/10</strong> discovery; Stage 1 transfer unlocks <strong>10/10</strong> (1.00 eval).</li>
          <li><strong>Decaying RND wins cleanly:</strong> <strong>10/10</strong> solved, <strong>1.00</strong> final eval, <strong>0</strong> collapses, <strong>0.0%</strong> late distractors.</li>
          <li><strong>Non-decaying curiosity hacks distractors:</strong> Batch-norm RND (13.3%) and RE3 (20.7%) keep chasing novelty; RE3 suffers 3/10 collapses.</li>
          <li><strong>SIL fixes conversion, not discovery:</strong> Converts 3/3 discovered 5-step seeds (vs. 1/3 for plain PPO) in a median of 5 wins.</li>
        </ul>
      </div>
    </div>

    <div class="metrics">
      <div class="metric">
        <small>Vectorized Throughput</small>
        <strong class="good">1.45M / sec</strong>
        <small class="muted">100 runs (60M steps) in 2m 45s locally</small>
      </div>
      <div class="metric">
        <small>Scratch vs. Decaying RND</small>
        <strong class="good">0/10 → 10/10</strong>
        <small class="muted">Seeds solved across 4- &amp; 5-step chains</small>
      </div>
      <div class="metric">
        <small>5-Step Random Discovery</small>
        <strong class="bad">0.015%</strong>
        <small class="muted">3 / 20,000 eps (~1 in 6,667 episodes)</small>
      </div>
      <div class="metric">
        <small>Decaying RND Attenuation</small>
        <strong class="good">300× decay</strong>
        <small class="muted">0.066 → 0.0001 vs. BN flat at 0.055</small>
      </div>
    </div>
  </div>

  <!-- SECTION 0: SETUP -->
  <section id="setup">
    <div class="kicker">Section 0 · Environment &amp; Two-Stage Protocol</div>
    <h2>A fast 2D workbench that isolates exploration from memory</h2>
    <p>
      Every scene element is fully observable in a 25-dim Markovian state vector whenever physically
      exposed (hidden drawer contents are masked to zero until the drawer slides open). Because each
      prerequisite leaves a persistent visible mark (switch LED, slider bolt, open drawer, held block),
      optimal policies need <strong>zero recurrent memory</strong>—letting us study pure exploration,
      credit assignment, and retention in minutes on CPU.
    </p>
    <figure>
      {_svg_workbench_diagram()}
      <figcaption><strong>Left:</strong> Initial locked state—pulling the drawer handle resists at <code>d ≤ 0.06</code> while Switch B and the Block remain occluded. <strong>Right:</strong> Solving <code>double_lock_pick_place</code> requires flipping Switch A, sliding the bolt right, opening the drawer, grasping the revealed block, and releasing it inside the Goal Tray (+1.0 terminal reward only).</figcaption>
    </figure>

    <figure>
      {_svg_stage1_bars(stage1)}
      <figcaption><strong>Stage 1 pretraining:</strong> One continuous MLP policy (<code>obs + skill_one_hot → (dx, dy, grip)</code>) trained for 4.1M steps (98.5 s) with per-skill advantage normalization and goal-maintenance episodes. Mean 16-tick atomic success is <strong>92.7%</strong>; chained oracle execution scores <strong>100.0%</strong> (128/128) on both 4-step and 5-step Stage 2 tasks.</figcaption>
    </figure>
  </section>

  <!-- SECTION 1: HOW RND WORKS -->
  <section id="rnd">
    <div class="kicker">Section 1 · Curiosity Mechanics</div>
    <h2>How RND works—and why normalization decides whether it decays</h2>
    <p>
      <strong>Random Network Distillation (RND)</strong> pairs a <em>frozen random target</em> network
      <code>f(s')</code> with a <em>trainable predictor</em> <code>f̂(s')</code>. Frequently visited states
      receive many MSE updates so prediction error <code>e(s') = ‖f̂(s') − f(s')‖²</code> falls ~300×,
      while novel states (unlocking the drawer, revealing the block) spike. Crucially, there is
      <strong>no manual decay schedule</strong>—decay only survives if you divide by a fixed scale
      instead of re-standardizing every rollout batch.
    </p>
    <figure>
      {_svg_rnd_diagram(v2)}
      <figcaption><strong>Left:</strong> Identical RND networks diverge solely at normalization—dividing by initial <code>rms₀</code> passes the 300× MSE drop straight through, whereas batch standardization <code>(e − μ_batch) / σ_batch</code> cancels the decay out. <strong>Right:</strong> Actual measured bonuses over 600k steps on 5-step <code>double_lock_pick_place</code> (5-seed mean). Episodic RE3 resets every episode and stays flat at <code>~0.11</code>.</figcaption>
    </figure>
  </section>

  <!-- SECTION 2: LEARNING CURVES -->
  <section id="curves">
    <div class="kicker">Section 2 · Success Rate Trajectories</div>
    <h2>Greedy evaluation success across 4-step and 5-step sparse chains</h2>
    <p>
      Each curve plots deterministic greedy evaluation success (64 held-out starts, mean ± SEM across
      5 seeds) against exact <strong>continuous environment steps</strong>. Use the filter buttons to
      isolate method families.
    </p>
    <figure>
      <div class="toolbar" id="curve-filters">
        <span>Highlight:</span>
        <button class="active" data-filter="all">All 10 methods</button>
        <button data-filter="curiosity">PPO + Curiosity</button>
        <button data-filter="ppo">Plain PPO vs. SIL</button>
        <button data-filter="sac">Off-Policy SAC</button>
      </div>
      {_svg_learning_curves(v2)}
      <figcaption><strong>Left (4-step, 0.32% random prior):</strong> All PPO transfer methods and bounded <code>SAC + RND</code> reach 100%, while <code>Scratch PPO</code> stays at 0% and non-decaying <code>RE3</code> / <code>RND (BN)</code> dip late. <strong>Right (5-step, 0.015% random prior):</strong> Only curiosity-guided PPO solves 5/5 reliably; plain PPO collapses back after rare wins (0.20 final), SIL lifts conversion to 3/5, and single-Q SAC stalls on 5-step discovery (1/5).</figcaption>
    </figure>
  </section>

  <!-- SECTION 3: THREE BOTTLENECKS -->
  <section id="bottlenecks">
    <div class="kicker">Section 3 · Bottleneck Decomposition</div>
    <h2>Separating Discovery, Credit Assignment, and Retention</h2>
    <p>
      A single final score hides <em>why</em> a method failed. Below we split every run into:
      (1) <strong>Discovery</strong> (did it ever finish once, and how fast?),
      (2) <strong>Credit Assignment</strong> (how reliably and in how many wins did it convert to ≥80% eval?), and
      (3) <strong>Retention</strong> (did it keep peak performance through the end without collapsing?).
    </p>

    <figure>
      {_svg_bottlenecks(v2, "unlock_open_pick_place", "TASK 1 · 4-STEP CHAIN: unlock_open_pick_place (5 SEEDS, 600K STEPS)")}
      <figcaption><strong>Annotations:</strong> Col 1 right label = median continuous steps to 1st win; Col 2 right label = median cumulative training wins before crossing 80% eval; Col 3 top pale bar = Peak eval, bottom solid bar = Final (last 3) eval, red <code>−k</code> = collapse count.</figcaption>
    </figure>
    {_html_table(v2, "unlock_open_pick_place")}

    <figure style="margin-top:26px">
      {_svg_bottlenecks(v2, "double_lock_pick_place", "TASK 2 · 5-STEP CHAIN: double_lock_pick_place (5 SEEDS, 600K STEPS)")}
      <figcaption><strong>Annotations:</strong> Col 1 right label = median continuous steps to 1st win; Col 2 right label = median cumulative training wins before crossing 80% eval; Col 3 top pale bar = Peak eval, bottom solid bar = Final (last 3) eval, red <code>−k</code> = collapse count.</figcaption>
    </figure>
    {_html_table(v2, "double_lock_pick_place")}

    <div class="callout sea">
      <strong>Cleanest isolation in the dataset:</strong> On 5-step <code>double_lock_pick_place</code>,
      plain <code>PPO</code> and <code>PPO + SIL</code> share the exact same Discovery (<strong>3/5 seeds</strong>,
      median 108k steps). Plain PPO discarded rare wins on 2 of those 3 seeds (converting only 1/5),
      whereas <code>PPO + SIL</code> converted <strong>3/3 discovered seeds</strong> in a median of just
      <strong>5 training wins</strong>—proving SIL solves Credit Assignment cleanly, while curiosity is still
      required to solve Discovery on the remaining 2/5 seeds.
    </div>
  </section>

  <!-- SECTION 4: DISTRACTOR HACKING & 100-SEED MATRIX -->
  <section id="hacking">
    <div class="kicker">Section 4 · Retention &amp; Reward Hacking</div>
    <h2>Non-decaying bonuses keep poking distractors—and all 100 seeds at a glance</h2>
    <p>
      Because the 4-step chain runs for 6 macro-steps (leaving 2 spare slots), any intrinsic bonus
      that fails to decay pays the policy to detour through task-irrelevant fixtures (Button C, Slider,
      Switch B) before finishing—or even instead of finishing.
    </p>
    <figure>
      {_svg_distractor_and_seed_matrix(v2)}
      <figcaption><strong>Left:</strong> Late-training distractor invocation during greedy eval (top solid bar = 4-step where 2 spare macro-steps allow detours; bottom pale bar = 5-step). <code>PPO + RND (decaying)</code> drops to <strong>0.0%</strong>, while <code>RND (batch-norm)</code> stays at <strong>13.3%</strong> and <code>Episodic RE3</code> hits <strong>20.7%</strong>. <strong>Right:</strong> Complete 100-run outcome matrix—only <code>PPO + RND (decaying)</code> achieves 10/10 green checkmarks across both tasks.</figcaption>
    </figure>
  </section>

  <!-- SECTION 5: ON-POLICY VS OFF-POLICY SAC -->
  <section id="sac">
    <div class="kicker">Section 5 · Off-Policy Deep Dive</div>
    <h2>Discrete SAC: fixing auto-α collapse vs. the 5-step discovery gap</h2>
    <p>
      Our first sweep exposed a subtle Discrete-SAC retention failure: when target entropy was set to
      <code>0.65 · log(K)</code> with uncapped <code>α ≤ 1.0</code>, solving the task drove entropy down,
      which caused automatic tuning to ramp <code>α → 1.0</code>—making the entropy bonus
      (<code>~7.5</code> over an episode) overpower the <code>+1.0</code> sparse terminal reward and
      triggering <strong>7/10 collapses</strong>. Bounding <code>α in [0.015, 0.08]</code> eliminated
      every collapse on 4-step!
    </p>
    <figure>
      {_svg_sac_comparison(v1, v2)}
      <figcaption><strong>Left (v1):</strong> Uncapped auto-<code>α</code> learns 4-step then collapses as <code>α → 1.0</code>. <strong>Right (v2):</strong> Bounded <code>α ≤ 0.08</code> retains <strong>1.00</strong> cleanly on 5/5 seeds for both <code>SAC + RND</code> and <code>SAC + RND + SucReplay</code>, with success-boosted replay cutting conversion steps by 38% (43k vs. 69k) and wins by 63% (75 vs. 202).</figcaption>
    </figure>

    <div class="grid-2">
      <div class="card good">
        <div class="badge good">Where Off-Policy Shined</div>
        <h3>Fast conversion on 4-step with fresh RND + Success Replay</h3>
        <p>Recomputing decayed RND bonuses <em>at sample time</em> (instead of storing stale early bonuses in the replay buffer) let <code>SAC + RND + SucReplay</code> reach 5/5 (1.00 final, 0 collapses) in 43k post-discovery steps.</p>
      </div>
      <div class="card bad">
        <div class="badge bad">Where Off-Policy Lagged</div>
        <h3>5-step Discovery bottleneck (1/5 vs. 5/5 for PPO + RND)</h3>
        <p>Folding unnormalized <code>r_int</code> into the same Q-network as <code>r_ext</code> under low-entropy updates caused single-Q SAC to greedily exploit early novelty pockets (22% distractors) before reaching the 5-step frontier. Decoupled intrinsic Q-heads are queued in <code>TODO.md</code>.</p>
      </div>
    </div>
  </section>

  <!-- SECTION 6: RANDOMIZED LAYOUTS -->
  <section id="randomized">
    <div class="kicker">Section 6 · Moving the Cabinet, Switches &amp; Tray Every Episode</div>
    <h2>Randomized fixture layouts across both stages</h2>
    <p>
      To test whether global Decaying RND breaks when every episode has a brand-new workbench
      geometry (mirroring moved cabinets/trays on SO-101), we randomized all five fixture stations
      per episode across collision-free zones (<code>OBS_DIM = 31</code>) in <strong>both</strong>
      Stage 1 (900 updates, per-skill readout, 84.5% mean 16-tick success) and Stage 2 (100 runs,
      5 seeds × 10 methods × 2 chains), adding two hybrid bonuses: <strong>Success-Gated RE3</strong>
      (<code>clip(1 − rolling_sr / 0.50, 0, 1)</code>) and <strong>Decaying NovelD</strong>
      (<code>max(0, norm_rnd(s') − 0.6·norm_rnd(s)) × ep_novelty</code>).
    </p>
    <figure>
      {_svg_randomized_results(rand)}
      <figcaption><strong>Top (A–B):</strong> Randomized-layout greedy eval success (5 seeds, mean ± SEM). Closed-loop Stage 2 policies beat the 65.6% open-loop 5-step oracle by retrying missed atomic skills (<code>Gated RE3</code> reaches <strong>0.68</strong> final). <strong>Bottom (C–D):</strong> Global <code>RND (decaying)</code> settles to a ~15× higher residual floor (<code>0.002</code> vs. <code>0.0001</code> fixed) yet still solves 5/5 cleanly; <code>Gated RE3</code> (magenta) surges early for fastest 5-step discovery (28k) then shuts itself off to <strong>0.0000</strong>.</figcaption>
    </figure>

    <h3 style="margin-top:24px">Randomized 4-Step: <code>unlock_open_pick_place</code> (85.9% open-loop oracle · 0.44% random prior)</h3>
    {_html_randomized_table(rand, "unlock_open_pick_place", 0.75)}

    <h3 style="margin-top:24px">Randomized 5-Step: <code>double_lock_pick_place</code> (65.6% open-loop oracle · 0.065% random prior)</h3>
    {_html_randomized_table(rand, "double_lock_pick_place", 0.55)}

    <div class="grid-3">
      <div class="card good">
        <div class="badge good">Decaying RND Survives</div>
        <h3>Neural RND generalizes across 10-dim pose shifts</h3>
        <p>Despite a higher late floor (<code>0.0017–0.0023</code> vs. <code>0.0001</code> fixed), <code>PPO + RND (decaying)</code> solved <strong>5/5</strong> on both randomized chains with <strong>0.0–0.6%</strong> distractors and 3.7–7.3× faster discovery than plain PPO.</p>
      </div>
      <div class="card good">
        <div class="badge good">Gated RE3 Shines</div>
        <h3>Fastest 5-step discovery + zero late bonus</h3>
        <p>Gating RE3 by rolling success kept its <strong>28k</strong> discovery speed, cut 4-step wins-to-80% by <strong>62%</strong> (151 vs. 393), cut 5-step distractors <strong>20×</strong> (0.2% vs. 4.1%), and hit the top 5-step final eval (<strong>0.68</strong>).</p>
      </div>
      <div class="card note">
        <div class="badge note">Decaying NovelD</div>
        <h3>Cancels layout floor cleanly</h3>
        <p>Subtracting <code>0.6·RND(s)</code> halved the late residual bonus (<code>0.0010–0.0014</code>) and achieved the fastest randomized 4-step discovery (<strong>21k</strong>) and conversion (<strong>41k</strong>, 39 wins), solving 10/10 seeds.</p>
      </div>
    </div>
  </section>

  <!-- SECTION 7: TAKEAWAYS -->
  <section id="takeaways">
    <div class="kicker">Section 7 · Takeaways for SO-101</div>
    <h2>What to port back to the robot arm</h2>
    <div class="grid-3">
      <div class="card good">
        <div class="badge good">1 · Curiosity</div>
        <h3>Fix normalization before tuning weights</h3>
        <p>Replace per-batch standardization with a fixed/running RMS scale (no mean subtraction) so RND genuinely decays to zero. If using RE3 episodic novelty for its ultra-fast discovery, gate or anneal it once rolling success crosses ~50%.</p>
      </div>
      <div class="card note">
        <div class="badge note">2 · Credit Assignment</div>
        <h3>Pair exploration with bounded success replay</h3>
        <p>On rare-win regimes, SIL converts almost every discovered seed in a handful of wins—preventing plain PPO from discarding lucky completions. Gate SIL off after high success to avoid late unclipped policy jitter.</p>
      </div>
      <div class="card good">
        <div class="badge good">3 · Pretraining</div>
        <h3>Train atomic skills for goal maintenance</h3>
        <p>Early-terminating Stage 1 skills broke composition (skills immediately dropped blocks or re-toggled switches when run past termination). Goal-maintenance episodes + per-skill advantage normalization raised oracle composition to 100%.</p>
      </div>
    </div>
  </section>
</main>

<footer>
  <div class="wrap">
    Generated directly from <code>outputs/mini_workbench/stage1/stage1_summary.json</code>,
    <code>outputs/mini_workbench/benchmark_v1/benchmark_results.json</code>, and
    <code>outputs/mini_workbench/benchmark_v2/benchmark_results.json</code> via
    <code>mini_workbench/build_explainer.py</code> · Summary data committed in
    <code>research/mini_workbench_v2.csv</code> and <code>research/mini_workbench.md</code>.
  </div>
</footer>

<script>
(() => {{
  const btns = document.querySelectorAll("#curve-filters button");
  const svg = document.getElementById("curves-svg");
  if (!svg) return;
  const series = svg.querySelectorAll(".series");
  const legends = svg.querySelectorAll(".legend-item");
  btns.forEach((btn) => {{
    btn.addEventListener("click", () => {{
      btns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const f = btn.dataset.filter;
      series.forEach((el) => {{
        const g = el.dataset.group;
        const show = f === "all" || g === f || (f === "ppo" && g === "scratch");
        el.style.opacity = show ? "1" : "0.10";
      }});
      legends.forEach((el) => {{
        const g = el.dataset.group;
        const show = f === "all" || g === f || (f === "ppo" && g === "scratch");
        el.style.opacity = show ? "1" : "0.25";
      }});
    }});
  }});
}})();
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc)
    return out_html


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Mini-Workbench HTML explainer.")
    parser.add_argument("--stage1", type=Path, default=Path("outputs/mini_workbench/stage1/stage1_summary.json"))
    parser.add_argument("--v1", type=Path, default=Path("outputs/mini_workbench/benchmark_v1/benchmark_results.json"))
    parser.add_argument("--v2", type=Path, default=Path("outputs/mini_workbench/benchmark_v2/benchmark_results.json"))
    parser.add_argument("--rand", type=Path, default=Path("outputs/mini_workbench/benchmark_rand_v1/benchmark_results.json"))
    parser.add_argument("--out", type=Path, default=Path("research/mini_workbench_explainer.html"))
    args = parser.parse_args()
    out = build_explainer(args.stage1, args.v1, args.v2, args.rand, args.out)
    print(f"Wrote {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
