"""Build the concise, graph-first HTML explainer for the Mini-Workbench study.

Generates ``research/mini_workbench_explainer.html`` directly from the saved
Stage 1 and Stage 2 benchmarks and the everyday wrist architecture fragment.
The recorded trace lives in research/everyday_capacity/trace.json.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np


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
    # Flat end-to-end continuous 9-slot methods
    "scratch_rnd": {"label": "Scratch + RND (decaying)", "short": "Scratch + RND", "color": "#64748b", "dash": "4 3", "group": "scratch"},
    "scratch_rnd_bn": {"label": "Scratch + RND (batch-norm)", "short": "Scratch + BN-RND", "color": "#94a3b8", "dash": "2 2", "group": "scratch"},
    "transfer_ppo": {"label": "Transfer PPO (slot 8 zero)", "short": "Transfer PPO", "color": "#1e293b", "dash": "", "group": "ppo"},
    "transfer_rnd_bn": {"label": "Transfer + BN-RND (ungated)", "short": "Trans. + BN-RND", "color": "#b83b28", "dash": "7 3 2 3", "group": "curiosity"},
    "transfer_rnd_bn_gated": {"label": "Transfer + Gated BN-RND", "short": "Trans. + Gated BN", "color": "#006e68", "dash": "", "group": "curiosity"},
    "transfer_rnd_bn_gated_sil": {"label": "Transfer + Gated BN-RND + SIL", "short": "Gated BN + SIL", "color": "#2f855a", "dash": "6 3", "group": "curiosity"},
    "transfer_rnd": {"label": "Transfer + RND (over-decayed)", "short": "Trans. + RND", "color": "#0284c7", "dash": "5 3", "group": "curiosity"},
    "transfer_rnd_slow": {"label": "Transfer + Slow-Fit RND (6.25%)", "short": "Slow-Fit RND", "color": "#0284c7", "dash": "", "group": "curiosity"},
    "transfer_re3_gated": {"label": "Transfer + Gated RE3", "short": "Trans. + Gated RE3", "color": "#b83280", "dash": "2 3", "group": "curiosity"},
    "transfer_rnd_sil": {"label": "Transfer + RND + SIL", "short": "Trans. + RND + SIL", "color": "#2f855a", "dash": "6 3", "group": "curiosity"},
    "transfer_go_explore": {"label": "Transfer + Go-Explore Archive", "short": "Go-Explore-lite", "color": "#b83b28", "dash": "7 3 2 3", "group": "curriculum"},
    "transfer_jumpstart_sil": {"label": "Transfer + Jump-Start + SIL", "short": "Jump-Start + SIL", "color": "#c58b00", "dash": "4 2", "group": "curriculum"},
    # Goal representation study
    "onehot": {"label": "One-Hot (opaque slot 8)", "short": "One-Hot (control)", "color": "#475569", "dash": "5 4", "group": "goal"},
    "goal_obs": {"label": "Goal Photo (raw g + HER)", "short": "Goal Photo + HER", "color": "#0284c7", "dash": "", "group": "goal"},
    "goal_substate": {"label": "Sparse Substate Mask (terminal)", "short": "Sparse Mask (term.)", "color": "#b83b28", "dash": "7 3 2 3", "group": "goal"},
    "goal_contrastive": {"label": "Contrastive HILP (φ(g)−φ(s))", "short": "Contrastive HILP", "color": "#006e68", "dash": "", "group": "goal"},
    "goal_exemplar": {"label": "Exemplar Stats (μ−s, σ of 16)", "short": "Exemplar (K=16)", "color": "#c58b00", "dash": "4 2", "group": "goal"},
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
    return f"{np.median(arr) / 1000.0:.0f}k" if arr else "—"


def _fmt_int(vals: list[float]) -> str:
    arr = [v for v in vals if not np.isnan(v)]
    return f"{np.median(arr):.0f}" if arr else "—"


def _svg_workbench_diagram() -> str:
    return """
    <svg viewBox="0 0 960 368" role="img" aria-label="Mini-Workbench initial locked state versus unlocked open state">
      <defs>
        <marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#006e68"/>
        </marker>
      </defs>
      <rect x="0" y="0" width="960" height="368" fill="#ffffff"/>

      <!-- PANEL A -->
      <rect x="16" y="12" width="452" height="344" rx="6" fill="#faf9f4" stroke="#d9dcd7"/>
      <text x="34" y="34" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11.2" fill="#4e6067" font-weight="bold">A · INITIAL STATE (LOCKED · BLOCK &amp; SW-B HIDDEN)</text>
      <rect x="56" y="48" width="372" height="284" rx="4" fill="#f3f4f6" stroke="#101d26" stroke-width="1.4"/>

      <rect x="78" y="246" width="84" height="58" rx="3" fill="#d7f3e3" stroke="#006e68" stroke-width="2"/>
      <text x="120" y="280" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11" fill="#006e68" font-weight="bold">GOAL TRAY</text>

      <rect x="278" y="62" width="124" height="72" rx="3" fill="#4a5568" stroke="#101d26" stroke-width="1.8"/>
      <circle cx="382" cy="80" r="7" fill="#b83b28" stroke="#101d26" stroke-width="1.2"/>
      <text x="328" y="84" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.5" fill="#ffffff" font-weight="bold">LOCKED</text>
      <text x="340" y="116" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="11" fill="#cbd5e0">SwB + Block masked</text>
      <line x1="316" y1="137" x2="364" y2="137" stroke="#101d26" stroke-width="5" stroke-linecap="round"/>

      <circle cx="116" cy="106" r="22" fill="#cbd5e0" stroke="#101d26" stroke-width="1.8"/>
      <text x="116" y="110" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11" fill="#101d26" font-weight="bold">SwA</text>
      <text x="116" y="142" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="10.5" fill="#4e6067">OFF (lock 1)</text>

      <circle cx="116" cy="188" r="19" fill="#e2e8f0" stroke="#4e6067" stroke-width="1.5" stroke-dasharray="3 2"/>
      <text x="116" y="192" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.5" fill="#4e6067">BtnC</text>
      <text x="116" y="220" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="10" fill="#7c3aed">distractor</text>

      <line x1="278" y1="276" x2="394" y2="276" stroke="#a0aec0" stroke-width="6" stroke-linecap="round"/>
      <rect x="272" y="264" width="22" height="24" rx="3" fill="#4299e1" stroke="#1a365d" stroke-width="1.5"/>
      <text x="336" y="306" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="10.5" fill="#2b6cb0">Slider (lock 2 on 5-step)</text>

      <circle cx="222" cy="196" r="16" fill="none" stroke="#0284c7" stroke-width="2.6"/>
      <circle cx="222" cy="196" r="4" fill="#0284c7"/>
      <text x="222" y="228" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.5" fill="#0284c7">agent (x,y,grip)</text>

      <!-- PANEL B -->
      <rect x="492" y="12" width="452" height="344" rx="6" fill="#faf9f4" stroke="#d9dcd7"/>
      <text x="510" y="34" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11.2" fill="#006e68" font-weight="bold">B · UNLOCKED &amp; OPEN (5-STEP SPARSE CHAIN)</text>
      <rect x="532" y="48" width="372" height="284" rx="4" fill="#f3f4f6" stroke="#101d26" stroke-width="1.4"/>

      <rect x="554" y="246" width="84" height="58" rx="3" fill="#d7f3e3" stroke="#006e68" stroke-width="2"/>
      <text x="596" y="266" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" fill="#006e68" font-weight="bold">5. PLACE</text>
      <text x="596" y="284" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.5" fill="#006e68" font-weight="bold">+1.0 WIN</text>

      <rect x="760" y="132" width="112" height="84" rx="2" fill="#e7dcc8" stroke="#8c6d46" stroke-width="1.6"/>
      <rect x="754" y="62" width="124" height="72" rx="3" fill="#4a5568" stroke="#101d26" stroke-width="1.8"/>
      <circle cx="858" cy="80" r="7" fill="#38a169" stroke="#101d26" stroke-width="1.2"/>
      <text x="802" y="84" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.5" fill="#ffffff" font-weight="bold">UNLOCKED</text>
      <line x1="792" y1="216" x2="840" y2="216" stroke="#101d26" stroke-width="5" stroke-linecap="round"/>

      <circle cx="788" cy="170" r="14" fill="#ffd649" stroke="#101d26" stroke-width="1.4"/>
      <text x="788" y="174" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" fill="#101d26" font-weight="bold">SwB</text>
      <rect x="826" y="156" width="28" height="28" rx="3" fill="#ed8936" stroke="#7b341e" stroke-width="1.8"/>
      <text x="840" y="174" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="9.5" fill="#ffffff" font-weight="bold">Blk</text>

      <circle cx="592" cy="106" r="22" fill="#38a169" stroke="#101d26" stroke-width="1.8"/>
      <text x="592" y="110" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11" fill="#ffffff" font-weight="bold">SwA</text>
      <text x="592" y="142" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" fill="#006e68" font-weight="bold">1. FLIP ON</text>

      <circle cx="592" cy="188" r="19" fill="#e2e8f0" stroke="#4e6067" stroke-width="1.4" stroke-dasharray="3 2"/>
      <text x="592" y="192" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.5" fill="#4e6067">BtnC</text>

      <line x1="754" y1="276" x2="870" y2="276" stroke="#a0aec0" stroke-width="6" stroke-linecap="round"/>
      <rect x="854" y="264" width="22" height="24" rx="3" fill="#006e68" stroke="#101d26" stroke-width="1.5"/>
      <text x="812" y="306" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" fill="#006e68" font-weight="bold">2. SLIDE RIGHT</text>

      <path d="M 616 116 Q 700 174 848 262" fill="none" stroke="#006e68" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#arr-teal)"/>
      <path d="M 862 260 Q 876 236 844 220" fill="none" stroke="#006e68" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#arr-teal)"/>
      <text x="886" y="242" text-anchor="end" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="9.5" fill="#006e68" font-weight="bold">3. OPEN</text>
      <path d="M 822 178 Q 726 218 644 264" fill="none" stroke="#b83b28" stroke-width="2.2" marker-end="url(#arr-teal)"/>
      <rect x="688" y="210" width="76" height="19" rx="3" fill="#ffffff" stroke="#d9dcd7"/>
      <text x="726" y="223" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="9.5" fill="#b83b28" font-weight="bold">4. PICK→CARRY</text>
    </svg>"""


def _svg_stage1_bars(stage1_fixed: dict, stage1_rand: dict) -> str:
    """Compact paired Stage 1 atomic skill bar chart: Fixed vs. Randomized Layouts."""
    skills = list(stage1_fixed["eval_16ticks"].keys())
    W, H = 960, 272
    left, right, top = 166, 822, 46
    row_step = 26
    parts = [
        f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Stage 1 atomic skill success rates for fixed and randomized layouts">',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="16" y="24" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11.5" fill="#006e68" font-weight="bold">STAGE 1 · ATOMIC SKILL EVAL (16-TICK DETERMINISTIC, 128 STARTS/SKILL)</text>',
        '<rect x="646" y="13" width="12" height="9" rx="2" fill="#006e68"/>',
        '<text x="664" y="22" font-family="Liberation Sans,Arial,sans-serif" font-size="11" fill="#101d26">Fixed (92.7% mean)</text>',
        '<rect x="786" y="13" width="12" height="9" rx="2" fill="#c58b00"/>',
        '<text x="804" y="22" font-family="Liberation Sans,Arial,sans-serif" font-size="11" fill="#101d26">Randomized (84.5% mean)</text>',
    ]
    for frac in (0.0, 0.25, 0.50, 0.75, 1.0):
        x = left + frac * (right - left)
        parts.append(f'<line x1="{x:.1f}" y1="{top - 4}" x2="{x:.1f}" y2="{top + len(skills) * row_step - 4}" stroke="#e4e7e2" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{top + len(skills) * row_step + 12}" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" fill="#4e6067">{int(frac * 100)}%</text>')

    for i, sk in enumerate(skills):
        sr_f = float(stage1_fixed["eval_16ticks"][sk])
        sr_r = float(stage1_rand["eval_16ticks"][sk])
        y = top + i * row_step
        w = right - left
        parts.append(f'<text x="{left - 10}" y="{y + 13}" text-anchor="end" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11.5" fill="#101d26">{html.escape(sk)}</text>')
        parts.append(f'<rect x="{left}" y="{y + 1}" width="{w}" height="17" rx="2" fill="#eceee9"/>')
        parts.append(f'<rect x="{left}" y="{y + 1}" width="{sr_f * w:.1f}" height="8" rx="1" fill="#006e68"/>')
        parts.append(f'<rect x="{left}" y="{y + 10}" width="{sr_r * w:.1f}" height="8" rx="1" fill="#c58b00"/>')
        parts.append(
            f'<text x="{right + 10}" y="{y + 13}" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.5" fill="#101d26">'
            f'<tspan fill="#006e68" font-weight="bold">{100 * sr_f:4.0f}%</tspan> / <tspan fill="#9a6b00">{100 * sr_r:4.0f}%</tspan></text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_rnd_diagram(v2: dict) -> str:
    W, H = 960, 336
    grid_x = np.linspace(0, int(v2["total_env_steps"]), 50)
    t_runs = [r for r in v2["runs"] if r["summary"]["task"] == "double_lock_pick_place"]
    curiosity_methods = ["ppo_episodic", "ppo_rnd_batchnorm", "ppo_rnd", "sac_rnd"]
    px0, px1, py0, py1 = 556, 926, 54, 246
    max_y = 0.14

    def map_x(step: float) -> float:
        return px0 + (step / float(v2["total_env_steps"])) * (px1 - px0)

    def map_y(val: float) -> float:
        return py1 - (min(val, max_y) / max_y) * (py1 - py0)

    curve_svgs = []
    for m in curiosity_methods:
        m_runs = [r for r in t_runs if r["summary"]["method"] == m]
        mean_y = _interp_curves(m_runs, "intrinsic_mean", grid_x).mean(axis=0)
        pts = " ".join(f"{map_x(x):.1f},{map_y(y):.1f}" for x, y in zip(grid_x, mean_y))
        st = METHOD_STYLE[m]
        dash = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
        curve_svgs.append(f'<polyline fill="none" stroke="{st["color"]}" stroke-width="2.5"{dash} points="{pts}"/>')

    y_ticks = []
    for v in (0.0, 0.04, 0.08, 0.12):
        yy = map_y(v)
        y_ticks.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="#e4e7e2" stroke-width="1"/>')
        y_ticks.append(f'<text x="{px0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.2" fill="#4e6067">{v:.2f}</text>')

    x_ticks = [
        f'<text x="{map_x(k * 1000.0):.1f}" y="{py1 + 16}" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.2" fill="#4e6067">{k}k</text>'
        for k in (0, 200, 400, 600)
    ]

    return f"""
    <svg viewBox="0 0 {W} {H}" role="img" aria-label="How RND works and measured intrinsic bonus decay">
      <defs>
        <marker id="arr-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#101d26"/>
        </marker>
      </defs>
      <rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>

      <rect x="16" y="12" width="462" height="312" rx="6" fill="#faf9f4" stroke="#d9dcd7"/>
      <text x="32" y="35" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11.2" fill="#006e68" font-weight="bold">A · RND MECHANISM &amp; NORMALIZATION SPLIT</text>

      <rect x="32" y="118" width="70" height="44" rx="5" fill="#ffffff" stroke="#101d26" stroke-width="1.6"/>
      <text x="67" y="137" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11" fill="#101d26" font-weight="bold">obs s'</text>
      <text x="67" y="153" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="10" fill="#4e6067">raw state</text>

      <rect x="132" y="62" width="124" height="54" rx="5" fill="#edf2f7" stroke="#4a5568" stroke-width="1.6"/>
      <text x="194" y="84" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11" fill="#101d26" font-weight="bold">Target f(s')</text>
      <text x="194" y="101" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="10.5" fill="#4e6067">random · frozen</text>

      <rect x="132" y="160" width="124" height="54" rx="5" fill="#e6f3f1" stroke="#006e68" stroke-width="1.8"/>
      <text x="194" y="182" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11" fill="#006e68" font-weight="bold">Predictor f̂(s')</text>
      <text x="194" y="199" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="10.5" fill="#006e68">trained via MSE</text>

      <path d="M 102 134 L 128 94" fill="none" stroke="#101d26" stroke-width="1.5" marker-end="url(#arr-ink)"/>
      <path d="M 102 146 L 128 182" fill="none" stroke="#101d26" stroke-width="1.5" marker-end="url(#arr-ink)"/>

      <rect x="282" y="114" width="76" height="52" rx="5" fill="#fbf4d7" stroke="#c58b00" stroke-width="1.6"/>
      <text x="320" y="135" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11" fill="#101d26" font-weight="bold">e(s') MSE</text>
      <text x="320" y="152" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="10" fill="#6e5700">drops 300×</text>

      <path d="M 256 90 L 280 126" fill="none" stroke="#101d26" stroke-width="1.5" marker-end="url(#arr-ink)"/>
      <path d="M 256 186 L 280 154" fill="none" stroke="#101d26" stroke-width="1.5" marker-end="url(#arr-ink)"/>

      <rect x="374" y="56" width="92" height="72" rx="5" fill="#e6f3f1" stroke="#006e68" stroke-width="1.8"/>
      <text x="420" y="75" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" fill="#006e68" font-weight="bold">DECAYING</text>
      <text x="420" y="94" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.5" fill="#101d26">e / rms₀</text>
      <text x="420" y="114" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="10" fill="#006e68">→ 0.0001</text>

      <rect x="374" y="154" width="92" height="76" rx="5" fill="#fbece9" stroke="#b83b28" stroke-width="1.8"/>
      <text x="420" y="173" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" fill="#b83b28" font-weight="bold">BATCH-NORM</text>
      <text x="420" y="192" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" fill="#101d26">(e−μ)/σ</text>
      <text x="420" y="212" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="10" fill="#b83b28">flat 0.055!</text>

      <path d="M 358 128 L 372 96" fill="none" stroke="#006e68" stroke-width="1.6" marker-end="url(#arr-ink)"/>
      <path d="M 358 152 L 372 186" fill="none" stroke="#b83b28" stroke-width="1.6" marker-end="url(#arr-ink)"/>

      <text x="32" y="262" font-family="Liberation Sans,Arial,sans-serif" font-size="11.5" fill="#101d26">No manual decay schedule—predictor fitting shrinks MSE.</text>
      <text x="32" y="279" font-family="Liberation Sans,Arial,sans-serif" font-size="11.5" fill="#101d26">Dividing by fixed <tspan font-family="JetBrains Mono,Liberation Mono,monospace">rms₀</tspan> preserves it; batch-norm cancels it.</text>
      <text x="32" y="304" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" fill="#4e6067">Dual PPO critics: A = A_ext(episodic) + A_int(non-episodic)</text>

      <rect x="494" y="12" width="450" height="312" rx="6" fill="#faf9f4" stroke="#d9dcd7"/>
      <text x="510" y="35" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11.2" fill="#b83b28" font-weight="bold">B · MEASURED BONUS PER MACRO-STEP (5-STEP FIXED)</text>

      <rect x="{px0}" y="{py0}" width="{px1 - px0}" height="{py1 - py0}" fill="#ffffff" stroke="#d9dcd7"/>
      {"".join(y_ticks)}
      <line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" stroke="#101d26" stroke-width="1.2"/>
      <line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py1}" stroke="#101d26" stroke-width="1.2"/>
      {"".join(x_ticks)}
      {"".join(curve_svgs)}

      <g font-family="Liberation Sans,Arial,sans-serif" font-size="11" fill="#101d26">
        <line x1="516" y1="288" x2="540" y2="288" stroke="#006e68" stroke-width="2.5"/>
        <text x="546" y="292">PPO + RND (decay: 0.0001)</text>
        <line x1="726" y1="288" x2="750" y2="288" stroke="#b83b28" stroke-width="2.5" stroke-dasharray="7 3 2 3"/>
        <text x="756" y="292">PPO + RND (BN: 0.052)</text>
        <line x1="516" y1="308" x2="540" y2="308" stroke="#7c3aed" stroke-width="2.5" stroke-dasharray="2 3"/>
        <text x="546" y="312">PPO + RE3 (flat: 0.107)</text>
        <line x1="726" y1="308" x2="750" y2="308" stroke="#0284c7" stroke-width="2.5" stroke-dasharray="7 3 2 3"/>
        <text x="756" y="312">SAC + RND (decay: 0.002)</text>
      </g>
    </svg>"""


def _svg_learning_curves(v2: dict) -> str:
    W, H = 960, 392
    total_steps = int(v2["total_env_steps"])
    grid_x = np.linspace(0, total_steps, 60)
    tasks = [
        ("unlock_open_pick_place", "A · 4-STEP FIXED (0.32% random prior)", 66, 456),
        ("double_lock_pick_place", "B · 5-STEP FIXED (0.015% random prior)", 538, 928),
    ]
    py0, py1 = 52, 282

    parts = [
        f'<svg id="curves-svg" viewBox="0 0 {W} {H}" role="img" aria-label="Fixed-layout greedy evaluation success curves">',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
    ]

    for task, title, px0, px1 in tasks:
        t_runs = [r for r in v2["runs"] if r["summary"]["task"] == task]
        parts.append(f'<text x="{px0}" y="32" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11.5" fill="#101d26" font-weight="bold">{html.escape(title)}</text>')
        parts.append(f'<rect x="{px0}" y="{py0}" width="{px1 - px0}" height="{py1 - py0}" fill="#faf9f4" stroke="#d9dcd7"/>')

        def mx(s: float) -> float:
            return px0 + (s / total_steps) * (px1 - px0)

        def my(v: float) -> float:
            return py1 - v * (py1 - py0)

        for frac in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            yy = my(frac)
            stroke = "#b83b28" if abs(frac - 0.8) < 1e-6 else "#e3e6e0"
            dash = ' stroke-dasharray="4 3"' if abs(frac - 0.8) < 1e-6 else ""
            parts.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>')
            parts.append(f'<text x="{px0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.2" fill="#4e6067">{int(frac * 100)}%</text>')
        parts.append(f'<text x="{px1 - 4}" y="{my(0.8) - 5:.1f}" text-anchor="end" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="9.2" fill="#b83b28">80% gate</text>')

        for k in (0, 150, 300, 450, 600):
            xx = mx(k * 1000.0)
            parts.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py1}" stroke="#eceee9" stroke-width="1"/>')
            parts.append(f'<text x="{xx:.1f}" y="{py1 + 16}" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.2" fill="#4e6067">{k}k</text>')
        parts.append(f'<text x="{(px0 + px1) / 2:.1f}" y="{py1 + 31}" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="10.8" fill="#4e6067">Continuous Environment Steps</text>')

        parts.append(f'<line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" stroke="#101d26" stroke-width="1.2"/>')
        parts.append(f'<line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py1}" stroke="#101d26" stroke-width="1.2"/>')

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
            sw = "2.8" if m == "ppo_rnd" else "2.0"
            parts.append(
                f'<g class="series" data-group="{st["group"]}" data-method="{m}">'
                f'<polygon points="{poly_pts}" fill="{st["color"]}" fill-opacity="0.10"/>'
                f'<polyline fill="none" stroke="{st["color"]}" stroke-width="{sw}"{dash} points="{line_pts}"/>'
                f"</g>"
            )

    leg_y0 = 342
    col_w = 184
    for idx, m in enumerate(v2["methods"]):
        row, col = divmod(idx, 5)
        lx = 26 + col * col_w
        ly = leg_y0 + row * 23
        st = METHOD_STYLE[m]
        dash = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
        parts.append(f'<g class="legend-item" data-group="{st["group"]}">')
        parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="{st["color"]}" stroke-width="2.5"{dash}/>')
        parts.append(f'<text x="{lx + 28}" y="{ly + 4}" font-family="Liberation Sans,Arial,sans-serif" font-size="11.2" fill="#101d26">{html.escape(st["short"])}</text>')
        parts.append("</g>")

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_bottlenecks(
    data: dict,
    task: str,
    title: str,
    solved_thresh: float = 0.80,
    highlight_methods: tuple[str, ...] = ("ppo_rnd",),
) -> str:
    """3-column bottleneck breakdown SVG (Discovery, Conversion, Retention) for any benchmark JSON."""
    W, H = 960, 338
    methods: list[str] = data["methods"]
    t_runs = [r for r in data["runs"] if r["summary"]["task"] == task]
    gate_pct = int(round(solved_thresh * 100))

    label_x = 176
    cols = [
        ("1. DISCOVERY (≥1 WIN)", 190, 392),
        (f"2. CONVERSION (≥{gate_pct}% EVAL)", 458, 660),
        ("3. RETENTION (PEAK vs FINAL)", 726, 916),
    ]
    top = 54
    row_step = 26

    parts = [
        f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Three-bottleneck breakdown for {html.escape(title)}">',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="16" y="23" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11.8" fill="#006e68" font-weight="bold">{html.escape(title)}</text>',
    ]
    for col_title, cx0, cx1 in cols:
        parts.append(f'<text x="{cx0}" y="42" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.2" fill="#4e6067" font-weight="bold">{html.escape(col_title)}</text>')
        for frac in (0.0, 0.5, 1.0):
            gx = cx0 + frac * (cx1 - cx0)
            parts.append(f'<line x1="{gx:.1f}" y1="{top - 4}" x2="{gx:.1f}" y2="{top + len(methods) * row_step - 4}" stroke="#e5e8e2" stroke-width="1"/>')
            parts.append(f'<text x="{gx:.1f}" y="{top + len(methods) * row_step + 12}" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="9.5" fill="#4e6067">{int(frac * 100)}%</text>')

    for i, m in enumerate(methods):
        mr = [r for r in t_runs if r["summary"]["method"] == m]
        ms = [r["summary"] for r in mr]
        disc_r = float(np.mean([float(s["discovered"]) for s in ms]))
        conv_r = float(np.mean([float(float(s["peak_eval_success"]) >= solved_thresh) for s in ms]))
        peak_r = float(np.mean([float(s["peak_eval_success"]) for s in ms]))
        last3_r = float(np.mean([float(s["last3_eval_success"]) for s in ms]))
        coll_n = sum(1 for s in ms if s["collapsed"])
        med_1st = _fmt_k([float(s["steps_to_first_success"]) for s in ms])

        # Compute median steps from discovery to solved_thresh
        d_steps: list[float] = []
        for r in mr:
            f = float(r["summary"]["steps_to_first_success"])
            if np.isnan(f):
                continue
            for pt in r["history"]:
                if float(pt["eval_success"]) >= solved_thresh:
                    d_steps.append(max(0.0, float(pt["env_steps"]) - f))
                    break
        med_ds = _fmt_k(d_steps)

        st = METHOD_STYLE[m]
        y = top + i * row_step
        is_hi = m in highlight_methods

        parts.append(f'<text x="{label_x}" y="{y + 13}" text-anchor="end" font-family="Liberation Sans,Arial,sans-serif" font-size="11.5" fill="#101d26" font-weight="{"bold" if is_hi else "normal"}">{html.escape(st["short"])}</text>')

        c1x0, c1x1 = cols[0][1], cols[0][2]
        w1 = c1x1 - c1x0
        parts.append(f'<rect x="{c1x0}" y="{y + 2}" width="{w1}" height="15" rx="2" fill="#eceee9"/>')
        if disc_r > 0:
            parts.append(f'<rect x="{c1x0}" y="{y + 2}" width="{disc_r * w1:.1f}" height="15" rx="2" fill="{st["color"]}" fill-opacity="0.88"/>')
        parts.append(f'<text x="{c1x1 + 6}" y="{y + 13}" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="9.5" fill="#4e6067">{med_1st}</text>')

        c2x0, c2x1 = cols[1][1], cols[1][2]
        w2 = c2x1 - c2x0
        parts.append(f'<rect x="{c2x0}" y="{y + 2}" width="{w2}" height="15" rx="2" fill="#eceee9"/>')
        if conv_r > 0:
            parts.append(f'<rect x="{c2x0}" y="{y + 2}" width="{conv_r * w2:.1f}" height="15" rx="2" fill="{st["color"]}" fill-opacity="0.88"/>')
        ds_lbl = f"+{med_ds}" if med_ds != "—" else "—"
        parts.append(f'<text x="{c2x1 + 6}" y="{y + 13}" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="9.5" fill="#4e6067">{ds_lbl}</text>')

        c3x0, c3x1 = cols[2][1], cols[2][2]
        w3 = c3x1 - c3x0
        parts.append(f'<rect x="{c3x0}" y="{y + 1}" width="{w3}" height="17" rx="2" fill="#eceee9"/>')
        if peak_r > 0:
            parts.append(f'<rect x="{c3x0}" y="{y + 1}" width="{peak_r * w3:.1f}" height="8" rx="1" fill="{st["color"]}" fill-opacity="0.32"/>')
        if last3_r > 0:
            parts.append(f'<rect x="{c3x0}" y="{y + 9}" width="{last3_r * w3:.1f}" height="9" rx="1" fill="{st["color"]}" fill-opacity="0.95"/>')
        if coll_n > 0:
            parts.append(f'<text x="{c3x1 + 5}" y="{y + 13}" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="9.5" fill="#b83b28" font-weight="bold">−{coll_n}</text>')
        elif last3_r > 0:
            parts.append(f'<text x="{c3x1 + 5}" y="{y + 13}" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="9.5" fill="#4e6067">{int(round(100 * last3_r))}%</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_distractor_and_seed_matrix(v2: dict) -> str:
    W, H = 960, 360
    methods: list[str] = v2["methods"]
    seeds: list[int] = v2["seeds"]
    hack_methods = ["ppo", "ppo_rnd", "ppo_rnd_sil", "ppo_rnd_batchnorm", "ppo_episodic"]

    parts = [
        f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Late distractor rate and 100-seed fixed-layout outcome matrix">',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
        '<rect x="16" y="12" width="424" height="336" rx="6" fill="#faf9f4" stroke="#d9dcd7"/>',
        '<text x="32" y="36" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11.2" fill="#b83b28" font-weight="bold">A · LATE DISTRACTOR DETOURS (FIXED LAYOUT)</text>',
        '<text x="32" y="54" font-family="Liberation Sans,Arial,sans-serif" font-size="11" fill="#4e6067">All 5 solve 4-step (5/5), yet non-decaying bonuses still detour.</text>',
    ]

    ax0, ax1 = 148, 344
    ay0 = 82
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

    parts.append('<rect x="458" y="12" width="486" height="336" rx="6" fill="#faf9f4" stroke="#d9dcd7"/>')
    parts.append('<text x="474" y="36" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11.2" fill="#006e68" font-weight="bold">B · EVERY INDIVIDUAL SEED (100 FIXED RUNS)</text>')
    parts.append('<text x="665" y="56" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.2" fill="#101d26" font-weight="bold">4-STEP (s0–s4)</text>')
    parts.append('<text x="843" y="56" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.2" fill="#101d26" font-weight="bold">5-STEP (s0–s4)</text>')

    lookup = {(r["summary"]["task"], r["summary"]["method"], r["summary"]["seed"]): r["summary"] for r in v2["runs"]}

    def cell_state(s: dict) -> tuple[str, str]:
        if not s["discovered"]:
            return "#e2e6e1", "none"
        if not s["converted_80"]:
            return "#d97706", "D"
        if s["collapsed"]:
            return "#b83b28", "C"
        return "#006e68", "ok"

    my0, m_step, cell_w, cell_h = 66, 23.5, 26, 18
    for i, m in enumerate(methods):
        y = my0 + i * m_step
        st = METHOD_STYLE[m]
        parts.append(f'<text x="588" y="{y + 13:.1f}" text-anchor="end" font-family="Liberation Sans,Arial,sans-serif" font-size="11" fill="#101d26" font-weight="{"bold" if m == "ppo_rnd" else "normal"}">{html.escape(st["short"])}</text>')
        for t_idx, task in enumerate(("unlock_open_pick_place", "double_lock_pick_place")):
            base_x = 598 if t_idx == 0 else 776
            for si, seed in enumerate(seeds):
                cx = base_x + si * (cell_w + 3)
                bg, sym = cell_state(lookup[(task, m, seed)])
                parts.append(f'<rect x="{cx}" y="{y:.1f}" width="{cell_w}" height="{cell_h}" rx="3" fill="{bg}"/>')
                if sym == "ok":
                    parts.append(
                        f'<polyline fill="none" stroke="#ffffff" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" '
                        f'points="{cx + 8.5:.1f},{y + 9.5:.1f} {cx + 11.8:.1f},{y + 12.8:.1f} {cx + 18.0:.1f},{y + 5.8:.1f}"/>'
                    )
                elif sym == "none":
                    parts.append(f'<circle cx="{cx + cell_w / 2:.1f}" cy="{y + cell_h / 2:.1f}" r="2.0" fill="#9aa5b1"/>')
                else:
                    parts.append(f'<text x="{cx + cell_w / 2:.1f}" y="{y + 13:.1f}" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.5" font-weight="bold" fill="#ffffff">{sym}</text>')

    parts.append("""
      <g font-family="Liberation Sans,Arial,sans-serif" font-size="11" fill="#101d26">
        <rect x="474" y="316" width="16" height="16" rx="3" fill="#006e68"/>
        <polyline fill="none" stroke="#ffffff" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" points="478.5,324.5 481.2,327.2 486.5,321.0"/>
        <text x="496" y="328">Solved &amp; retained</text>
        <rect x="612" y="316" width="16" height="16" rx="3" fill="#b83b28"/>
        <text x="620" y="328" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" font-weight="bold" fill="#ffffff">C</text>
        <text x="634" y="328">Collapsed</text>
        <rect x="708" y="316" width="16" height="16" rx="3" fill="#d97706"/>
        <text x="716" y="328" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" font-weight="bold" fill="#ffffff">D</text>
        <text x="730" y="328">Disc. only</text>
        <rect x="810" y="316" width="16" height="16" rx="3" fill="#e2e6e1"/>
        <circle cx="818" cy="324" r="2.0" fill="#9aa5b1"/>
        <text x="832" y="328">Never disc.</text>
      </g>
    """)
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_sac_comparison(v1: dict, v2: dict) -> str:
    W, H = 960, 276
    total_steps = int(v2["total_env_steps"])
    grid_x = np.linspace(0, total_steps, 55)
    panels = [
        ("A · UNCAPPED AUTO-α (α ≤ 1.0, H_targ = 0.65 log K)", v1, 66, 456, "7/10 collapses as α → 1.0"),
        ("B · BOUNDED AUTO-α (α ≤ 0.08, H_targ = 0.30 log K)", v2, 538, 928, "0/10 collapses · 1.00 final"),
    ]
    py0, py1 = 50, 222
    sac_methods = ["sac", "sac_rnd", "sac_rnd_suc"]

    parts = [
        f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Discrete SAC uncapped alpha collapse versus bounded alpha retention">',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
    ]
    for title, data, px0, px1, note in panels:
        t_runs = [r for r in data["runs"] if r["summary"]["task"] == "unlock_open_pick_place"]
        parts.append(f'<text x="{px0}" y="30" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11" fill="#101d26" font-weight="bold">{html.escape(title)}</text>')
        parts.append(f'<rect x="{px0}" y="{py0}" width="{px1 - px0}" height="{py1 - py0}" fill="#faf9f4" stroke="#d9dcd7"/>')

        def mx(s: float) -> float:
            return px0 + (s / total_steps) * (px1 - px0)

        def my(v: float) -> float:
            return py1 - v * (py1 - py0)

        for frac in (0.0, 0.5, 1.0):
            yy = my(frac)
            parts.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="#e3e6e0" stroke-width="1"/>')
            parts.append(f'<text x="{px0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" fill="#4e6067">{int(frac * 100)}%</text>')
        for k in (0, 200, 400, 600):
            parts.append(f'<text x="{mx(k * 1000.0):.1f}" y="{py1 + 15}" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" fill="#4e6067">{k}k</text>')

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
            parts.append(f'<polygon points="{poly_pts}" fill="{st["color"]}" fill-opacity="0.12"/>')
            parts.append(f'<polyline fill="none" stroke="{st["color"]}" stroke-width="2.4"{dash} points="{line_pts}"/>')

        badge_col = "#b83b28" if "UNCAPPED" in title else "#006e68"
        parts.append(f'<text x="{px1 - 8}" y="{py0 + 17}" text-anchor="end" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.2" fill="{badge_col}" font-weight="bold">{html.escape(note)}</text>')

    parts.append("""
      <g font-family="Liberation Sans,Arial,sans-serif" font-size="11.5" fill="#101d26">
        <line x1="210" y1="260" x2="236" y2="260" stroke="#d97706" stroke-width="2.4" stroke-dasharray="5 4"/>
        <text x="242" y="264">SAC (uniform)</text>
        <line x1="396" y1="260" x2="422" y2="260" stroke="#0284c7" stroke-width="2.4" stroke-dasharray="7 3 2 3"/>
        <text x="428" y="264">SAC + RND (fresh)</text>
        <line x1="584" y1="260" x2="610" y2="260" stroke="#0369a1" stroke-width="2.6"/>
        <text x="616" y="264">SAC + RND + Success Replay</text>
      </g>
    """)
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_randomized_results(rand: dict) -> str:
    """Two-row figure: Row 1 randomized learning curves; Row 2 intrinsic bonus attenuation."""
    W, H = 960, 548
    total_steps = int(rand["total_env_steps"])
    grid_x = np.linspace(0, total_steps, 60)
    tasks = [
        ("unlock_open_pick_place", "A · RANDOMIZED 4-STEP (85.9% open-loop oracle)", 66, 456, 0.859),
        ("double_lock_pick_place", "B · RANDOMIZED 5-STEP (65.6% open-loop oracle)", 538, 928, 0.656),
    ]
    py0, py1 = 50, 236
    iy0, iy1 = 304, 464
    max_intr = 0.12

    parts = [
        f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Randomized-layout learning curves and intrinsic bonus decay">',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
    ]

    for task, title, px0, px1, oracle in tasks:
        t_runs = [r for r in rand["runs"] if r["summary"]["task"] == task]
        parts.append(f'<text x="{px0}" y="30" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11.2" fill="#101d26" font-weight="bold">{html.escape(title)}</text>')
        parts.append(f'<rect x="{px0}" y="{py0}" width="{px1 - px0}" height="{py1 - py0}" fill="#faf9f4" stroke="#d9dcd7"/>')

        def mx(s: float) -> float:
            return px0 + (s / total_steps) * (px1 - px0)

        def my(v: float) -> float:
            return py1 - v * (py1 - py0)

        for frac in (0.0, 0.25, 0.50, 0.75, 1.0):
            yy = my(frac)
            parts.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="#e3e6e0" stroke-width="1"/>')
            parts.append(f'<text x="{px0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" fill="#4e6067">{int(frac * 100)}%</text>')

        oy = my(oracle)
        parts.append(f'<line x1="{px0}" y1="{oy:.1f}" x2="{px1}" y2="{oy:.1f}" stroke="#006e68" stroke-width="1.2" stroke-dasharray="4 3"/>')
        parts.append(f'<text x="{px1 - 4}" y="{oy - 9:.1f}" text-anchor="end" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="9.2" fill="#006e68">open-loop oracle ({int(round(oracle * 100))}%)</text>')

        for k in (0, 200, 400, 600):
            parts.append(f'<text x="{mx(k * 1000.0):.1f}" y="{py1 + 15}" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" fill="#4e6067">{k}k</text>')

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

        intr_title = "C · INTRINSIC BONUS (4-STEP RANDOMIZED)" if "unlock" in task else "D · INTRINSIC BONUS (5-STEP RANDOMIZED)"
        parts.append(f'<text x="{px0}" y="286" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11.2" fill="#4e6067" font-weight="bold">{intr_title}</text>')
        parts.append(f'<rect x="{px0}" y="{iy0}" width="{px1 - px0}" height="{iy1 - iy0}" fill="#faf9f4" stroke="#d9dcd7"/>')

        def imy(v: float) -> float:
            return iy1 - (min(v, max_intr) / max_intr) * (iy1 - iy0)

        for v in (0.0, 0.04, 0.08, 0.12):
            yy = imy(v)
            parts.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="#e3e6e0" stroke-width="1"/>')
            parts.append(f'<text x="{px0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" fill="#4e6067">{v:.2f}</text>')
        for k in (0, 200, 400, 600):
            parts.append(f'<text x="{mx(k * 1000.0):.1f}" y="{iy1 + 15}" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" fill="#4e6067">{k}k</text>')

        parts.append(f'<line x1="{px0}" y1="{iy1}" x2="{px1}" y2="{iy1}" stroke="#101d26" stroke-width="1.2"/>')
        parts.append(f'<line x1="{px0}" y1="{iy0}" x2="{px0}" y2="{iy1}" stroke="#101d26" stroke-width="1.2"/>')

        for m in ("ppo_episodic", "ppo_episodic_gated", "ppo_rnd_batchnorm", "ppo_rnd", "ppo_noveld", "sac_rnd_suc"):
            m_runs = [r for r in t_runs if r["summary"]["method"] == m]
            if not m_runs:
                continue
            mean_v = _interp_curves(m_runs, "intrinsic_mean", grid_x).mean(axis=0)
            st = METHOD_STYLE[m]
            line_pts = " ".join(f"{mx(x):.1f},{imy(y):.1f}" for x, y in zip(grid_x, mean_v))
            dash = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
            sw = "2.6" if m in ("ppo_episodic_gated", "ppo_rnd") else "2.0"
            parts.append(f'<polyline fill="none" stroke="{st["color"]}" stroke-width="{sw}"{dash} points="{line_pts}"/>')

    leg_y0 = 502
    col_w = 184
    for idx, m in enumerate(rand["methods"]):
        row, col = divmod(idx, 5)
        lx = 26 + col * col_w
        ly = leg_y0 + row * 22
        st = METHOD_STYLE[m]
        dash = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
        parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="{st["color"]}" stroke-width="2.5"{dash}/>')
        parts.append(f'<text x="{lx + 28}" y="{ly + 4}" font-family="Liberation Sans,Arial,sans-serif" font-size="11.2" fill="#101d26">{html.escape(st["short"])}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_flat_curves(flat: dict) -> str:
    """Two-panel learning curves for flat end-to-end 9-slot continuous transfer (90 runs)."""
    W, H = 960, 392
    total_steps = int(flat["total_env_steps"])
    grid_x = np.linspace(0, total_steps, 60)
    tasks = [
        ("open_and_flip", "A · FLAT 2-STEP: open_and_flip (1.6M continuous steps)", 66, 456),
        ("unlock_open_flip", "B · FLAT 3-STEP: unlock_open_flip (1.6M continuous steps)", 538, 928),
    ]
    py0, py1 = 52, 282

    parts = [
        f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Flat end-to-end continuous 9-slot learning curves">',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
    ]
    for task, title, px0, px1 in tasks:
        t_runs = [r for r in flat["runs"] if r["summary"]["task"] == task]
        parts.append(f'<text x="{px0}" y="32" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11.2" fill="#101d26" font-weight="bold">{html.escape(title)}</text>')
        parts.append(f'<rect x="{px0}" y="{py0}" width="{px1 - px0}" height="{py1 - py0}" fill="#faf9f4" stroke="#d9dcd7"/>')

        def mx(s: float) -> float:
            return px0 + (s / total_steps) * (px1 - px0)

        def my(v: float) -> float:
            return py1 - v * (py1 - py0)

        for frac in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            yy = my(frac)
            stroke = "#b83b28" if abs(frac - 0.8) < 1e-6 else "#e3e6e0"
            dash = ' stroke-dasharray="4 3"' if abs(frac - 0.8) < 1e-6 else ""
            parts.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>')
            parts.append(f'<text x="{px0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.2" fill="#4e6067">{int(frac * 100)}%</text>')
        parts.append(f'<text x="{px1 - 4}" y="{my(0.8) - 5:.1f}" text-anchor="end" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="9.2" fill="#b83b28">80% gate</text>')

        for k in (0, 400, 800, 1200, 1600):
            xx = mx(k * 1000.0)
            parts.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py1}" stroke="#eceee9" stroke-width="1"/>')
            lbl = f"{k / 1000:.1f}M" if k >= 1000 else f"{k}k"
            parts.append(f'<text x="{xx:.1f}" y="{py1 + 16}" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.2" fill="#4e6067">{lbl}</text>')
        parts.append(f'<text x="{(px0 + px1) / 2:.1f}" y="{py1 + 31}" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="10.8" fill="#4e6067">Continuous Environment Steps</text>')

        parts.append(f'<line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" stroke="#101d26" stroke-width="1.2"/>')
        parts.append(f'<line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py1}" stroke="#101d26" stroke-width="1.2"/>')

        for m in flat["methods"]:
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
            sw = "2.9" if m == "transfer_rnd_bn_gated" else "2.0"
            parts.append(f'<polygon points="{poly_pts}" fill="{st["color"]}" fill-opacity="0.10"/>')
            parts.append(f'<polyline fill="none" stroke="{st["color"]}" stroke-width="{sw}"{dash} points="{line_pts}"/>')

    leg_y0 = 342
    col_w = 186
    for idx, m in enumerate(flat["methods"]):
        row, col = divmod(idx, 5)
        lx = 22 + col * col_w
        ly = leg_y0 + row * 23
        st = METHOD_STYLE[m]
        dash = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
        parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 20}" y2="{ly}" stroke="{st["color"]}" stroke-width="2.5"{dash}/>')
        parts.append(f'<text x="{lx + 26}" y="{ly + 4}" font-family="Liberation Sans,Arial,sans-serif" font-size="11" fill="#101d26">{html.escape(st["short"])}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_flat_explore_curves(explore: dict) -> str:
    """Two-panel learning curves comparing flat 3-step and 4-step exploration & curricula (50 runs)."""
    W, H = 960, 368
    total_steps = int(explore["total_env_steps"])
    grid_x = np.linspace(0, total_steps, 60)
    tasks = [
        ("unlock_open_flip", "A · FLAT 3-STEP: unlock_open_flip (2.0M steps)", 66, 456),
        ("unlock_open_pick_place", "B · FLAT 4-STEP: unlock_open_pick_place (2.0M steps)", 538, 928),
    ]
    py0, py1 = 50, 276

    parts = [
        f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Flat continuous 3-step and 4-step exploration and curricula comparison">',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
    ]
    for task, title, px0, px1 in tasks:
        t_runs = [r for r in explore["runs"] if r["summary"]["task"] == task]
        parts.append(f'<text x="{px0}" y="30" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11.2" fill="#101d26" font-weight="bold">{html.escape(title)}</text>')
        parts.append(f'<rect x="{px0}" y="{py0}" width="{px1 - px0}" height="{py1 - py0}" fill="#faf9f4" stroke="#d9dcd7"/>')

        def mx(s: float) -> float:
            return px0 + (s / total_steps) * (px1 - px0)

        def my(v: float) -> float:
            return py1 - v * (py1 - py0)

        for frac in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            yy = my(frac)
            stroke = "#b83b28" if abs(frac - 0.8) < 1e-6 else "#e3e6e0"
            dash = ' stroke-dasharray="4 3"' if abs(frac - 0.8) < 1e-6 else ""
            parts.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>')
            parts.append(f'<text x="{px0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.2" fill="#4e6067">{int(frac * 100)}%</text>')

        for k in (0, 500, 1000, 1500, 2000):
            xx = mx(k * 1000.0)
            parts.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py1}" stroke="#eceee9" stroke-width="1"/>')
            lbl = f"{k / 1000:.1f}M" if k >= 1000 else f"{k}k"
            parts.append(f'<text x="{xx:.1f}" y="{py1 + 16}" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.2" fill="#4e6067">{lbl}</text>')
        parts.append(f'<text x="{(px0 + px1) / 2:.1f}" y="{py1 + 31}" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="10.8" fill="#4e6067">Continuous Environment Steps</text>')
        parts.append(f'<line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" stroke="#101d26" stroke-width="1.2"/>')
        parts.append(f'<line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py1}" stroke="#101d26" stroke-width="1.2"/>')

        for m in explore["methods"]:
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
            sw = "2.9" if m in ("transfer_rnd_bn_gated", "transfer_rnd_slow") else "2.1"
            parts.append(f'<polygon points="{poly_pts}" fill="{st["color"]}" fill-opacity="0.11"/>')
            parts.append(f'<polyline fill="none" stroke="{st["color"]}" stroke-width="{sw}"{dash} points="{line_pts}"/>')

    leg_y = 338
    col_w = 186
    for idx, m in enumerate(explore["methods"]):
        lx = 22 + idx * col_w
        st = METHOD_STYLE[m]
        dash = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
        parts.append(f'<line x1="{lx}" y1="{leg_y}" x2="{lx + 20}" y2="{leg_y}" stroke="{st["color"]}" stroke-width="2.6"{dash}/>')
        parts.append(f'<text x="{lx + 26}" y="{leg_y + 4}" font-family="Liberation Sans,Arial,sans-serif" font-size="11" fill="#101d26">{html.escape(st["short"])}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_goal_rep_comparison(goal_s1: dict[str, dict], goal_s2: dict) -> str:
    """Four-panel visual for Goal Representations: Stage 2 curves (A-B) + Stage 1 vs Stage 2 speed inversion (C-D)."""
    W, H = 960, 588
    total_steps = int(goal_s2["total_env_steps"])
    grid_x = np.linspace(0, total_steps, 60)
    methods = goal_s2["methods"]
    tasks = [
        ("unlock_open_flip", "A · FLAT 3-STEP: unlock_open_flip (Gated BN-RND)", 66, 456),
        ("unlock_open_pick_place", "B · FLAT 4-STEP: unlock_open_pick_place (Gated BN-RND)", 538, 928),
    ]
    py0, py1 = 48, 250

    parts = [
        f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Goal representation comparison across Stage 1 and Stage 2">',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
    ]

    for task, title, px0, px1 in tasks:
        t_runs = [r for r in goal_s2["runs"] if r["summary"]["task"] == task]
        parts.append(f'<text x="{px0}" y="28" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11.2" fill="#101d26" font-weight="bold">{html.escape(title)}</text>')
        parts.append(f'<rect x="{px0}" y="{py0}" width="{px1 - px0}" height="{py1 - py0}" fill="#faf9f4" stroke="#d9dcd7"/>')

        def mx(s: float) -> float:
            return px0 + (s / total_steps) * (px1 - px0)

        def my(v: float) -> float:
            return py1 - v * (py1 - py0)

        for frac in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            yy = my(frac)
            stroke = "#b83b28" if abs(frac - 0.8) < 1e-6 else "#e3e6e0"
            dash = ' stroke-dasharray="4 3"' if abs(frac - 0.8) < 1e-6 else ""
            parts.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>')
            parts.append(f'<text x="{px0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.2" fill="#4e6067">{int(frac * 100)}%</text>')

        for k in (0, 400, 800, 1200, 1600):
            xx = mx(k * 1000.0)
            parts.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py1}" stroke="#eceee9" stroke-width="1"/>')
            lbl = f"{k / 1000:.1f}M" if k >= 1000 else f"{k}k"
            parts.append(f'<text x="{xx:.1f}" y="{py1 + 16}" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.2" fill="#4e6067">{lbl}</text>')
        parts.append(f'<line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" stroke="#101d26" stroke-width="1.2"/>')
        parts.append(f'<line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py1}" stroke="#101d26" stroke-width="1.2"/>')

        for m in methods:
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
            sw = "3.0" if m == "goal_contrastive" else "2.1"
            parts.append(f'<polygon points="{poly_pts}" fill="{st["color"]}" fill-opacity="0.11"/>')
            parts.append(f'<polyline fill="none" stroke="{st["color"]}" stroke-width="{sw}"{dash} points="{line_pts}"/>')

    # Legend centered between top and bottom rows
    leg_y = 286
    col_w = 186
    for idx, m in enumerate(methods):
        lx = 22 + idx * col_w
        st = METHOD_STYLE[m]
        dash = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
        parts.append(f'<line x1="{lx}" y1="{leg_y}" x2="{lx + 20}" y2="{leg_y}" stroke="{st["color"]}" stroke-width="2.6"{dash}/>')
        parts.append(f'<text x="{lx + 26}" y="{leg_y + 4}" font-family="Liberation Sans,Arial,sans-serif" font-size="11" fill="#101d26">{html.escape(st["short"])}</text>')

    # Bottom row: Panel C (Stage 1 mean SR) vs Panel D (Stage 2 4-step median steps to >=80%)
    order = ["goal_contrastive", "goal_obs", "goal_exemplar", "onehot", "goal_substate"]
    by0 = 356
    row_h = 38

    # Panel C: Stage 1 atomic skill proficiency
    cx0, cx1 = 166, 434
    parts.append('<text x="20" y="330" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11.2" fill="#101d26" font-weight="bold">C · STAGE 1 ATOMIC SKILL MEAN SR (HIGHER = BETTER)</text>')
    for frac in (0.0, 0.5, 1.0):
        xx = cx0 + frac * (cx1 - cx0)
        parts.append(f'<line x1="{xx:.1f}" y1="{by0 - 4}" x2="{xx:.1f}" y2="{by0 + len(order) * row_h - 10}" stroke="#e3e6e0" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{by0 + len(order) * row_h + 6}" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" fill="#4e6067">{int(frac * 100)}%</text>')

    # Panel D: Stage 2 4-step speed (median steps to >=80% eval — lower is better!)
    dx0, dx1 = 594, 882
    max_s = 1_000_000.0
    parts.append('<text x="510" y="330" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11.2" fill="#006e68" font-weight="bold">D · STAGE 2 4-STEP STEPS TO ≥80% (LOWER = FASTER)</text>')
    for ks in (0, 250, 500, 750, 1000):
        xx = dx0 + (ks * 1000.0 / max_s) * (dx1 - dx0)
        parts.append(f'<line x1="{xx:.1f}" y1="{by0 - 4}" x2="{xx:.1f}" y2="{by0 + len(order) * row_h - 10}" stroke="#e3e6e0" stroke-width="1"/>')
        lbl = "1.0M" if ks == 1000 else f"{ks}k"
        parts.append(f'<text x="{xx:.1f}" y="{by0 + len(order) * row_h + 6}" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" fill="#4e6067">{lbl}</text>')

    t4_runs = [r for r in goal_s2["runs"] if r["summary"]["task"] == "unlock_open_pick_place"]
    for i, m in enumerate(order):
        y = by0 + i * row_h
        st = METHOD_STYLE[m]
        sr1 = float(goal_s1[m]["mean_success"])
        parts.append(f'<text x="{cx0 - 10}" y="{y + 15}" text-anchor="end" font-family="Liberation Sans,Arial,sans-serif" font-size="11.5" fill="#101d26" font-weight="bold">{html.escape(st["short"])}</text>')
        parts.append(f'<rect x="{cx0}" y="{y + 2}" width="{cx1 - cx0}" height="18" rx="3" fill="#eceee9"/>')
        parts.append(f'<rect x="{cx0}" y="{y + 2}" width="{sr1 * (cx1 - cx0):.1f}" height="18" rx="3" fill="{st["color"]}" fill-opacity="0.85"/>')
        parts.append(f'<text x="{cx1 + 8}" y="{y + 15}" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11" fill="#101d26" font-weight="bold">{100 * sr1:.1f}%</text>')

        m_runs = [r["summary"] for r in t4_runs if r["summary"]["method"] == m]
        s80_vals = [r["steps_to_eval_80"] for r in m_runs if not np.isnan(r["steps_to_eval_80"])]
        f1_vals = [r["steps_to_first_success"] for r in m_runs if not np.isnan(r["steps_to_first_success"])]
        med80 = float(np.median(s80_vals)) if s80_vals else max_s
        med1 = float(np.median(f1_vals)) if f1_vals else max_s
        w80 = min(1.0, med80 / max_s) * (dx1 - dx0)
        w1 = min(1.0, med1 / max_s) * (dx1 - dx0)
        parts.append(f'<rect x="{dx0}" y="{y + 2}" width="{dx1 - dx0}" height="18" rx="3" fill="#eceee9"/>')
        parts.append(f'<rect x="{dx0}" y="{y + 2}" width="{w80:.1f}" height="18" rx="3" fill="{st["color"]}" fill-opacity="0.82"/>')
        # Tiny darker notch for discovery time inside the bar
        parts.append(f'<rect x="{dx0}" y="{y + 2}" width="{w1:.1f}" height="18" rx="2" fill="{st["color"]}"/>')
        parts.append(f'<text x="{dx1 + 8}" y="{y + 15}" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11" fill="{st["color"]}" font-weight="bold">{med80 / 1000.0:.0f}k</text>')

    parts.append('<text x="480" y="574" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="10.5" fill="#4e6067">Panel D: dark left segment = median 1st discovery; full bar = median steps to ≥80% eval (all 5 seeds reach 100% final).</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_contrastive_hilp_diagram() -> str:
    """Two-panel schematic: how Contrastive HILP learns phi(s) and how a new goal g is specified."""
    return """
    <svg viewBox="0 0 960 284" role="img" aria-label="How Contrastive HILP learns temporal encoder phi and steers toward a goal snapshot">
      <defs>
        <marker id="hilp-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#101d26"/>
        </marker>
        <marker id="hilp-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#006e68"/>
        </marker>
      </defs>
      <rect x="0" y="0" width="960" height="284" fill="#ffffff"/>

      <!-- PANEL A: STAGE 1 SELF-SUPERVISED TRAINING -->
      <rect x="16" y="12" width="456" height="260" rx="6" fill="#faf9f4" stroke="#d9dcd7"/>
      <text x="32" y="34" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11" fill="#006e68" font-weight="bold">A · STAGE 1: LEARN TEMPORAL ENCODER φ (SELF-SUPERVISED)</text>

      <rect x="30" y="54" width="120" height="44" rx="5" fill="#ffffff" stroke="#101d26" stroke-width="1.5"/>
      <text x="90" y="73" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.4" fill="#101d26" font-weight="bold">pair (s_t, s_t+k)</text>
      <text x="90" y="89" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="10" fill="#4e6067">same ep · k = 1..14</text>

      <rect x="178" y="54" width="112" height="44" rx="5" fill="#e6f3f1" stroke="#006e68" stroke-width="1.8"/>
      <text x="234" y="73" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.8" fill="#006e68" font-weight="bold">Encoder φ(obs)</text>
      <text x="234" y="89" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="10" fill="#006e68">obs → 16-D latent</text>

      <rect x="318" y="50" width="138" height="52" rx="5" fill="#fbf4d7" stroke="#c58b00" stroke-width="1.6"/>
      <text x="387" y="70" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.5" fill="#101d26" font-weight="bold">InfoNCE Loss</text>
      <text x="387" y="85" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="9.8" fill="#6e5700">pull close ||φ(s_t)−φ(s_t+k)||</text>
      <text x="387" y="97" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="9.8" fill="#6e5700">push random states apart</text>

      <path d="M 150 76 L 174 76" fill="none" stroke="#101d26" stroke-width="1.5" marker-end="url(#hilp-ink)"/>
      <path d="M 290 76 L 314 76" fill="none" stroke="#101d26" stroke-width="1.5" marker-end="url(#hilp-ink)"/>

      <!-- HER block -->
      <rect x="32" y="128" width="424" height="62" rx="5" fill="#ffffff" stroke="#ccd1cc" stroke-width="1.2"/>
      <text x="46" y="149" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.5" fill="#101d26" font-weight="bold">Hindsight Relabeling (HER) + Atomic PPO:</text>
      <text x="46" y="166" font-family="Liberation Sans,Arial,sans-serif" font-size="10.8" fill="#273842">Compute unit direction u = (φ(g) − φ(s)) / ||φ(g) − φ(s)|| and train π(a | s, u, dist)</text>
      <text x="46" y="182" font-family="Liberation Sans,Arial,sans-serif" font-size="10.8" fill="#4e6067">on both atomic goals and future rollout states g = s_t+k (zero masks or task IDs).</text>

      <rect x="32" y="206" width="424" height="50" rx="5" fill="#e6f3f1" stroke="#006e68" stroke-width="1.2"/>
      <text x="46" y="226" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.2" fill="#006e68" font-weight="bold">Why it works on pixels &amp; state:</text>
      <text x="46" y="244" font-family="Liberation Sans,Arial,sans-serif" font-size="10.6" fill="#101d26">Static/uncontrollable clutter stays fixed across (s_t, s_t+k) and cancels out in φ.</text>

      <!-- PANEL B: SPECIFYING A NEW TASK / ZERO-SHOT STEERING -->
      <rect x="488" y="12" width="456" height="260" rx="6" fill="#faf9f4" stroke="#d9dcd7"/>
      <text x="504" y="34" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="11" fill="#006e68" font-weight="bold">B · NEW TASK: 1 GOAL SNAPSHOT → AUTO-ROTATING DIRECTION</text>

      <rect x="504" y="54" width="118" height="44" rx="5" fill="#ffffff" stroke="#101d26" stroke-width="1.5"/>
      <text x="563" y="73" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.8" fill="#101d26" font-weight="bold">1 Goal Photo g</text>
      <text x="563" y="89" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="9.8" fill="#4e6067">finished scene once</text>

      <rect x="650" y="54" width="128" height="44" rx="5" fill="#e6f3f1" stroke="#006e68" stroke-width="1.8"/>
      <text x="714" y="73" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.5" fill="#006e68" font-weight="bold">u(s) = φ(g)−φ(s)</text>
      <text x="714" y="89" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="9.8" fill="#006e68">frozen φ · recomputed/tick</text>

      <rect x="806" y="54" width="122" height="44" rx="5" fill="#edf2f7" stroke="#101d26" stroke-width="1.5"/>
      <text x="867" y="73" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.8" fill="#101d26" font-weight="bold">Policy π(a|s,u)</text>
      <text x="867" y="89" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="9.8" fill="#4e6067">0-shot or sparse RL</text>

      <path d="M 622 76 L 646 76" fill="none" stroke="#101d26" stroke-width="1.5" marker-end="url(#hilp-ink)"/>
      <path d="M 778 76 L 802 76" fill="none" stroke="#101d26" stroke-width="1.5" marker-end="url(#hilp-ink)"/>

      <!-- Mini latent trajectory box -->
      <rect x="504" y="114" width="424" height="142" rx="5" fill="#ffffff" stroke="#ccd1cc" stroke-width="1.2"/>
      <text x="518" y="134" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" fill="#4e6067" font-weight="bold">LATENT TRAJECTORY IN φ-SPACE (UNSEEN 4-STEP CHAIN)</text>

      <circle cx="546" cy="196" r="16" fill="#edf2f7" stroke="#4a5568" stroke-width="1.6"/>
      <text x="546" y="200" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10" fill="#101d26" font-weight="bold">φ(s₀)</text>
      <text x="546" y="226" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="9.8" fill="#4e6067">start</text>

      <circle cx="654" cy="168" r="16" fill="#d7f3e3" stroke="#006e68" stroke-width="1.6"/>
      <text x="654" y="172" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="9.5" fill="#006e68" font-weight="bold">SwA</text>
      <text x="654" y="198" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="9.6" fill="#006e68">89% 0-shot!</text>

      <circle cx="766" cy="178" r="16" fill="#fbf4d7" stroke="#c58b00" stroke-width="1.6"/>
      <text x="766" y="182" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="9.5" fill="#6e5700" font-weight="bold">Open</text>
      <text x="766" y="208" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="9.6" fill="#6e5700">u rotates</text>

      <circle cx="882" cy="160" r="18" fill="#006e68" stroke="#101d26" stroke-width="1.8"/>
      <text x="882" y="164" text-anchor="middle" font-family="JetBrains Mono,Liberation Mono,monospace" font-size="10.2" fill="#ffffff" font-weight="bold">φ(g)</text>
      <text x="882" y="192" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="9.8" fill="#006e68" font-weight="bold">goal photo</text>

      <path d="M 562 192 L 635 173" fill="none" stroke="#006e68" stroke-width="2.1" marker-end="url(#hilp-teal)"/>
      <path d="M 671 170 L 746 176" fill="none" stroke="#006e68" stroke-width="2.1" stroke-dasharray="4 3" marker-end="url(#hilp-teal)"/>
      <path d="M 783 175 L 860 163" fill="none" stroke="#006e68" stroke-width="2.1" stroke-dasharray="4 3" marker-end="url(#hilp-teal)"/>

      <text x="716" y="246" text-anchor="middle" font-family="Liberation Sans,Arial,sans-serif" font-size="10.1" fill="#273842">As each step completes, its component vanishes from φ(g)−φ(s), steering toward the rest.</text>
    </svg>"""


def build_explainer(
    stage1_fixed_path: Path,
    stage1_rand_path: Path,
    v1_path: Path,
    v2_path: Path,
    rand_path: Path,
    flat_path: Path,
    flat_explore_path: Path,
    goal_s1_dir: Path,
    goal_s2_path: Path,
    out_html: Path,
) -> Path:
    s1_fixed = json.loads(stage1_fixed_path.read_text())
    s1_rand = json.loads(stage1_rand_path.read_text())
    v1 = json.loads(v1_path.read_text())
    v2 = json.loads(v2_path.read_text())
    rand = json.loads(rand_path.read_text())
    flat = json.loads(flat_path.read_text())
    flat_explore = json.loads(flat_explore_path.read_text())
    goal_s2 = json.loads(goal_s2_path.read_text())
    goal_s1 = {
        m: json.loads((goal_s1_dir / f"stage1_{m}_summary.json").read_text())
        for m in goal_s2["methods"]
    }

    module = Path(__file__).resolve().parent
    trace = (module.parent / "research/everyday_capacity/trace.json").read_text()
    architecture = (module / "everyday/architecture.html").read_text().replace(
        "__WRIST_TRACE__", trace.strip().replace("<", r"\u003c")
    )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mini-Workbench · Exploration and wrist policy architecture</title>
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
  --mono:"JetBrains Mono","Liberation Mono",monospace;
  --serif:"Times New Roman","Liberation Serif",serif;
}}
* {{box-sizing:border-box}}
body {{margin:0;background:var(--paper);color:var(--ink);font:15.5px/1.55 "Liberation Sans","Helvetica Neue",Arial,sans-serif}}
.wrap {{width:min(93%,1140px);margin:auto}}
a {{color:var(--sea);text-underline-offset:.2em;text-decoration-thickness:1px}}
h1,h2,h3,p,figure {{margin:0}}
h1,h2 {{font:normal clamp(28px,3.2vw,44px)/1.06 var(--serif);letter-spacing:-.026em;text-wrap:balance}}
h1 {{font-size:clamp(38px,4.2vw,56px);line-height:1.0}}
h1 em {{font-style:normal;background:linear-gradient(transparent 74%,var(--gold) 74% 91%,transparent 91%)}}
h2 {{margin-bottom:8px}}
h3 {{font-size:16.5px;line-height:1.3;margin-bottom:6px}}
ul {{margin:8px 0 0;padding-left:18px}}
li {{margin:4px 0}}
code {{font:12.5px/1.4 var(--mono);background:#ecebe3;padding:1.5px 4.5px;border-radius:3px}}
.kicker,small,figcaption {{font:11.8px/1.48 var(--mono);letter-spacing:.025em}}
.kicker {{display:flex;align-items:center;gap:10px;color:var(--sea);text-transform:uppercase;letter-spacing:.09em;font-weight:bold;margin-bottom:8px}}
.kicker:before {{content:"";width:24px;height:2px;background:currentColor}}
.muted {{color:var(--muted)}}
header {{border-bottom:1px solid var(--ink);padding:13px 0;position:sticky;top:0;background:rgba(248,247,241,.96);backdrop-filter:blur(6px);z-index:10}}
header .wrap,nav {{display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap}}
.brand {{font-size:16px;font-weight:bold;letter-spacing:-.03em}}
.brand span {{font-weight:normal;border-left:1px solid var(--rule);padding-left:10px;margin-left:8px;color:var(--muted)}}
nav a {{color:var(--ink);text-decoration:none;font-size:12.8px}}
nav a:hover {{color:var(--sea);text-decoration:underline}}
.hero {{padding:28px 0 24px;border-bottom:1px solid var(--rule)}}
.hero-grid {{display:grid;grid-template-columns:1.25fr 1fr;gap:26px;align-items:end}}
.lead {{font-size:16.5px;line-height:1.48;color:#273842;margin-top:12px}}
.summary-box {{background:var(--card);border:1px solid var(--rule);border-left:4px solid var(--sea);padding:14px 16px;border-radius:4px}}
.summary-box li {{font-size:13.5px}}
section {{padding:30px 0;border-bottom:1px solid var(--rule);scroll-margin-top:72px}}
.grid-3 {{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-top:14px}}
.card {{background:var(--card);border:1px solid var(--rule);border-radius:6px;padding:15px 17px}}
.card.good {{border-top:3px solid var(--sea)}}
.card.note {{border-top:3px solid #c58b00}}
.badge {{display:inline-block;font:10.5px/1.2 var(--mono);text-transform:uppercase;letter-spacing:.07em;padding:2.5px 6px;border-radius:3px;margin-bottom:7px;font-weight:bold}}
.badge.good {{background:var(--sea-soft);color:var(--sea)}}
.badge.note {{background:var(--gold-soft);color:#6e5700}}
.metrics {{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-top:18px}}
.metric {{background:var(--card);border:1px solid var(--rule);border-radius:6px;padding:12px 14px}}
.metric strong {{display:block;font:normal 26px/1.08 var(--serif);letter-spacing:-.02em;margin:3px 0}}
.metric strong.bad {{color:var(--warn)}}
.metric strong.good {{color:var(--sea)}}
figure {{margin-top:14px;background:var(--card);border:1px solid var(--rule);border-radius:6px;padding:14px}}
figcaption {{color:var(--muted);margin-top:8px}}
svg {{width:100%;height:auto;display:block}}
.toolbar {{display:flex;align-items:center;gap:7px;flex-wrap:wrap;margin-bottom:10px}}
.toolbar span {{font:bold 11px/1 var(--mono);color:var(--muted);text-transform:uppercase;margin-right:4px}}
.toolbar button {{font:12px/1.2 var(--mono);padding:5px 10px;border-radius:4px;border:1px solid var(--rule);background:#faf9f4;color:var(--ink);cursor:pointer}}
.toolbar button.active {{background:var(--ink);color:#ffffff;border-color:var(--ink)}}
footer {{padding:20px 0 34px;font-size:12.5px;color:var(--muted)}}
@media (max-width:860px) {{
  .hero-grid,.grid-3,.metrics {{grid-template-columns:1fr}}
}}
{(module / "everyday/architecture.css").read_text()}</style>
</head>
<body>

<header>
  <div class="wrap">
    <div class="brand">Mini-Workbench RL <span><a href="#architecture">Wrist network ↓</a></span></div>
    <nav>
      <a href="#setup">0. Setup</a>
      <a href="#rnd">1. RND</a>
      <a href="#fixed">2. Fixed</a>
      <a href="#hacking">3. Seeds</a>
      <a href="#sac">4. SAC</a>
      <a href="#randomized">5. Rand</a>
      <a href="#flat">6. Flat</a>
      <a href="#curricula">7. Curricula</a>
      <a href="#goals">8. Goal Reps</a>
      <a href="#takeaways">9. SO-101</a>
    </nav>
  </div>
</header>

<main class="wrap">
  <div class="hero">
    <div class="kicker">26 Dec 2026 · 390-Run Local Study · Skill-Transfer, Flat Curricula &amp; Goal Representations</div>
    <div class="hero-grid">
      <div>
        <h1>Composing atomic skills under <em>sparse rewards</em></h1>
        <p class="lead">
          Given a multi-task atomic manipulation policy (drawers, switches, pick-and-place),
          what exploration methods, curricula, and goal representations solve unseen multi-step chains
          from <strong>terminal-only reward</strong> in a single flat continuous network?
        </p>
      </div>
      <div class="summary-box">
        <div class="badge good">Key Findings · 5 Seeds Across 5 Regimes</div>
        <ul>
          <li><strong>Contrastive HILP goals crush opaque one-hots:</strong> Conditioning on <code>φ(g)−φ(s)</code> from a single solved snapshot hits <strong>89% zero-shot step-1 unlock</strong>, <strong>10.4× faster</strong> 4-step discovery (24k vs. 250k), and <strong>4.4× faster</strong> solve to ≥80% (164k vs. 721k).</li>
          <li><strong>Simple gated curiosity beats complex curricula:</strong> On flat 3- &amp; 4-step chains, <code>Gated BN-RND</code> and <code>Slow-Fit RND</code> both hit <strong>10/10 = 1.00</strong>, beating <code>Go-Explore-lite</code> (0/5 on 4-step) and <code>Jump-Start + SIL</code> (9/10).</li>
          <li><strong>Terminal-only masks backfire:</strong> Specifying only <code>block_in_tray=1</code> creates a myopic Stage 1 attractor (fly straight to empty tray), slowing transfer below neutral one-hot.</li>
          <li><strong>Atomic prior is decisive:</strong> On flat 3-step, <code>Scratch + BN-RND</code> scores <strong>0/5 (0.02)</strong> vs. <strong>5/5 (1.00)</strong> for <code>Transfer + Gated BN-RND</code>.</li>
        </ul>
      </div>
    </div>

    <div class="metrics">
      <div class="metric">
        <small>Contrastive HILP vs. One-Hot (4-Step)</small>
        <strong class="good">4.4× faster</strong>
        <small class="muted">164k vs. 721k steps to ≥80% (10.4× discovery)</small>
      </div>
      <div class="metric">
        <small>Flat 3- &amp; 4-Step Curricula</small>
        <strong class="good">10/10 (1.00)</strong>
        <small class="muted">Gated BN-RND &amp; Slow-Fit RND (0 collapses)</small>
      </div>
      <div class="metric">
        <small>Flat 3-Step (Zero-Init Slot 8)</small>
        <strong class="good">0/5 → 5/5</strong>
        <small class="muted">Scratch BN-RND (0.02) vs. Transfer (1.00)</small>
      </div>
      <div class="metric">
        <small>Local Throughput</small>
        <strong class="good">1.45M / sec</strong>
        <small class="muted">390 runs (412M steps) on M4 Pro VM</small>
      </div>
    </div>
  </div>

  <!-- SECTION 0 -->
  <section id="setup">
    <div class="kicker">Section 0 · Environment &amp; Stage 1</div>
    <h2>Fully observable 2D workbench + 8 atomic skills</h2>
    <p>
      Every prerequisite leaves a visible mark in state (<code>OBS_DIM = 25</code> fixed, <code>31</code> randomized),
      isolating exploration and credit assignment from memory.
    </p>
    <figure>
      {_svg_workbench_diagram()}
      <figcaption><strong>Left:</strong> Locked drawer resists at <code>d ≤ 0.06</code> while SwB and Block are masked. <strong>Right:</strong> 5-step chain (<code>SwA → Slider → Open → Pick → Place in Tray</code>) pays <code>+1.0</code> only on released placement.</figcaption>
    </figure>
    <figure>
      {_svg_stage1_bars(s1_fixed, s1_rand)}
      <figcaption><strong>Stage 1 pretraining:</strong> One shared continuous MLP trained across all 8 skills. Open-loop oracle chain composition: <strong>100% / 100%</strong> fixed; <strong>85.9% / 65.6%</strong> randomized (4-step / 5-step).</figcaption>
    </figure>
  </section>

  <!-- SECTION 1 -->
  <section id="rnd">
    <div class="kicker">Section 1 · Curiosity Mechanics</div>
    <h2>How RND works—and why normalization controls decay</h2>
    <p>
      RND rewards MSE between a trainable predictor and a frozen random target; dividing by a fixed initial scale preserves natural decay, whereas per-batch standardization cancels it out.
    </p>
    <figure>
      {_svg_rnd_diagram(v2)}
      <figcaption><strong>Left:</strong> Identical networks diverge solely at normalization. <strong>Right:</strong> Measured bonuses on fixed 5-step (5-seed mean): decaying RND drops 300× while batch-norm RND (<code>0.052</code>) and RE3 (<code>0.107</code>) stay flat.</figcaption>
    </figure>
  </section>

  <!-- SECTION 2: FIXED LAYOUT -->
  <section id="fixed">
    <div class="kicker">Section 2 · Fixed-Layout Benchmark (100 Runs)</div>
    <h2>Success trajectories &amp; three-bottleneck breakdown</h2>
    <p>
      Greedy eval success (64 starts, mean ± SEM across 5 seeds) and per-bottleneck split: <strong>Discovery</strong>, <strong>Conversion</strong>, and <strong>Retention</strong>.
    </p>
    <figure>
      <div class="toolbar" id="curve-filters">
        <span>Highlight:</span>
        <button class="active" data-filter="all">All 10</button>
        <button data-filter="curiosity">PPO + Curiosity</button>
        <button data-filter="ppo">Plain PPO vs. SIL</button>
        <button data-filter="sac">Off-Policy SAC</button>
      </div>
      {_svg_learning_curves(v2)}
    </figure>
    <figure>
      {_svg_bottlenecks(v2, "unlock_open_pick_place", "FIXED 4-STEP · unlock_open_pick_place (5 SEEDS, 600K STEPS)", 0.80, ("ppo_rnd",))}
    </figure>
    <figure>
      {_svg_bottlenecks(v2, "double_lock_pick_place", "FIXED 5-STEP · double_lock_pick_place (5 SEEDS, 600K STEPS)", 0.80, ("ppo_rnd",))}
      <figcaption><strong>Annotations:</strong> Col 1 = median steps to 1st win; Col 2 = median post-discovery steps to gate; Col 3 = pale top bar is Peak, solid bottom bar is Final (last 3), red <code>−k</code> = collapse count. On 5-step, <code>PPO</code> and <code>PPO + SIL</code> share 3/5 discovery, but SIL converts 3/3 vs. 1/3 for plain PPO.</figcaption>
    </figure>
  </section>

  <!-- SECTION 3: HACKING & SEEDS -->
  <section id="hacking">
    <div class="kicker">Section 3 · Retention &amp; Reward Hacking</div>
    <h2>Distractor detours and every individual fixed seed</h2>
    <figure>
      {_svg_distractor_and_seed_matrix(v2)}
      <figcaption><strong>Left:</strong> Late distractor detours during greedy eval—<code>PPO + RND (decaying)</code> hits <strong>0.0%</strong> while <code>RND (BN)</code> (13.3%) and <code>RE3</code> (20.7%) keep detouring. <strong>Right:</strong> Only <code>PPO + RND (decaying)</code> scores 10/10 green checkmarks.</figcaption>
    </figure>
  </section>

  <!-- SECTION 4: OFF-POLICY SAC -->
  <section id="sac">
    <div class="kicker">Section 4 · Off-Policy Discrete SAC</div>
    <h2>Fixing auto-α collapse vs. the 5-step discovery gap</h2>
    <p>
      Uncapped auto-<code>α ≤ 1.0</code> caused 7/10 collapses on 4-step once solving lowered entropy; bounding <code>α in [0.015, 0.08]</code> eliminated collapses (<code>5/5 = 1.00</code>, with success replay cutting conversion steps 38%), though single-Q SAC still lagged on 5-step discovery (1/5 fixed, 2/5 randomized).
    </p>
    <figure>
      {_svg_sac_comparison(v1, v2)}
    </figure>
  </section>

  <!-- SECTION 5: RANDOMIZED LAYOUTS -->
  <section id="randomized">
    <div class="kicker">Section 5 · Randomized Fixture Layouts Across Both Stages (100 Runs)</div>
    <h2>Moving all five fixtures every episode + hybrid bonuses</h2>
    <p>
      Randomizing Switch A, Button C, Tray, Drawer, and Slider every episode tests whether global RND survives 10-dim pose shifts—and pits it against <strong>Success-Gated RE3</strong> and <strong>Decaying NovelD</strong>.
    </p>
    <figure>
      {_svg_randomized_results(rand)}
      <figcaption><strong>Top (A–B):</strong> Closed-loop Stage 2 policies beat the 65.6% open-loop 5-step oracle by retrying missed skills (<code>Gated RE3</code> hits <strong>0.68</strong>). <strong>Bottom (C–D):</strong> <code>RND (decaying)</code> settles to a ~15× higher floor (<code>0.002</code>) yet still solves 10/10 cleanly; <code>Gated RE3</code> (magenta) discovers fastest (28k) then shuts off cleanly to <strong>0.0000</strong>.</figcaption>
    </figure>
    <figure>
      {_svg_bottlenecks(rand, "unlock_open_pick_place", "RANDOMIZED 4-STEP · unlock_open_pick_place (GATE ≥75%, 85.9% ORACLE)", 0.75, ("ppo_episodic_gated", "ppo_rnd", "ppo_noveld"))}
    </figure>
    <figure>
      {_svg_bottlenecks(rand, "double_lock_pick_place", "RANDOMIZED 5-STEP · double_lock_pick_place (GATE ≥55%, 65.6% ORACLE)", 0.55, ("ppo_episodic_gated", "ppo_rnd"))}
      <figcaption><strong>Takeaway:</strong> All curiosity PPO variants solve 5/5 randomized seeds (vs. 1/5 plain PPO). <code>Gated RE3</code> cuts 4-step wins-to-80% by 62% and 5-step distractors 20× (<code>0.2%</code> vs. <code>4.1%</code> ungated); <code>Decaying NovelD</code> cuts the randomized RND floor in half (<code>0.0010</code>) with fastest 4-step discovery (21k).</figcaption>
    </figure>
  </section>

  <!-- SECTION 6: FLAT END-TO-END CONTINUOUS TRANSFER -->
  <section id="flat">
    <div class="kicker">Section 6 · Flat End-to-End Continuous Transfer (90 Runs, No Skill Router)</div>
    <h2>One 9-slot network fine-tuned end-to-end in continuous space</h2>
    <p>
      Matching SO-101's command-conditioned Workbench policy: one flat continuous MLP (<code>obs + one_hot[9] → (dx, dy, grip)</code>) trained on slots 0–7 in Stage 1 (92.6% mean), then fully fine-tuned on zero-initialized slot 8 with <code>AR(1) ρ = 0.70</code> and KL-adaptive LR (1.6M steps/seed).
    </p>
    <figure>
      {_svg_flat_curves(flat)}
      <figcaption><strong>Left (2-step):</strong> Even plain slot-8 transfer doubles conversion over scratch (4/5 vs. 2/5), and all transfer + curiosity variants hit 5/5. <strong>Right (3-step):</strong> <code>Scratch + BN-RND</code> discovers late (745k) and fails to convert (<strong>0/5</strong>, 0.02 final), whereas <code>Transfer + Gated BN-RND</code> discovers <strong>5.9× faster</strong> (127k) and hits <strong>5/5 = 1.00</strong>.</figcaption>
    </figure>
    <figure>
      {_svg_bottlenecks(flat, "open_and_flip", "FLAT 2-STEP · open_and_flip (5 SEEDS, 1.6M CONTINUOUS STEPS)", 0.80, ("transfer_rnd_bn_gated", "transfer_rnd"))}
    </figure>
    <figure>
      {_svg_bottlenecks(flat, "unlock_open_flip", "FLAT 3-STEP · unlock_open_flip (5 SEEDS, 1.6M CONTINUOUS STEPS)", 0.80, ("transfer_rnd_bn_gated",))}
      <figcaption><strong>Goldilocks decay finding:</strong> On per-tick continuous rollouts (4,096 frames/update), fixed-scale <code>RND</code> over-fitted to <code>0.0000</code> before 3-step discovery (3/5 solved, 0.46 final). Ungated <code>BN-RND</code> solved 5/5 (127k) with slight late noise (0.95); <strong>Success-Gated BN-RND</strong> kept the 127k discovery and hit <strong>10/10 = 1.00</strong> with zero collapses.</figcaption>
    </figure>
  </section>

  <!-- SECTION 7: FLAT EXPLORATION & CURRICULA -->
  <section id="curricula">
    <div class="kicker">Section 7 · Flat 3- &amp; 4-Step Exploration &amp; Curricula (50 Runs)</div>
    <h2>Simple gated or slow-fit RND beats Go-Explore-lite and Jump-Start</h2>
    <p>
      Testing bitter-lesson-pilled exploration mechanisms on flat 3-step and 4-step continuous chains (2.0M steps/seed):
      <code>Gated BN-RND</code>, Burda-style <code>Slow-Fit RND</code> (<code>update_proportion = 0.0625</code>),
      <code>+SIL</code>, <code>Go-Explore-lite</code> (RND-ranked state-reset archive), and <code>Jump-Start + SIL</code>.
    </p>
    <figure>
      {_svg_flat_explore_curves(flat_explore)}
      <figcaption><strong>Result:</strong> Both <code>Gated BN-RND</code> (130k / 250k discovery) and <code>Slow-Fit RND</code> (404k discovery, fastest 4-step conversion at 643k total) hit <strong>10/10 = 1.00</strong> with zero collapses. <code>Go-Explore-lite</code> collapsed to 3/5 (3-step) and <strong>0/5 (4-step)</strong> as distractor states polluted the raw-RND reset archive; <code>Jump-Start + SIL</code> reached 9/10 but slowed conversion by halving on-policy actor ticks.</figcaption>
    </figure>
  </section>

  <!-- SECTION 8: REPLACING OPAQUE ONE-HOT GOALS -->
  <section id="goals">
    <div class="kicker">Section 8 · Replacing Opaque One-Hot Goal Vectors (50 Runs)</div>
    <h2>Self-supervised contrastive goals (HILP) accelerate 4-step transfer 4.4×</h2>
    <p>
      Comparing five flat continuous goal spaces under identical <code>Gated BN-RND</code> fine-tuning:
      opaque <code>One-Hot</code>, single solved-scene <code>Goal Photo + HER</code>, terminal-only <code>Sparse Mask</code>,
      16-photo <code>Exemplar (μ−s, σ)</code>, and self-supervised temporal-distance <code>Contrastive HILP (φ(g)−φ(s))</code>.
    </p>
    <figure>
      {_svg_contrastive_hilp_diagram()}
      <figcaption><strong>How Contrastive HILP works:</strong> Stage 1 trains <code>φ(obs) → 16-D</code> purely from rollout pairs <code>(s_t, s_t+k)</code> via InfoNCE + HER—no masks or task schemas. At test time, pass <strong>one</strong> solved-scene snapshot <code>g</code>; recomputing <code>φ(g) − φ(s)</code> every tick auto-rotates the target direction as each step completes.</figcaption>
    </figure>
    <div class="grid-3">
      <div class="card good">
        <div class="badge good">Required In Advance</div>
        <h3>1 solved snapshot (or K averaged)</h3>
        <p>Only a target observation <code>g</code> of the finished scene—on SO-101, stage the desk once and snap 1 photo (or average <code>φ(g_k)</code> over a few arm poses to cancel nuisance clutter). Zero reward shaping, masks, or skill IDs.</p>
      </div>
      <div class="card note">
        <div class="badge note">New Task · Zero-Shot</div>
        <h3>Direct 0-shot vs. waypoint photos</h3>
        <p>Feed <code>φ(g) − φ(s)</code> into the frozen policy: visible 1-step gaps execute 0-shot (<strong>89%</strong> Switch A unlock at <code>t = 0</code>). For unseen multi-step causal chains, either pass <strong>2–3 waypoint photos</strong> <code>[g₁, g₂, g_final]</code> (advancing when <code>||φ(g_i)−φ(s)||</code> is small) or run short sparse RL (<strong>4.4×</strong> faster than one-hot).</p>
      </div>
      <div class="card note">
        <div class="badge note">Observability Catch</div>
        <h3>Needs visible goal differences</h3>
        <p><code>φ(g) − φ(s)</code> only steers toward changes visible in <code>g</code>. A narrow wrist crop staring at a tray hides distant switches/drawers—so real-robot goal photos should use an overview view (or pair with <code>Gated BN-RND</code> for hidden steps).</p>
      </div>
    </div>
    <figure>
      {_svg_goal_rep_comparison(goal_s1, goal_s2)}
      <figcaption><strong>Stage 1 vs. Stage 2 rank inversion:</strong> <code>Sparse Mask</code> scored #1 in Stage 1 (96.8%) yet finished <strong>last</strong> in Stage 2 (3/5 on 3-step; 881k on 4-step) because specifying only <code>block_in_tray=1</code> created a myopic attractor straight to the empty tray. Conversely, <code>Contrastive HILP</code> (trained via InfoNCE on Stage 1 transitions + HER) unlocked Switch A <strong>89% zero-shot at step 0</strong>, cutting 4-step discovery <strong>10.4×</strong> (24k vs. 250k) and solve time <strong>4.4×</strong> (164k vs. 721k).</figcaption>
    </figure>
  </section>

  <!-- SECTION 9: TAKEAWAYS -->
  <section id="takeaways">
    <div class="kicker">Section 9 · Takeaways for SO-101</div>
    <h2>What to port back to the robot arm</h2>
    <div class="grid-3">
      <div class="card good">
        <div class="badge good">1 · Goal Representation</div>
        <h3>Contrastive latent goals beat one-hots</h3>
        <p>Train a self-supervised temporal encoder <code>φ(obs)</code> via InfoNCE on Stage 1 rollouts and condition on <code>φ(g) − φ(s)</code> (+ HER). Works directly on wrist/overhead pixels, avoids terminal-mask myopic traps, and cut 4-step sparse transfer <strong>4.4×</strong>.</p>
      </div>
      <div class="card good">
        <div class="badge good">2 · Curiosity Scaling</div>
        <h3>Use Gated BN-RND or Slow-Fit RND</h3>
        <p>Multiply BN-RND by <code>clip(1 − sr / 0.5, 0, 1)</code> (fastest discovery, zero decay tuning) or subsample RND predictor updates to ~6%. Skip raw-RND Go-Explore state resets in continuous distractor-rich scenes.</p>
      </div>
      <div class="card note">
        <div class="badge note">3 · Credit Assignment</div>
        <h3>Add gated SIL on long chains</h3>
        <p>Pairing <code>Gated BN-RND</code> with gated SIL (detaching <code>log_std</code>) matched Slow-Fit RND's 4-step speed (643k) and prevents rare-win discard when discovery is ultra-sparse.</p>
      </div>
    </div>
  </section>
  {architecture}
</main>

<footer>
  <div class="wrap">
    Generated by <code>mini_workbench/build_explainer.py</code> · Full CSV data in
    <code>research/mini_workbench_v2.csv</code>, <code>research/mini_workbench_rand_v1.csv</code>,
    <code>research/mini_workbench_flat_v1.csv</code>, <code>research/mini_workbench_flat_explore_v1.csv</code>, and
    <code>research/mini_workbench_goal_reps_v1.csv</code>.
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
    parser = argparse.ArgumentParser(description="Build concise graph-first Mini-Workbench HTML explainer.")
    parser.add_argument("--stage1-fixed", type=Path, default=Path("outputs/mini_workbench/stage1/stage1_summary.json"))
    parser.add_argument("--stage1-rand", type=Path, default=Path("outputs/mini_workbench/stage1_rand/stage1_summary.json"))
    parser.add_argument("--v1", type=Path, default=Path("outputs/mini_workbench/benchmark_v1/benchmark_results.json"))
    parser.add_argument("--v2", type=Path, default=Path("outputs/mini_workbench/benchmark_v2/benchmark_results.json"))
    parser.add_argument("--rand", type=Path, default=Path("outputs/mini_workbench/benchmark_rand_v1/benchmark_results.json"))
    parser.add_argument("--flat", type=Path, default=Path("outputs/mini_workbench/flat_benchmark_merged/flat_benchmark_results.json"))
    parser.add_argument("--flat-explore", type=Path, default=Path("outputs/mini_workbench/flat_explore_v1/flat_benchmark_results.json"))
    parser.add_argument("--goal-s1-dir", type=Path, default=Path("outputs/mini_workbench/goal_stage1"))
    parser.add_argument("--goal-s2", type=Path, default=Path("outputs/mini_workbench/goal_stage2_v1/goal_benchmark_results.json"))
    parser.add_argument("--out", type=Path, default=Path("research/mini_workbench_explainer.html"))
    args = parser.parse_args()
    out = build_explainer(
        args.stage1_fixed,
        args.stage1_rand,
        args.v1,
        args.v2,
        args.rand,
        args.flat,
        args.flat_explore,
        args.goal_s1_dir,
        args.goal_s2,
        args.out,
    )
    print(f"Wrote {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
