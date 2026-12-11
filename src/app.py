"""Interface Streamlit/Plotly estilo IntelBase (Obsidian & Zinc) para simulação Monte Carlo PQC em canais degradados."""

from __future__ import annotations

import html
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.channel_simulator import LINK_PROFILES, LinkProfile
from src.crypto_primitives import get_pqc_execution_mode, run_crypto_benchmarks
from src.stats_analyzer import run_monte_carlo_suite

# Paleta Unificada IntelBase (Obsidian & Zinc)
COLORS = {
    "bg": "#09090B",
    "sidebar": "#0C0C0E",
    "card": "#111114",
    "pill": "#18181B",
    "grid": "#1F1F23",
    "border": "#27272A",
    "border_hover": "#3F3F46",
    "text": "#FAFAFA",
    "secondary": "#A1A1AA",
    "muted": "#71717A",
    "safe": "#34D399",
    "safe_solid": "#10B981",
    "warn": "#FBBF24",
    "warn_solid": "#F59E0B",
    "crit": "#F87171",
    "crit_solid": "#EF4444",
    "accent": "#3B82F6",
    "accent_light": "#60A5FA",
}

ALGO_COLORS: Dict[str, str] = {
    "X25519": "#34D399",
    "ECDSA-P256": "#38BDF8",
    "RSA-2048": "#818CF8",
    "ML-KEM-768": "#FBBF24",
    "ML-DSA-65": "#F87171",
}


def inject_intelbase_theme() -> None:
    """Aplica o Design System unificado Obsidian & Zinc estilo IntelBase."""
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

html, body, [data-testid="stAppViewContainer"], .stApp {
    background-color: #09090B !important;
    color: #FAFAFA !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

#MainMenu { visibility: hidden !important; display: none !important; }
footer { visibility: hidden !important; display: none !important; }
[data-testid="stDecoration"] { display: none !important; }
[data-testid="stStatusWidget"] { visibility: hidden; }

[data-testid="stHeader"] {
    background-color: rgba(9, 9, 11, 0.85) !important;
    backdrop-filter: blur(8px);
    border-bottom: 1px solid #1F1F23;
    height: 2.5rem;
}

[data-testid="stSidebar"] {
    background-color: #0C0C0E !important;
    border-right: 1px solid #27272A !important;
}

[data-testid="stSidebar"] * {
    color: #FAFAFA;
}

[data-testid="stSidebar"] .stCaption p,
[data-testid="stSidebar"] label p {
    color: #A1A1AA !important;
}

.block-container {
    padding-top: 1.4rem !important;
    padding-bottom: 2.4rem !important;
    max-width: 1440px !important;
}

.mono {
    font-family: 'JetBrains Mono', monospace !important;
    font-variant-numeric: tabular-nums;
}

/* 1. Top Target / Entity Header Bar */
.ib-entity-bar {
    background: #111114;
    border: 1px solid #27272A;
    border-radius: 8px;
    padding: 14px 18px;
    margin-bottom: 14px;
    transition: border-color 0.15s ease;
}
.ib-entity-bar:hover {
    border-color: #3F3F46;
}
.ib-entity-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    padding-bottom: 11px;
    border-bottom: 1px solid #1F1F23;
}
.ib-brand-kicker {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.10em;
    color: #71717A;
    display: block;
    margin-bottom: 2px;
}
.ib-entity-title {
    font-size: 1.28rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: #FAFAFA;
    margin: 0;
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
}
.ib-entity-meta-row {
    display: flex;
    flex-wrap: wrap;
    gap: 22px;
    padding-top: 10px;
    align-items: center;
}
.ib-meta-item {
    display: flex;
    align-items: center;
    gap: 7px;
    font-size: 0.76rem;
}
.ib-meta-label {
    color: #71717A;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-size: 0.68rem;
    font-weight: 600;
}
.ib-meta-val {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    color: #FAFAFA;
    font-size: 0.77rem;
}

/* Semantic Status Badges */
.ib-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 9999px;
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.71rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    white-space: nowrap;
}
.ib-badge-safe {
    background: rgba(16, 185, 129, 0.10);
    border: 1px solid rgba(16, 185, 129, 0.28);
    color: #34D399;
}
.ib-badge-warn {
    background: rgba(245, 158, 11, 0.10);
    border: 1px solid rgba(245, 158, 11, 0.28);
    color: #FBBF24;
}
.ib-badge-crit {
    background: rgba(239, 68, 68, 0.10);
    border: 1px solid rgba(239, 68, 68, 0.28);
    color: #F87171;
}
.ib-badge-info {
    background: rgba(59, 130, 246, 0.10);
    border: 1px solid rgba(59, 130, 246, 0.28);
    color: #60A5FA;
}
.ib-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: currentColor;
    display: inline-block;
}

/* KPI Strip Cards */
.ib-kpi {
    background: #111114;
    border: 1px solid #27272A;
    border-radius: 8px;
    padding: 13px 15px;
    height: 100%;
    transition: border-color 0.15s ease;
}
.ib-kpi:hover {
    border-color: #3F3F46;
}
.ib-kpi-label {
    font-size: 0.69rem;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #A1A1AA;
    font-weight: 600;
    margin-bottom: 6px;
}
.ib-kpi-value {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 1.55rem;
    font-weight: 600;
    color: #FAFAFA;
    line-height: 1.15;
    margin-bottom: 4px;
}
.ib-kpi-sub {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.72rem;
    color: #71717A;
}

/* 2. Assessment & Why This Score Cards */
.ib-assess-card {
    background: #111114;
    border: 1px solid #27272A;
    border-radius: 8px;
    padding: 16px 18px;
    height: 100%;
    transition: border-color 0.15s ease;
}
.ib-assess-card:hover {
    border-color: #3F3F46;
}
.ib-assess-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 10px;
    margin-bottom: 8px;
}
.ib-assess-title {
    font-size: 0.73rem;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #A1A1AA;
    font-weight: 600;
}
.ib-assess-score-row {
    display: flex;
    align-items: baseline;
    gap: 8px;
    margin-bottom: 10px;
}
.ib-assess-score {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 1.75rem;
    font-weight: 700;
    color: #FAFAFA;
    line-height: 1.05;
}
.ib-assess-denom {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    color: #71717A;
}
.ib-bar-track {
    width: 100%;
    height: 3px;
    background: #1F1F23;
    border-radius: 2px;
    overflow: hidden;
    margin-bottom: 12px;
}
.ib-bar-fill {
    height: 100%;
    border-radius: 2px;
}
.ib-why-header {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.67rem;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #71717A;
    margin-bottom: 8px;
    padding-top: 8px;
    border-top: 1px solid #1F1F23;
}
.ib-factor-list {
    display: flex;
    flex-direction: column;
    gap: 6px;
}
.ib-factor-row {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 0.78rem;
    color: #A1A1AA;
    line-height: 1.35;
}
.ib-delta {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.71rem;
    font-weight: 600;
    padding: 1px 6px;
    border-radius: 4px;
    min-width: 46px;
    text-align: center;
    flex-shrink: 0;
}
.ib-delta-pos {
    background: rgba(16, 185, 129, 0.10);
    border: 1px solid rgba(16, 185, 129, 0.28);
    color: #34D399;
}
.ib-delta-neg {
    background: rgba(239, 68, 68, 0.10);
    border: 1px solid rgba(239, 68, 68, 0.28);
    color: #F87171;
}
.ib-delta-warn {
    background: rgba(245, 158, 11, 0.10);
    border: 1px solid rgba(245, 158, 11, 0.28);
    color: #FBBF24;
}
.ib-delta-info {
    background: rgba(59, 130, 246, 0.10);
    border: 1px solid rgba(59, 130, 246, 0.28);
    color: #60A5FA;
}

/* 3. Timeline / Audit Log & Panels */
.ib-panel {
    background: #111114;
    border: 1px solid #27272A;
    border-radius: 8px;
    padding: 15px 18px;
    margin-bottom: 14px;
    transition: border-color 0.15s ease;
}
.ib-panel:hover {
    border-color: #3F3F46;
}
.ib-section-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #A1A1AA;
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.ib-log-list {
    display: flex;
    flex-direction: column;
}
.ib-log-row {
    display: grid;
    grid-template-columns: 138px 132px 1fr;
    gap: 12px;
    align-items: baseline;
    padding: 9px 4px;
    border-bottom: 1px solid #1F1F23;
    font-size: 0.81rem;
}
.ib-log-row:last-child {
    border-bottom: none;
    padding-bottom: 2px;
}
.ib-log-ts {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.73rem;
    color: #71717A;
    white-space: nowrap;
}
.ib-log-title {
    color: #FAFAFA;
    font-weight: 500;
    margin-right: 6px;
}
.ib-log-detail {
    color: #A1A1AA;
    font-size: 0.79rem;
}

/* 4. Entity / Protocol Pills */
.ib-pill-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
    align-items: center;
}
.ib-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 9999px;
    background: #18181B;
    border: 1px solid #27272A;
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.73rem;
    color: #FAFAFA;
    transition: border-color 0.15s ease;
}
.ib-pill:hover {
    border-color: #3F3F46;
}
.ib-pill-count {
    color: #71717A;
    font-size: 0.69rem;
}

div[data-testid="stPlotlyChart"] {
    background: #111114;
    border: 1px solid #27272A;
    border-radius: 8px;
    padding: 8px 10px 4px 10px;
    transition: border-color 0.15s ease;
}
div[data-testid="stPlotlyChart"]:hover {
    border-color: #3F3F46;
}

.stButton > button[kind="primary"] {
    background-color: #3B82F6 !important;
    color: #FAFAFA !important;
    font-weight: 600 !important;
    border: 1px solid #3B82F6 !important;
    border-radius: 6px !important;
    font-size: 0.82rem !important;
    transition: all 0.15s ease !important;
}
.stButton > button[kind="primary"]:hover {
    background-color: #2563EB !important;
    border-color: #60A5FA !important;
}
.stButton > button[kind="secondary"], .stDownloadButton > button {
    background-color: #111114 !important;
    color: #FAFAFA !important;
    border: 1px solid #27272A !important;
    border-radius: 6px !important;
    font-weight: 500 !important;
    font-size: 0.81rem !important;
    transition: border-color 0.15s ease !important;
}
.stButton > button[kind="secondary"]:hover, .stDownloadButton > button:hover {
    border-color: #3F3F46 !important;
    background-color: #18181B !important;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    border-bottom: 1px solid #27272A;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    padding: 8px 14px;
    color: #71717A;
    font-weight: 500;
    font-size: 0.84rem;
}
.stTabs [aria-selected="true"] {
    color: #FAFAFA !important;
    border-bottom: 2px solid #3B82F6 !important;
}

.katex, .katex * {
    color: #FAFAFA !important;
}

@media (max-width: 768px) {
    .ib-log-row {
        grid-template-columns: 1fr;
        gap: 4px;
    }
}
</style>
""",
        unsafe_allow_html=True,
    )


def _badge_html(label: str, tone: str = "info", dot: bool = True) -> str:
    cls = f"ib-badge ib-badge-{tone}"
    dot_el = '<span class="ib-dot"></span>' if dot else ""
    return f'<span class="{cls}">{dot_el}{html.escape(label)}</span>'


def render_kpi_card(label: str, value: str, subtitle: str) -> None:
    """Renderiza card KPI minimalista Obsidian."""
    st.markdown(
        f'<div class="ib-kpi">'
        f'<div class="ib-kpi-label">{html.escape(label)}</div>'
        f'<div class="ib-kpi-value">{html.escape(value)}</div>'
        f'<div class="ib-kpi-sub">{html.escape(subtitle)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_assessment_card(
    title: str,
    score: int,
    badge_text: str,
    tone: str,
    factors: List[Tuple[str, str, str]],
) -> None:
    """Renderiza card estilo IntelBase 'Assessment & Why This Score'."""
    bar_color = (
        COLORS["safe_solid"]
        if tone == "safe"
        else COLORS["warn_solid"]
        if tone == "warn"
        else COLORS["crit_solid"]
        if tone == "crit"
        else COLORS["accent"]
    )
    clamped = max(0, min(100, int(score)))
    rows_html = "".join(
        f'<div class="ib-factor-row">'
        f'<span class="ib-delta ib-delta-{d_tone}">{html.escape(delta)}</span>'
        f"<span>{desc_html}</span>"
        f"</div>"
        for delta, d_tone, desc_html in factors
    )
    st.markdown(
        f'<div class="ib-assess-card">'
        f'<div class="ib-assess-head">'
        f'<span class="ib-assess-title">{html.escape(title)}</span>'
        f"{_badge_html(badge_text, tone=tone)}"
        f"</div>"
        f'<div class="ib-assess-score-row">'
        f'<span class="ib-assess-score">{clamped}</span>'
        f'<span class="ib-assess-denom">/ 100</span>'
        f"</div>"
        f'<div class="ib-bar-track"><div class="ib-bar-fill" style="width:{clamped}%;background:{bar_color};"></div></div>'
        f'<div class="ib-why-header">Why this score · Breakdown</div>'
        f'<div class="ib-factor-list">{rows_html}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_audit_timeline(title: str, subtitle: str, events: List[Tuple[str, str, str, str, str]]) -> None:
    """Renderiza linhas estruturadas estilo log de inteligência."""
    rows = "".join(
        f'<div class="ib-log-row">'
        f'<span class="ib-log-ts">{html.escape(ts)}</span>'
        f'<span>{_badge_html(cat, tone=tone, dot=False)}</span>'
        f'<div><span class="ib-log-title">{html.escape(ev_title)}</span>'
        f'<span class="ib-log-detail">{detail_html}</span></div>'
        f"</div>"
        for ts, cat, tone, ev_title, detail_html in events
    )
    st.markdown(
        f'<div class="ib-panel">'
        f'<div class="ib-section-title"><span>{html.escape(title)}</span>'
        f'<span style="color:#71717A;font-size:0.68rem;">{html.escape(subtitle)}</span></div>'
        f'<div class="ib-log-list">{rows}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def apply_obsidian_plotly_theme(fig: go.Figure, height: int = 370) -> go.Figure:
    """Estilo Plotly 100% transparente com linhas de grade #1F1F23 e tooltips #18181B."""
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=COLORS["secondary"], size=11.5),
        margin=dict(l=18, r=20, t=46, b=26),
        title_font=dict(family="Inter, sans-serif", size=13, color=COLORS["text"]),
        hoverlabel=dict(
            bgcolor="#18181B",
            bordercolor="#27272A",
            font=dict(family="JetBrains Mono, monospace", size=11.5, color="#FAFAFA"),
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=11, color=COLORS["secondary"]),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        linecolor="#27272A",
        tickfont=dict(family="JetBrains Mono, monospace", color=COLORS["secondary"], size=10.5),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=COLORS["grid"],
        zeroline=False,
        linecolor="#27272A",
        tickfont=dict(family="JetBrains Mono, monospace", color=COLORS["secondary"], size=10.5),
    )
    return fig


def build_tipping_point_chart(tipping_data: Dict[str, Any]) -> go.Figure:
    """Curvas de degradação (Latência p95 vs. % Perda de Pacotes) com regressão polinomial e SLA."""
    sweep_df: pd.DataFrame = tipping_data["sweep_df"]
    poly_curves: Dict[str, Any] = tipping_data["poly_curves"]
    sla_ms: float = tipping_data["sla_limit_ms"]

    fig = go.Figure()
    for algo in ["X25519", "ECDSA-P256", "RSA-2048", "ML-KEM-768", "ML-DSA-65"]:
        sub = sweep_df[sweep_df["algorithm"] == algo]
        if sub.empty:
            continue
        color = ALGO_COLORS.get(algo, COLORS["accent_light"])
        curve = poly_curves[algo]

        fig.add_trace(
            go.Scatter(
                x=curve["x_loss_pct"],
                y=curve["y_fitted_p95_ms"],
                mode="lines",
                name=algo,
                line=dict(color=color, width=2.5 if "ML-" in algo else 1.9),
                hovertemplate=f"<b>{algo} (Fit Polinomial)</b><br>Perda: %{{x:.1f}}%<br>p95: <b>%{{y:.0f}} ms</b><extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=sub["loss_pct"],
                y=sub["p95_ms"],
                mode="markers",
                name=f"{algo} (MC)",
                showlegend=False,
                marker=dict(size=6, color=color, opacity=0.8),
                hovertemplate=f"<b>{algo} (Monte Carlo)</b><br>Perda: %{{x:.0f}}%<br>p95 medido: <b>%{{y:.0f}} ms</b><extra></extra>",
            )
        )

    fig.add_hline(
        y=sla_ms,
        line_dash="dot",
        line_color=COLORS["crit_solid"],
        line_width=1.6,
        annotation_text=f"SLA Critical Limit ({sla_ms:.0f} ms)",
        annotation_font=dict(family="JetBrains Mono, monospace", color=COLORS["crit"], size=10.5),
    )

    fig.update_layout(title="Curvas de Degradação Estocástica & Ponto de Ruptura (Latência p95 × Perda %)")
    fig = apply_obsidian_plotly_theme(fig, height=385)
    fig.update_xaxes(title_text="Taxa de Perda de Pacotes no Canal (%)", range=[-0.3, 20.5])
    fig.update_yaxes(title_text="Handshake Total p95 (ms)")
    return fig


def build_distribution_chart(samples_df: pd.DataFrame, chart_kind: str = "Violin Plot") -> go.Figure:
    """Violin Plot ou Boxplot das distribuições Monte Carlo de latência."""
    order = ["X25519", "ECDSA-P256", "RSA-2048", "ML-KEM-768", "ML-DSA-65"]
    if chart_kind == "Boxplot":
        fig = px.box(
            samples_df,
            x="algorithm",
            y="latency_ms",
            color="algorithm",
            category_orders={"algorithm": order},
            color_discrete_map=ALGO_COLORS,
            points="outliers",
            title="Distribuição Estocástica de Handshake Monte Carlo (Boxplot)",
            labels={"algorithm": "", "latency_ms": "Latência Total (ms)"},
        )
    else:
        fig = px.violin(
            samples_df,
            x="algorithm",
            y="latency_ms",
            color="algorithm",
            category_orders={"algorithm": order},
            color_discrete_map=ALGO_COLORS,
            box=True,
            points=False,
            title="Densidade de Cauda Longa Monte Carlo (Violin Plot)",
            labels={"algorithm": "", "latency_ms": "Latência Total (ms)"},
        )
    fig.update_layout(showlegend=False)
    return apply_obsidian_plotly_theme(fig, height=380)


def build_fragmentation_chart(summary_df: pd.DataFrame) -> go.Figure:
    """Comparativo de fragmentos MTU (k)."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Fragmentos MTU (k)",
            x=summary_df["algorithm"],
            y=summary_df["mtu_fragments"],
            marker_color=[ALGO_COLORS.get(a, COLORS["accent_light"]) for a in summary_df["algorithm"]],
            marker_line_width=0,
            text=[f"k={int(k)} pkt" for k in summary_df["mtu_fragments"]],
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=11, color=COLORS["text"]),
            hovertemplate="<b>%{x}</b><br>Quadros IP (MTU 1500 B): <b>%{y}</b><extra></extra>",
        )
    )
    fig.update_layout(title="Amplificação por Fragmentação IP (MTU = 1500 B)", showlegend=False)
    fig = apply_obsidian_plotly_theme(fig, height=320)
    fig.update_yaxes(title_text="Fragmentos IP (k)", range=[0, max(5, int(summary_df["mtu_fragments"].max()) + 1.3)])
    return fig


def build_first_try_prob_chart(summary_df: pd.DataFrame) -> go.Figure:
    """Probabilidade teórica de entrega sem retransmissão: (1 - p)^k."""
    fig = go.Figure(
        go.Bar(
            x=summary_df["algorithm"],
            y=summary_df["first_try_success_pct"],
            marker_color=[
                COLORS["safe_solid"] if v >= 85 else COLORS["warn_solid"] if v >= 65 else COLORS["crit_solid"]
                for v in summary_df["first_try_success_pct"]
            ],
            marker_line_width=0,
            text=[f"{v:.1f}%" for v in summary_df["first_try_success_pct"]],
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=11, color=COLORS["text"]),
            hovertemplate="<b>%{x}</b><br>P(entrega 1ª tentativa): <b>%{y:.1f}%</b><extra></extra>",
        )
    )
    fig.update_layout(title="Probabilidade Analítica sem Retransmissão — (1 − p)ᵏ", showlegend=False)
    fig = apply_obsidian_plotly_theme(fig, height=320)
    fig.update_yaxes(title_text="Probabilidade (%)", range=[0, 114])
    return fig


@st.cache_resource
def get_measured_primitives():
    """Executa medição inicial das primitivas em CPU (cacheada para responsividade)."""
    return run_crypto_benchmarks(rounds=8)


def main() -> None:
    """Ponto de entrada do laboratório Chaos Crypto Bench."""
    st.set_page_config(
        page_title="Chaos Crypto Bench | PQC Tactical Channel Telemetry Lab",
        page_icon="📡",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_intelbase_theme()

    primitives = get_measured_primitives()
    exec_mode = get_pqc_execution_mode()

    if "selected_profile_name" not in st.session_state:
        st.session_state["selected_profile_name"] = "Rádio Tático / Drone (EW)"
    if "suite_result" not in st.session_state:
        st.session_state["suite_result"] = None

    with st.sidebar:
        st.markdown(
            '<div style="padding-bottom:6px;">'
            '<span class="ib-brand-kicker">INTELBASE // MODULE 04</span>'
            '<div style="font-size:1.15rem;font-weight:700;color:#FAFAFA;letter-spacing:-0.02em;">Chaos Crypto Bench</div>'
            '<div class="mono" style="font-size:0.72rem;color:#71717A;">NIST FIPS 203/204 Tactical Stress</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.divider()

        st.markdown("##### Parâmetros do Canal Degradado")
        profile_name = st.selectbox(
            "Perfil de Enlace",
            options=list(LINK_PROFILES.keys()),
            index=list(LINK_PROFILES.keys()).index(st.session_state["selected_profile_name"]),
        )
        profile: LinkProfile = LINK_PROFILES[profile_name]
        if profile_name != st.session_state["selected_profile_name"]:
            st.session_state["selected_profile_name"] = profile_name
            st.session_state["loss_slider"] = profile.default_loss_pct
            st.session_state["jitter_slider"] = profile.default_jitter_ms

        loss_pct = st.slider(
            "Perda de Pacotes (%)",
            min_value=0.0,
            max_value=25.0,
            value=float(st.session_state.get("loss_slider", profile.default_loss_pct)),
            step=0.5,
            key="loss_slider",
        )
        jitter_ms = st.slider(
            "Jitter Gamma (ms)",
            min_value=0.0,
            max_value=120.0,
            value=float(st.session_state.get("jitter_slider", profile.default_jitter_ms)),
            step=1.0,
            key="jitter_slider",
        )

        st.divider()
        st.markdown("##### Motor Monte Carlo & SLA")
        n_sims = st.slider(
            "Rodadas Monte Carlo (N)",
            min_value=100,
            max_value=1000,
            value=350,
            step=50,
        )
        sla_limit_ms = st.number_input(
            "Limiar Crítico SLA p95 (ms)",
            min_value=200,
            max_value=3000,
            value=1000,
            step=100,
        )
        run_clicked = st.button("Executar Simulação Monte Carlo", type="primary", width="stretch")

        st.divider()
        st.caption(
            f"RTT base `{profile.base_rtt_ms:.0f} ms` · Banda `{profile.bandwidth_mbps:.0f} Mbps` · "
            f"MTU `{profile.mtu_bytes} B` · Rajada Gilbert-Elliott `ρ = {profile.burst_correlation:.2f}`"
        )

    if run_clicked or st.session_state["suite_result"] is None:
        with st.spinner("Simulando canal Gilbert-Elliott, Bootstrap IC 95% e teste Mann-Whitney U..."):
            st.session_state["suite_result"] = run_monte_carlo_suite(
                primitives=primitives,
                profile=profile,
                loss_pct=loss_pct,
                jitter_ms=jitter_ms,
                n_simulations=n_sims,
                sla_limit_ms=float(sla_limit_ms),
                seed=42,
            )
            st.session_state["run_ts"] = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")

    suite = st.session_state["suite_result"]
    summary_df: pd.DataFrame = suite["summary_df"]
    samples_df: pd.DataFrame = suite["samples_df"]
    hyp_tests: List[Dict[str, Any]] = suite["hypothesis_tests"]
    tipping = suite["tipping"]

    row_x25519 = summary_df[summary_df["algorithm"] == "X25519"].iloc[0]
    row_ecdsa = summary_df[summary_df["algorithm"] == "ECDSA-P256"].iloc[0]
    row_mlkem = summary_df[summary_df["algorithm"] == "ML-KEM-768"].iloc[0]
    row_mldsa = summary_df[summary_df["algorithm"] == "ML-DSA-65"].iloc[0]

    sig_overhead_x = (row_mldsa["pk_bytes"] + row_mldsa["artifact_bytes"]) / (
        row_ecdsa["pk_bytes"] + row_ecdsa["artifact_bytes"]
    )
    kem_overhead_x = (row_mlkem["pk_bytes"] + row_mlkem["artifact_bytes"]) / (
        row_x25519["pk_bytes"] + row_x25519["artifact_bytes"]
    )

    mwu_sig = next((t for t in hyp_tests if t["pair"] == "ML-DSA-65 vs. ECDSA-P256"), hyp_tests[0])
    tipping_mldsa = tipping["tipping_points"].get("ML-DSA-65")
    tipping_display = f"{tipping_mldsa:.1f}% loss" if tipping_mldsa is not None else "> 20% (Stable)"

    sla_val = float(suite["sla_limit_ms"])
    if float(row_mldsa["p95_ms"]) > sla_val:
        hdr_tone, hdr_badge = "crit", "ML-DSA-65 SLA BREACHED"
    elif float(row_mldsa["p95_ms"]) > sla_val * 0.75:
        hdr_tone, hdr_badge = "warn", "NEAR SLA TIPPING POINT"
    else:
        hdr_tone, hdr_badge = "safe", "ALL PRIMITIVES WITHIN SLA"

    # ------------------------------------------------------------------
    # 1. TOP TARGET / ENTITY HEADER BAR
    # ------------------------------------------------------------------
    run_ts = st.session_state.get("run_ts", "")
    st.markdown(
        f'<div class="ib-entity-bar">'
        f'<div class="ib-entity-top">'
        f"<div>"
        f'<span class="ib-brand-kicker">CHAOS CRYPTO BENCH v1.0 // STOCHASTIC PQC TELEMETRY LAB</span>'
        f'<h1 class="ib-entity-title"><span class="mono">{html.escape(profile.name)}</span>'
        f'{_badge_html(hdr_badge, tone=hdr_tone)}</h1>'
        f"</div>"
        f'<div>{_badge_html(f"ENGINE: {exec_mode}", tone="info", dot=False)}</div>'
        f"</div>"
        f'<div class="ib-entity-meta-row">'
        f'<div class="ib-meta-item"><span class="ib-meta-label">Target</span><span class="ib-meta-val">{html.escape(profile.name)} (loss {loss_pct:.1f}% · jitter {jitter_ms:.0f}ms)</span></div>'
        f'<div class="ib-meta-item"><span class="ib-meta-label">Engine</span><span class="ib-meta-val">Gilbert-Elliott 2-State Markov + Bootstrap</span></div>'
        f'<div class="ib-meta-item"><span class="ib-meta-label">Sample Size</span><span class="ib-meta-val">N={n_sims} MC × 5 primitives ({n_sims*5} handshakes)</span></div>'
        f'<div class="ib-meta-item"><span class="ib-meta-label">SLA Threshold</span><span class="ib-meta-val">{sla_val:.0f} ms (p95)</span></div>'
        f'<div class="ib-meta-item"><span class="ib-meta-label">Timestamp</span><span class="ib-meta-val">{html.escape(run_ts)}</span></div>'
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # 4. PÍLULAS DE PROTOCOLOS / PRIMITIVAS CRIPTOGRÁFICAS
    # ------------------------------------------------------------------
    pills: List[str] = []
    for _, srow in summary_df.iterrows():
        alg = str(srow["algorithm"])
        c_dot = ALGO_COLORS.get(alg, COLORS["accent_light"])
        pills.append(
            f'<span class="ib-pill"><span style="color:{c_dot};">●</span>{html.escape(alg)}'
            f'<span class="ib-pill-count">{int(srow["handshake_wire_bytes"])}B · k={int(srow["mtu_fragments"])}</span></span>'
        )
    st.markdown(
        f'<div style="margin-bottom:14px;"><div class="ib-pill-wrap">{"".join(pills)}</div></div>',
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # 2. CARDS DE "ASSESSMENT & WHY THIS SCORE"
    # ------------------------------------------------------------------
    # Card 1: Viabilidade Operacional ML-KEM-768 (FIPS 203)
    kem_prob = float(row_mlkem["first_try_success_pct"])
    kem_ret_pen = int(round(min(38.0, float(row_mlkem["retrans_rate_pct"]) * 0.65)))
    kem_sla_ratio = float(row_mlkem["p95_ms"]) / max(1.0, sla_val)
    kem_sla_pen = int(round(min(45.0, max(0.0, (kem_sla_ratio - 0.35) * 55.0))))
    kem_score = max(0, min(100, 96 - kem_ret_pen - kem_sla_pen))
    kem_tone = "safe" if kem_score >= 70 else "warn" if kem_score >= 45 else "crit"
    kem_badge = "RESILIENTE" if kem_tone == "safe" else "DEGRADAÇÃO MODERADA" if kem_tone == "warn" else "CRÍTICO"
    kem_factors = [
        (
            "+48",
            "pos",
            f'KEM híbrido/puro <span class="mono">FIPS 203</span> (<span class="mono">{int(row_mlkem["pk_bytes"])}+{int(row_mlkem["artifact_bytes"])} B</span>)',
        ),
        (
            f"k={int(row_mlkem['mtu_fragments'])} pkt",
            "info" if int(row_mlkem["mtu_fragments"]) <= 2 else "warn",
            f'Entrega sem retransmissão <span class="mono">(1-p)^k = {kem_prob:.1f}%</span>',
        ),
        (
            f"-{kem_ret_pen}",
            "pos" if kem_ret_pen <= 10 else "warn",
            f'Taxa de retransmissão <span class="mono">{row_mlkem["retrans_rate_pct"]:.1f}%</span> sob rajadas',
        ),
        (
            f"-{kem_sla_pen}",
            "pos" if float(row_mlkem["p95_ms"]) <= sla_val else "neg",
            f'Cauda <span class="mono">p95 = {row_mlkem["p95_ms"]:.0f} ms</span> vs. SLA <span class="mono">{sla_val:.0f} ms</span>',
        ),
    ]

    # Card 2: Estabilidade de Assinatura ML-DSA-65 (FIPS 204)
    dsa_prob = float(row_mldsa["first_try_success_pct"])
    dsa_ret_pen = int(round(min(45.0, float(row_mldsa["retrans_rate_pct"]) * 0.75)))
    dsa_sla_ratio = float(row_mldsa["p95_ms"]) / max(1.0, sla_val)
    dsa_sla_pen = int(round(min(48.0, max(0.0, (dsa_sla_ratio - 0.35) * 60.0))))
    dsa_score = max(0, min(100, 94 - dsa_ret_pen - dsa_sla_pen))
    dsa_tone = "safe" if dsa_score >= 70 else "warn" if dsa_score >= 42 else "crit"
    dsa_badge = "ESTÁVEL" if dsa_tone == "safe" else "SENSÍVEL A MTU" if dsa_tone == "warn" else "RUPTURA SLA"
    p_str = f"{mwu_sig['p_value']:.2e}" if mwu_sig["p_value"] < 0.001 else f"{mwu_sig['p_value']:.4f}"
    dsa_factors = [
        (
            f"{sig_overhead_x:.1f}×",
            "warn",
            f'Payload <span class="mono">5261 B</span> vs. <span class="mono">128 B</span> (<span class="mono">ECDSA-P256</span>)',
        ),
        (
            f"-{dsa_ret_pen}",
            "neg" if dsa_ret_pen >= 22 else "warn",
            f'Amplificação <span class="mono">k={int(row_mldsa["mtu_fragments"])}</span> quadros (<span class="mono">(1-p)⁴ = {dsa_prob:.1f}%</span>)',
        ),
        (
            f"-{dsa_sla_pen}",
            "neg" if float(row_mldsa["p95_ms"]) > sla_val else "pos",
            f'Ruptura SLA em <span class="mono">{tipping_display}</span> (<span class="mono">p95 = {row_mldsa["p95_ms"]:.0f} ms</span>)',
        ),
        (
            "H0 REJ" if mwu_sig["significant"] else "H0 OK",
            "neg" if mwu_sig["significant"] else "pos",
            f'Mann-Whitney U <span class="mono">p = {p_str}</span> vs. ECDSA',
        ),
    ]

    # Card 3: Severidade Estocástica do Enlace
    loss_pts = int(round(min(50.0, loss_pct * 2.4)))
    jit_pts = int(round(min(25.0, jitter_ms * 0.25)))
    burst_pts = int(round(profile.burst_correlation * 25.0))
    sev_score = max(0, min(100, loss_pts + jit_pts + burst_pts))
    sev_tone = "crit" if sev_score >= 65 else "warn" if sev_score >= 30 else "safe"
    sev_badge = "CANAL HOSTIL / EW" if sev_tone == "crit" else "DEGRADADO" if sev_tone == "warn" else "NOMINAL"
    sev_factors = [
        (
            f"+{loss_pts}",
            "neg" if loss_pct >= 10 else "warn" if loss_pct > 2 else "pos",
            f'Taxa média de perda <span class="mono">p = {loss_pct:.1f}%</span> configurada no canal',
        ),
        (
            f"+{burst_pts}",
            "warn" if profile.burst_correlation >= 0.3 else "info",
            f'Memória de rajada Markov Gilbert-Elliott <span class="mono">ρ = {profile.burst_correlation:.2f}</span>',
        ),
        (
            f"+{jit_pts}",
            "info",
            f'Jitter Gamma <span class="mono">±{jitter_ms:.0f} ms</span> sobre RTT <span class="mono">{profile.base_rtt_ms:.0f} ms</span>',
        ),
        (
            f"IC 95%",
            "pos",
            f'<span class="mono">[{row_mldsa["ci95_low_ms"]:.0f}, {row_mldsa["ci95_high_ms"]:.0f}] ms</span> mediana ML-DSA',
        ),
    ]

    ac1, ac2, ac3 = st.columns(3)
    with ac1:
        render_assessment_card("Resiliência ML-KEM-768 (FIPS 203)", kem_score, kem_badge, kem_tone, kem_factors)
    with ac2:
        render_assessment_card("Estabilidade ML-DSA-65 (FIPS 204)", dsa_score, dsa_badge, dsa_tone, dsa_factors)
    with ac3:
        render_assessment_card("Severidade Estocástica do Canal", sev_score, sev_badge, sev_tone, sev_factors)

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    tab_stress, tab_frag, tab_method = st.tabs(
        [
            "Curva de Ruptura & Densidade Monte Carlo",
            "Fragmentação MTU & Inferência Mann-Whitney",
            "Audit Log & Formulação Estocástica",
        ]
    )

    # ==================================================================
    # ABA 1 — STRESS TEST & CURVA DE RUPTURA
    # ==================================================================
    with tab_stress:
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(
                "Overhead Assinatura PQC",
                f"{sig_overhead_x:.1f}×",
                f"KEM ML-KEM vs X25519: {kem_overhead_x:.1f}×",
            )
        with k2:
            render_kpi_card(
                "Handshake p95 · ML-KEM-768",
                f"{row_mlkem['p95_ms']:.0f} ms",
                f"p50: {row_mlkem['p50_ms']:.0f} ms · Retrans: {row_mlkem['retrans_rate_pct']:.1f}%",
            )
        with k3:
            render_kpi_card(
                "Mann-Whitney (ML-DSA vs ECDSA)",
                f"p = {p_str}",
                "Rejeita H0 (α=0.05)" if mwu_sig["significant"] else "Não rejeita H0",
            )
        with k4:
            render_kpi_card(
                "Tipping Point SLA (ML-DSA-65)",
                tipping_display,
                f"Limite SLA p95: {sla_val:.0f} ms",
            )

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        st.plotly_chart(build_tipping_point_chart(tipping), width="stretch")

        dist_kind = st.radio(
            "Geometria da Distribuição Monte Carlo",
            options=["Violin Plot", "Boxplot"],
            horizontal=True,
        )
        st.plotly_chart(build_distribution_chart(samples_df, chart_kind=dist_kind), width="stretch")

    # ==================================================================
    # ABA 2 — ANATOMIA DE FRAGMENTAÇÃO & INFERÊNCIA ESTATÍSTICA
    # ==================================================================
    with tab_frag:
        f1, f2 = st.columns(2)
        with f1:
            st.plotly_chart(build_fragmentation_chart(summary_df), width="stretch")
        with f2:
            st.plotly_chart(build_first_try_prob_chart(summary_df), width="stretch")

        # 3. TIMELINE / AUDIT LOG DOS TESTES DE HIPÓTESE MANN-WHITNEY U
        mwu_events: List[Tuple[str, str, str, str, str]] = []
        for idx, t in enumerate(hyp_tests, start=1):
            p_fmt = f"{t['p_value']:.3e}" if t["p_value"] < 0.001 else f"{t['p_value']:.4f}"
            tone = "crit" if t["significant"] and t["median_diff_ms"] > 80 else "warn" if t["significant"] else "safe"
            badge = "H0 REJECTED" if t["significant"] else "H0 RETAINED"
            mwu_events.append(
                (
                    f"TEST 0{idx} · MWU",
                    badge,
                    tone,
                    f"{t['pair']} (U = {t['u_statistic']:.0f}, p = {p_fmt}):",
                    html.escape(str(t["interpretation"])),
                )
            )
        render_audit_timeline(
            "Inferência Não-Paramétrica Mann-Whitney U",
            f"N={n_sims} AMOSTRAS POR ALGORITMO",
            mwu_events,
        )

        st.markdown("##### Matriz Consolidada de Telemetria, Fragmentação MTU & Bootstrap IC 95%")
        table_df = summary_df.copy()
        table_df["ic_95_bootstrap"] = table_df.apply(
            lambda r: f"[{r['ci95_low_ms']:.1f}, {r['ci95_high_ms']:.1f}]", axis=1
        )
        cols = [
            "algorithm",
            "standard",
            "pk_bytes",
            "artifact_bytes",
            "handshake_wire_bytes",
            "mtu_fragments",
            "first_try_success_pct",
            "cpu_ms",
            "p50_ms",
            "ic_95_bootstrap",
            "p95_ms",
            "p99_ms",
            "iqr_ms",
            "retrans_rate_pct",
        ]
        st.dataframe(
            table_df[cols],
            width="stretch",
            hide_index=True,
            column_config={
                "algorithm": st.column_config.TextColumn("Primitiva", width="small"),
                "standard": st.column_config.TextColumn("Padrão", width="small"),
                "pk_bytes": st.column_config.NumberColumn("PK (B)", format="%d"),
                "artifact_bytes": st.column_config.NumberColumn("CT / Sig (B)", format="%d"),
                "handshake_wire_bytes": st.column_config.NumberColumn("Wire (B)", format="%d"),
                "mtu_fragments": st.column_config.NumberColumn("MTU (k)", format="%d"),
                "first_try_success_pct": st.column_config.NumberColumn("(1−p)ᵏ", format="%.1f%%"),
                "cpu_ms": st.column_config.NumberColumn("CPU (ms)", format="%.3f"),
                "p50_ms": st.column_config.NumberColumn("p50 (ms)", format="%.1f"),
                "ic_95_bootstrap": st.column_config.TextColumn("IC 95% Mediana"),
                "p95_ms": st.column_config.NumberColumn("p95 (ms)", format="%.1f"),
                "p99_ms": st.column_config.NumberColumn("p99 (ms)", format="%.1f"),
                "iqr_ms": st.column_config.NumberColumn("IQR (ms)", format="%.1f"),
                "retrans_rate_pct": st.column_config.NumberColumn("Retrans.", format="%.1f%%"),
            },
        )

        csv_bytes = table_df[cols].to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="Exportar Telemetria Estatística (CSV)",
            data=csv_bytes,
            file_name="chaos_crypto_bench_report.csv",
            mime="text/csv",
        )

    # ==================================================================
    # ABA 3 — METODOLOGIA MATEMÁTICA
    # ==================================================================
    with tab_method:
        render_audit_timeline(
            "Modelagem Estocástica de Protocolos Pós-Quânticos",
            "NIST FIPS 203 & FIPS 204",
            [
                (
                    "MODEL 01 · MTU",
                    "EXPONENTIAL LOSS",
                    "warn",
                    "Amplificação de Perda por Fragmentação IP (MTU = 1500 B):",
                    'Enquanto <span class="mono">X25519</span> trafega em <span class="mono">k=1</span> pacote, <span class="mono">ML-DSA-65</span> exige <span class="mono">k=4</span> segmentos, reduzindo a entrega limpa para <span class="mono">(1-p)⁴</span>.',
                ),
                (
                    "MODEL 02 · MARKOV",
                    "GILBERT-ELLIOTT",
                    "crit",
                    "Cadeia de Markov de 2 Estados (Good / Jamming Burst):",
                    "Captura perdas correlacionadas típicas de guerra eletrônica (EW), links táticos UAV e satélites LEO/GEO.",
                ),
                (
                    "STAT 03 · CI95",
                    "BOOTSTRAP",
                    "info",
                    "Intervalo de Confiança Não-Paramétrico via Reamostragem:",
                    'Estima <span class="mono">[Q_0.025, Q_0.975]</span> da mediana com 400 réplicas Bootstrap sem assumir normalidade sobre caudas exponenciais de backoff TCP/QUIC.',
                ),
                (
                    "STAT 04 · RANKS",
                    "MANN-WHITNEY U",
                    "safe",
                    "Teste de Hipótese sobre Postos (Ranks):",
                    'Valida se a penalidade de latência entre <span class="mono">ML-DSA-65/ML-KEM-768</span> e algoritmos clássicos rejeita <span class="mono">H_0</span> (<span class="mono">α = 0.05</span>).',
                ),
            ],
        )
        m1, m2, m3 = st.columns(3)
        with m1:
            st.latex(r"P(\text{sucesso}) = (1 - p)^k")
        with m2:
            st.latex(r"\text{IC}_{95\%}(\tilde{x}) = \left[ Q_{0.025}(\tilde{x}^*),\; Q_{0.975}(\tilde{x}^*) \right]")
        with m3:
            st.latex(r"U = n_1 n_2 + \frac{n_1(n_1 + 1)}{2} - R_1")


if __name__ == "__main__":
    main()
