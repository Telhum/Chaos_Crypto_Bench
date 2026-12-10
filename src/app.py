"""Chaos Crypto Bench — Dashboard "Telemetry Lab / Scientific Slate" (Streamlit + Plotly).

Laboratório científico de estresse de Criptografia Pós-Quântica (NIST FIPS 203/204)
sobre enlaces táticos degradados (Gilbert-Elliott burst loss, jitter Gamma, fragmentação MTU),
com simulação Monte Carlo, Intervalos de Confiança Bootstrap 95% e testes Mann-Whitney U.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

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

# Paleta Telemetry Lab / Scientific Slate
SLATE = {
    "bg": "#F8FAFC",
    "card": "#FFFFFF",
    "header": "#0F172A",
    "border": "#E2E8F0",
    "text": "#0F172A",
    "muted": "#475569",
    "cobalt": "#2563EB",
    "cyan": "#0891B2",
    "amber": "#D97706",
    "crimson": "#DC2626",
    "emerald": "#059669",
}

ALGO_COLORS: Dict[str, str] = {
    "X25519": "#059669",
    "ECDSA-P256": "#0891B2",
    "RSA-2048": "#2563EB",
    "ML-KEM-768": "#D97706",
    "ML-DSA-65": "#DC2626",
}


def inject_scientific_slate_theme() -> None:
    """Identidade visual clara/ardósia estilo relatório científico e engenharia aeroespacial."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        html, body, [data-testid="stAppViewContainer"] {
            background-color: #F8FAFC;
            color: #0F172A;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        [data-testid="stHeader"] {
            background-color: #F8FAFC;
            border-bottom: 1px solid #E2E8F0;
        }

        [data-testid="stSidebar"] {
            display: none;
        }

        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2.5rem;
            max-width: 1400px;
        }

        /* Melhora nitidez de todos os widgets nativos no tema Scientific Slate */
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        [data-testid="stNumberInput"] input {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border: 1px solid #CBD5E1 !important;
        }

        [data-testid="stWidgetLabel"] p,
        [data-testid="stRadio"] label p,
        .stSlider label p {
            color: #0F172A !important;
            font-weight: 600 !important;
            font-size: 0.84rem !important;
        }

        [data-testid="stCaptionContainer"] p {
            color: #334155 !important;
            font-size: 0.84rem !important;
        }

        .katex, .katex * {
            color: #0F172A !important;
        }

        .mono {
            font-family: 'JetBrains Mono', monospace;
        }

        /* Cabeçalho Técnico Escuro (#0F172A) */
        .lab-banner {
            background: #0F172A;
            color: #F8FAFC;
            border-radius: 10px;
            padding: 20px 24px;
            margin-bottom: 16px;
            border: 1px solid #1E293B;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 14px;
        }

        .lab-title {
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #FFFFFF;
            margin: 0;
        }

        .lab-tag {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            background: rgba(37, 99, 235, 0.25);
            border: 1px solid rgba(96, 165, 250, 0.45);
            color: #93C5FD;
            padding: 2px 8px;
            border-radius: 4px;
            margin-left: 8px;
            vertical-align: middle;
        }

        .lab-sub {
            color: #94A3B8;
            font-size: 0.87rem;
            margin: 5px 0 0 0;
        }

        .lab-mode-pill {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.74rem;
            background: rgba(8, 145, 178, 0.18);
            border: 1px solid rgba(34, 211, 238, 0.35);
            color: #67E8F9;
            padding: 6px 12px;
            border-radius: 6px;
        }

        /* Top Control Bar */
        .lab-control-box {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 14px 18px 8px 18px;
            margin-bottom: 16px;
        }

        /* Cards KPI Scientific Slate */
        .lab-kpi {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-top: 3px solid var(--accent, #2563EB);
            border-radius: 8px;
            padding: 15px 17px;
            height: 100%;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }

        .lab-kpi-label {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #334155;
            font-weight: 700;
            margin-bottom: 5px;
        }

        .lab-kpi-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.7rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.15;
            margin-bottom: 4px;
        }

        .lab-kpi-sub {
            font-size: 0.79rem;
            color: #475569;
        }

        .lab-panel {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 8px;
            padding: 16px 18px;
            margin-bottom: 12px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }

        .lab-panel-title {
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: #2563EB;
            margin-bottom: 6px;
        }

        .lab-badge {
            display: inline-block;
            padding: 2px 9px;
            border-radius: 4px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.73rem;
            font-weight: 600;
        }

        /* Botão primário Azul Cobalto */
        .stButton > button[kind="primary"] {
            background-color: #2563EB;
            color: #FFFFFF;
            font-weight: 600;
            border: 1px solid #1D4ED8;
            border-radius: 6px;
        }

        .stButton > button[kind="primary"]:hover {
            background-color: #1D4ED8;
            color: #FFFFFF;
        }

        .stDownloadButton > button {
            background-color: #FFFFFF;
            color: #0F172A;
            border: 1px solid #CBD5E1;
            border-radius: 6px;
            font-weight: 500;
        }

        /* Abas Scientific Slate */
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            border-bottom: 1px solid #CBD5E1;
        }

        .stTabs [data-baseweb="tab"] {
            background: transparent;
            padding: 9px 16px;
            color: #475569;
            font-weight: 600;
            font-size: 0.88rem;
        }

        .stTabs [aria-selected="true"] {
            color: #0F172A !important;
            border-bottom: 2.5px solid #2563EB !important;
        }

        /* Melhora contraste dos rótulos de widgets sobre fundo claro */
        label, .stMarkdown p, .stCaption {
            color: #1E293B;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str, accent: str) -> None:
    """Renderiza card KPI limpo em fundo branco com borda superior colorida."""
    st.markdown(
        f"""
        <div class="lab-kpi" style="--accent: {accent};">
            <div class="lab-kpi-label">{label}</div>
            <div class="lab-kpi-value">{value}</div>
            <div class="lab-kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_scientific_plotly_theme(fig: go.Figure, height: int = 370) -> go.Figure:
    """Estilo Plotly científico claro (`plotly_white`) com alto contraste de leitura."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", color="#0F172A", size=12.5),
        margin=dict(l=20, r=22, t=54, b=28),
        title_font=dict(size=14.5, color="#0F172A"),
        legend=dict(
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor="#E2E8F0",
            borderwidth=1,
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=11.5, color="#1E293B"),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor="#94A3B8",
        tickfont=dict(color="#1E293B", size=11.5),
        title_font=dict(color="#0F172A", size=12),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#E2E8F0",
        linecolor="#94A3B8",
        tickfont=dict(color="#1E293B", size=11.5),
        title_font=dict(color="#0F172A", size=12),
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
        color = ALGO_COLORS.get(algo, SLATE["cobalt"])
        curve = poly_curves[algo]

        # Linha polinomial ajustada
        fig.add_trace(
            go.Scatter(
                x=curve["x_loss_pct"],
                y=curve["y_fitted_p95_ms"],
                mode="lines",
                name=algo,
                line=dict(color=color, width=2.6 if "ML-" in algo else 2.0),
                hovertemplate=f"<b>{algo} (Regressão Polinomial)</b><br>Perda: %{{x:.1f}}%<br>p95 ajustado: <b>%{{y:.0f}} ms</b><extra></extra>",
            )
        )
        # Pontos medidos Monte Carlo
        fig.add_trace(
            go.Scatter(
                x=sub["loss_pct"],
                y=sub["p95_ms"],
                mode="markers",
                name=f"{algo} (MC)",
                showlegend=False,
                marker=dict(size=6, color=color, opacity=0.75),
                hovertemplate=f"<b>{algo} (Monte Carlo)</b><br>Perda: %{{x:.0f}}%<br>p95 medido: <b>%{{y:.0f}} ms</b><extra></extra>",
            )
        )

    fig.add_hline(
        y=sla_ms,
        line_dash="dash",
        line_color=SLATE["crimson"],
        line_width=1.8,
        annotation_text=f"Limite Crítico SLA ({sla_ms:.0f} ms)",
        annotation_font=dict(color=SLATE["crimson"], size=11),
    )

    fig.update_layout(title="Curvas de Degradação & Ponto de Ruptura (Latência p95 vs. Perda de Pacotes)")
    fig = apply_scientific_plotly_theme(fig, height=390)
    fig.update_xaxes(title_text="Perda de Pacotes no Canal (%)", range=[-0.3, 20.5])
    fig.update_yaxes(title_text="Latência Total do Handshake p95 (ms)")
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
            title="Distribuição de Latência Monte Carlo (Boxplot)",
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
            title="Distribuição de Latência Monte Carlo (Violin Plot)",
            labels={"algorithm": "", "latency_ms": "Latência Total (ms)"},
        )
    fig.update_layout(showlegend=False)
    return apply_scientific_plotly_theme(fig, height=390)


def build_fragmentation_chart(summary_df: pd.DataFrame) -> go.Figure:
    """Comparativo de fragmentos MTU (k) e probabilidade analítica de sucesso (1-p)^k."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Fragmentos MTU (k)",
            x=summary_df["algorithm"],
            y=summary_df["mtu_fragments"],
            marker_color=[ALGO_COLORS.get(a, SLATE["cobalt"]) for a in summary_df["algorithm"]],
            text=[f"{int(k)} pkt" for k in summary_df["mtu_fragments"]],
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=11),
            hovertemplate="<b>%{x}</b><br>Fragmentos IP (MTU 1500B): <b>%{y}</b><extra></extra>",
        )
    )
    fig.update_layout(title="Fragmentação de Payload por Algoritmo (MTU = 1500 B)", showlegend=False)
    fig = apply_scientific_plotly_theme(fig, height=320)
    fig.update_yaxes(title_text="Nº de Pacotes IP (k)", range=[0, max(5, int(summary_df["mtu_fragments"].max()) + 1.2)])
    return fig


def build_first_try_prob_chart(summary_df: pd.DataFrame) -> go.Figure:
    """Probabilidade teórica de entrega sem retransmissão: (1 - p)^k."""
    fig = go.Figure(
        go.Bar(
            x=summary_df["algorithm"],
            y=summary_df["first_try_success_pct"],
            marker_color=[
                SLATE["emerald"] if v >= 85 else SLATE["amber"] if v >= 65 else SLATE["crimson"]
                for v in summary_df["first_try_success_pct"]
            ],
            text=[f"{v:.1f}%" for v in summary_df["first_try_success_pct"]],
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=11),
            hovertemplate="<b>%{x}</b><br>P(sucesso 1ª tentativa): <b>%{y:.1f}%</b><extra></extra>",
        )
    )
    fig.update_layout(title="Probabilidade de Entrega sem Retransmissão — (1 − p)ᵏ", showlegend=False)
    fig = apply_scientific_plotly_theme(fig, height=320)
    fig.update_yaxes(title_text="Probabilidade (%)", range=[0, 114])
    return fig


@st.cache_resource
def get_measured_primitives():
    """Executa uma medição inicial das primitivas em CPU (cacheada para responsividade)."""
    return run_crypto_benchmarks(rounds=8)


def main() -> None:
    """Ponto de entrada do laboratório Chaos Crypto Bench."""
    st.set_page_config(
        page_title="Chaos Crypto Bench | PQC Tactical Channel Telemetry Lab",
        page_icon="📡",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_scientific_slate_theme()

    primitives = get_measured_primitives()
    exec_mode = get_pqc_execution_mode()

    # ------------------------------------------------------------------
    # CABEÇALHO TÉCNICO ESCURO (#0F172A)
    # ------------------------------------------------------------------
    st.markdown(
        f"""
        <div class="lab-banner">
            <div>
                <h1 class="lab-title">📡 Chaos Crypto Bench <span class="lab-tag">NIST FIPS 203 / 204</span></h1>
                <p class="lab-sub">Laboratório estocástico de Guerra Eletrônica e canais degradados: Criptografia Pós-Quântica vs. Clássica</p>
            </div>
            <div class="lab-mode-pill">PQC ENGINE · {exec_mode}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # BARRA DE CONTROLE SUPERIOR (TOP CONTROL BAR)
    # ------------------------------------------------------------------
    if "selected_profile_name" not in st.session_state:
        st.session_state["selected_profile_name"] = "Rádio Tático / Drone (EW)"
    if "suite_result" not in st.session_state:
        st.session_state["suite_result"] = None

    with st.container():
        c1, c2, c3, c4, c5 = st.columns([1.45, 1.0, 1.0, 1.0, 1.15])
        with c1:
            profile_name = st.selectbox(
                "Perfil de Enlace Tático",
                options=list(LINK_PROFILES.keys()),
                index=list(LINK_PROFILES.keys()).index(st.session_state["selected_profile_name"]),
            )
            profile: LinkProfile = LINK_PROFILES[profile_name]
            profile_changed = profile_name != st.session_state["selected_profile_name"]
            if profile_changed:
                st.session_state["selected_profile_name"] = profile_name
                st.session_state["loss_slider"] = profile.default_loss_pct
                st.session_state["jitter_slider"] = profile.default_jitter_ms

        with c2:
            loss_pct = st.slider(
                "Perda de Pacotes (%)",
                min_value=0.0,
                max_value=25.0,
                value=float(st.session_state.get("loss_slider", profile.default_loss_pct)),
                step=0.5,
                key="loss_slider",
            )
        with c3:
            jitter_ms = st.slider(
                "Jitter Gamma (ms)",
                min_value=0.0,
                max_value=120.0,
                value=float(st.session_state.get("jitter_slider", profile.default_jitter_ms)),
                step=1.0,
                key="jitter_slider",
            )
        with c4:
            n_sims = st.slider(
                "Simulações Monte Carlo (N)",
                min_value=100,
                max_value=1000,
                value=350,
                step=50,
            )
        with c5:
            sla_limit_ms = st.number_input(
                "SLA Crítico (ms)",
                min_value=200,
                max_value=3000,
                value=1000,
                step=100,
            )
            run_clicked = st.button("⚡ Executar Simulação Monte Carlo", type="primary", width="stretch")

    st.caption(
        f"**Enlace ativo:** {profile.name} — RTT base `{profile.base_rtt_ms:.0f} ms` · "
        f"Banda `{profile.bandwidth_mbps:.0f} Mbps` · MTU `{profile.mtu_bytes} B` · "
        f"Correlação de rajada Gilbert-Elliott `{profile.burst_correlation:.2f}`"
    )

    if run_clicked or st.session_state["suite_result"] is None:
        with st.spinner("Executando rodadas Monte Carlo, Bootstrap IC 95% e teste Mann-Whitney U..."):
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

    # Extrai métricas-chave para os 4 KPIs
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
    tipping_display = f"{tipping_mldsa:.1f}% perda" if tipping_mldsa is not None else "> 20% (Estável)"

    # ------------------------------------------------------------------
    # ABAS PRINCIPAIS
    # ------------------------------------------------------------------
    tab_stress, tab_frag, tab_method = st.tabs(
        [
            "📈 Stress Test & Curva de Ruptura",
            "🧬 Anatomia de Fragmentação & Inferência Estatística",
            "📘 Metodologia Matemática & Guia de Estudo",
        ]
    )

    # ==================================================================
    # ABA 1 — STRESS TEST & CURVA DE RUPTURA
    # ==================================================================
    with tab_stress:
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(
                label="Overhead PQC vs. Clássico",
                value=f"{sig_overhead_x:.1f}×",
                subtitle=f"ML-DSA-65 vs ECDSA · ML-KEM-768 vs X25519: {kem_overhead_x:.1f}×",
                accent=SLATE["cobalt"],
            )
        with k2:
            render_kpi_card(
                label="Latência p95 · ML-KEM-768",
                value=f"{row_mlkem['p95_ms']:.0f} ms",
                subtitle=f"Mediana p50: {row_mlkem['p50_ms']:.0f} ms · Retransm.: {row_mlkem['retrans_rate_pct']:.1f}%",
                accent=SLATE["cyan"],
            )
        with k3:
            p_str = f"{mwu_sig['p_value']:.2e}" if mwu_sig["p_value"] < 0.001 else f"{mwu_sig['p_value']:.4f}"
            sig_tag = "Significativo (p < 0.05)" if mwu_sig["significant"] else "Não significativo (p ≥ 0.05)"
            render_kpi_card(
                label="Mann-Whitney U (ML-DSA vs ECDSA)",
                value=f"p = {p_str}",
                subtitle=sig_tag,
                accent=SLATE["amber"] if mwu_sig["significant"] else SLATE["emerald"],
            )
        with k4:
            render_kpi_card(
                label="Ponto de Ruptura SLA (ML-DSA-65)",
                value=tipping_display,
                subtitle=f"Limiar crítico configurado: {suite['sla_limit_ms']:.0f} ms (p95)",
                accent=SLATE["crimson"] if tipping_mldsa is not None and tipping_mldsa <= 10.0 else SLATE["cobalt"],
            )

        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

        # Gráfico principal: Curvas de Degradação vs Perda de Pacotes
        st.plotly_chart(build_tipping_point_chart(tipping), width="stretch")

        # Violin Plot / Boxplot
        dist_kind = st.radio(
            "Formato da Distribuição Monte Carlo",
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

        st.markdown("##### Tabela Consolidada de Telemetria, Fragmentação MTU & IC 95% Bootstrap")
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
                "algorithm": st.column_config.TextColumn("Algoritmo", width="small"),
                "standard": st.column_config.TextColumn("Padrão", width="small"),
                "pk_bytes": st.column_config.NumberColumn("PK (B)", format="%d"),
                "artifact_bytes": st.column_config.NumberColumn("CT / Sig (B)", format="%d"),
                "handshake_wire_bytes": st.column_config.NumberColumn("Wire (B)", format="%d"),
                "mtu_fragments": st.column_config.NumberColumn("Pacotes MTU (k)", format="%d"),
                "first_try_success_pct": st.column_config.NumberColumn("(1−p)ᵏ (%)", format="%.1f%%"),
                "cpu_ms": st.column_config.NumberColumn("CPU (ms)", format="%.3f"),
                "p50_ms": st.column_config.NumberColumn("p50 (ms)", format="%.1f"),
                "ic_95_bootstrap": st.column_config.TextColumn("IC 95% Mediana (ms)"),
                "p95_ms": st.column_config.NumberColumn("p95 (ms)", format="%.1f"),
                "p99_ms": st.column_config.NumberColumn("p99 (ms)", format="%.1f"),
                "iqr_ms": st.column_config.NumberColumn("IQR (ms)", format="%.1f"),
                "retrans_rate_pct": st.column_config.NumberColumn("Retransm. (%)", format="%.1f%%"),
            },
        )

        csv_bytes = table_df[cols].to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="⬇️ Exportar Relatório Estatístico (CSV)",
            data=csv_bytes,
            file_name="chaos_crypto_bench_report.csv",
            mime="text/csv",
        )

        st.markdown("##### Testes de Hipótese Não-Paramétricos (Mann-Whitney U)")
        for t in hyp_tests:
            badge_bg = "#FEE2E2" if t["significant"] else "#DCFCE7"
            badge_fg = SLATE["crimson"] if t["significant"] else SLATE["emerald"]
            badge_txt = "ESTATISTICAMENTE SIGNIFICATIVO" if t["significant"] else "SEM DIFERENÇA SIGNIFICATIVA"
            p_fmt = f"{t['p_value']:.3e}" if t["p_value"] < 0.001 else f"{t['p_value']:.4f}"
            st.markdown(
                f"""
                <div class="lab-panel">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                        <div class="mono" style="font-size:0.95rem; font-weight:700; color:#0F172A;">
                            {t['pair']} · U = {t['u_statistic']:.1f} · p-value = {p_fmt}
                        </div>
                        <span class="lab-badge" style="background:{badge_bg}; color:{badge_fg};">{badge_txt}</span>
                    </div>
                    <p style="margin:8px 0 0 0; font-size:0.87rem; color:#334155; line-height:1.55;">
                        {t['interpretation']}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ==================================================================
    # ABA 3 — METODOLOGIA MATEMÁTICA & GUIA DE ESTUDO
    # ==================================================================
    with tab_method:
        m1, m2 = st.columns(2)
        with m1:
            st.markdown(
                """
                <div class="lab-panel">
                    <div class="lab-panel-title">1. Amplificação de Perda por Fragmentação MTU</div>
                    <p style="color:#334155; font-size:0.88rem; line-height:1.6;">
                        Um pacote IP padrão (MTU = 1500 B, MSS ≈ 1460 B) comporta facilmente <code>X25519</code> (1 pacote),
                        mas <code>ML-DSA-65</code> (1.952 B pk + 3.309 B assinatura) exige <b>k = 4 fragmentos</b>.
                        Sob taxa de perda <i>p</i>, a probabilidade de entrega integral na 1ª tentativa decai exponencialmente:
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.latex(r"P(\text{sucesso}) = (1 - p)^k \qquad\Longrightarrow\qquad P(\text{retransmissão}) = 1 - (1 - p)^k")
            st.caption(
                "Exemplo prático: a 10% de perda (rádio tático), k=1 tem 90% de sucesso na 1ª tentativa, "
                "enquanto k=4 (ML-DSA-65) cai para (0.90)⁴ = 65.6% — disparando 34.4% de retransmissões com backoff."
            )

            st.markdown(
                """
                <div class="lab-panel" style="margin-top:12px;">
                    <div class="lab-panel-title">2. Modelo de Rajada Gilbert-Elliott (Markov 2 Estados)</div>
                    <p style="color:#334155; font-size:0.88rem; line-height:1.6;">
                        Em guerra eletrônica e enlaces sem fio, perdas não ocorrem isoladas — elas acontecem em
                        <b>rajadas (bursts)</b>. O modelo alterna entre estado Bom (G) e Ruim/Jamming (B),
                        capturando o impacto real de interferência sobre rajadas de fragmentos pós-quânticos.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with m2:
            st.markdown(
                """
                <div class="lab-panel">
                    <div class="lab-panel-title">3. Intervalo de Confiança 95% via Bootstrap</div>
                    <p style="color:#334155; font-size:0.88rem; line-height:1.6;">
                        Como distribuições de latência com retransmissões possuem cauda longa assimétrica (não-Gaussiana),
                        usamos reamostragem <b>Bootstrap não-paramétrica</b> (400 réplicas com reposição) para estimar o
                        intervalo de confiança de 95% da mediana sem assumir normalidade:
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.latex(r"\text{IC}_{95\%}(\tilde{x}) = \left[ Q_{0.025}(\tilde{x}^*),\; Q_{0.975}(\tilde{x}^*) \right]")

            st.markdown(
                """
                <div class="lab-panel" style="margin-top:12px;">
                    <div class="lab-panel-title">4. Teste Não-Paramétrico de Mann-Whitney U</div>
                    <p style="color:#334155; font-size:0.88rem; line-height:1.6;">
                        Substitui o teste <i>t</i> de Student (que exige normalidade) para comparar as distribuições
                        de latência PQC vs. Clássica a partir dos postos (ranks). Um <code>p-value &lt; 0.05</code>
                        comprova estatisticamente que o overhead observado não é fruto de ruído amostral.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.latex(r"U = n_1 n_2 + \frac{n_1(n_1 + 1)}{2} - R_1")


if __name__ == "__main__":
    main()
