"""Análise estatística rigorosa de benchmarks PQC via Monte Carlo, Bootstrap e Mann-Whitney U.

Calcula percentis (p50, p95, p99), IQR, Intervalos de Confiança de 95% via Bootstrap,
testes de hipótese não-paramétricos de Mann-Whitney U e Curva de Ponto de Ruptura
(Tipping Point) com regressão polinomial de degradação sobre perda de pacotes (0%–20%).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from src.channel_simulator import (
    LinkProfile,
    compute_fragment_count,
    simulate_handshake_trial,
    theoretical_first_try_success,
)
from src.crypto_primitives import PrimitiveBenchmark


def bootstrap_median_ci(
    samples: Sequence[float] | np.ndarray,
    n_boot: int = 500,
    ci_level: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float]:
    """Calcula o Intervalo de Confiança (padrão 95%) para a mediana via Bootstrap vetorizado."""
    arr = np.asarray(samples, dtype=float)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        v = round(float(arr[0]), 2)
        return v, v

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(n_boot, n))
    boot_medians = np.median(arr[indices], axis=1)

    alpha = (1.0 - ci_level) / 2.0
    low, high = np.percentile(boot_medians, [alpha * 100.0, (1.0 - alpha) * 100.0])
    return round(float(low), 2), round(float(high), 2)


def mann_whitney_comparison(
    samples_pqc: Sequence[float] | np.ndarray,
    samples_classical: Sequence[float] | np.ndarray,
    pqc_name: str,
    classical_name: str,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Executa o teste não-paramétrico Mann-Whitney U comparando PQC vs. Clássico."""
    a = np.asarray(samples_pqc, dtype=float)
    b = np.asarray(samples_classical, dtype=float)

    res = mannwhitneyu(a, b, alternative="two-sided")
    u_stat = float(res.statistic)
    p_value = float(res.pvalue)
    significant = bool(p_value < alpha)

    pqc_med = float(np.median(a))
    cls_med = float(np.median(b))
    diff_ms = pqc_med - cls_med
    overhead_pct = ((pqc_med - cls_med) / cls_med * 100.0) if cls_med > 1e-6 else 0.0

    if significant:
        if diff_ms > 0:
            interpretation = (
                f"Diferença estatisticamente significativa (p = {p_value:.2e} < {alpha}): "
                f"{pqc_name} apresentou mediana +{diff_ms:.1f} ms (+{overhead_pct:.1f}%) acima de "
                f"{classical_name} devido ao maior número de fragmentos MTU sob perda de pacotes."
            )
        else:
            interpretation = (
                f"Diferença estatisticamente significativa (p = {p_value:.2e} < {alpha}): "
                f"{pqc_name} foi mais rápido ({diff_ms:.1f} ms) que {classical_name} neste cenário."
            )
    else:
        interpretation = (
            f"Sem diferença estatisticamente significativa (p = {p_value:.4f} ≥ {alpha}): "
            f"neste enlace, o impacto de latência entre {pqc_name} e {classical_name} é "
            "estatisticamente indistinguível do ruído do canal."
        )

    return {
        "pair": f"{pqc_name} vs. {classical_name}",
        "pqc_algorithm": pqc_name,
        "classical_algorithm": classical_name,
        "u_statistic": round(u_stat, 1),
        "p_value": p_value,
        "significant": significant,
        "pqc_median_ms": round(pqc_med, 2),
        "classical_median_ms": round(cls_med, 2),
        "median_diff_ms": round(diff_ms, 2),
        "overhead_pct": round(overhead_pct, 1),
        "interpretation": interpretation,
    }


def compute_tipping_point_sweep(
    primitives: Sequence[PrimitiveBenchmark],
    profile: LinkProfile,
    jitter_ms: float,
    sla_limit_ms: float = 1000.0,
    trials_per_point: int = 120,
    seed: int = 101,
) -> Dict[str, Any]:
    """Varre perda de pacotes de 0% a 20%, ajusta regressão polinomial e estima o Ponto de Ruptura SLA."""
    loss_grid_pct = np.linspace(0.0, 20.0, 11)  # 0%, 2%, 4%, ..., 20%
    rng = np.random.default_rng(seed)

    sweep_rows: List[Dict[str, Any]] = []
    poly_curves: Dict[str, Dict[str, Any]] = {}
    tipping_points: Dict[str, Optional[float]] = {}

    dense_x = np.linspace(0.0, 20.0, 101)

    for prim in primitives:
        p95_values: List[float] = []
        p50_values: List[float] = []

        for loss_pct in loss_grid_pct:
            loss_rate = float(loss_pct) / 100.0
            latencies = np.empty(trials_per_point, dtype=float)
            for idx in range(trials_per_point):
                lat_ms, _ = simulate_handshake_trial(
                    wire_bytes=prim.handshake_wire_bytes,
                    cpu_ms=prim.total_cpu_ms,
                    base_rtt_ms=profile.base_rtt_ms,
                    jitter_ms=jitter_ms,
                    loss_rate=loss_rate,
                    bandwidth_mbps=profile.bandwidth_mbps,
                    mtu_bytes=profile.mtu_bytes,
                    burst_correlation=profile.burst_correlation,
                    rng=rng,
                )
                latencies[idx] = lat_ms

            p50 = round(float(np.percentile(latencies, 50)), 2)
            p95 = round(float(np.percentile(latencies, 95)), 2)
            p50_values.append(p50)
            p95_values.append(p95)
            sweep_rows.append(
                {
                    "algorithm": prim.algorithm,
                    "family": prim.family,
                    "loss_pct": float(loss_pct),
                    "p50_ms": p50,
                    "p95_ms": p95,
                }
            )

        # Regressão polinomial grau 2 sobre a curva p95 vs. perda (%)
        coeffs = np.polyfit(loss_grid_pct, np.array(p95_values, dtype=float), deg=2)
        poly_fn = np.poly1d(coeffs)
        fitted_y = np.maximum(0.0, poly_fn(dense_x))

        # Identifica o primeiro ponto em [0%, 20%] onde a curva ajustada ultrapassa o SLA
        crossing_indices = np.where(fitted_y >= sla_limit_ms)[0]
        tipping_loss: Optional[float] = (
            round(float(dense_x[crossing_indices[0]]), 1) if len(crossing_indices) > 0 else None
        )
        tipping_points[prim.algorithm] = tipping_loss
        poly_curves[prim.algorithm] = {
            "x_loss_pct": [round(float(x), 2) for x in dense_x],
            "y_fitted_p95_ms": [round(float(y), 2) for y in fitted_y],
            "coeffs": [round(float(c), 4) for c in coeffs],
            "tipping_point_pct": tipping_loss,
        }

    return {
        "sweep_df": pd.DataFrame(sweep_rows),
        "poly_curves": poly_curves,
        "tipping_points": tipping_points,
        "sla_limit_ms": float(sla_limit_ms),
    }


def run_monte_carlo_suite(
    primitives: Sequence[PrimitiveBenchmark],
    profile: LinkProfile,
    loss_pct: float,
    jitter_ms: float,
    n_simulations: int = 400,
    sla_limit_ms: float = 1000.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Executa a suíte completa Monte Carlo + Bootstrap IC 95% + Mann-Whitney U + Tipping Point."""
    rng = np.random.default_rng(seed)
    loss_rate = float(np.clip(loss_pct, 0.0, 45.0)) / 100.0
    n_iter = max(30, int(n_simulations))

    samples_by_algo: Dict[str, np.ndarray] = {}
    summary_rows: List[Dict[str, Any]] = []
    long_rows: List[Dict[str, Any]] = []

    for prim in primitives:
        latencies = np.empty(n_iter, dtype=float)
        retrans = np.empty(n_iter, dtype=int)

        for i in range(n_iter):
            lat_ms, n_ret = simulate_handshake_trial(
                wire_bytes=prim.handshake_wire_bytes,
                cpu_ms=prim.total_cpu_ms,
                base_rtt_ms=profile.base_rtt_ms,
                jitter_ms=jitter_ms,
                loss_rate=loss_rate,
                bandwidth_mbps=profile.bandwidth_mbps,
                mtu_bytes=profile.mtu_bytes,
                burst_correlation=profile.burst_correlation,
                rng=rng,
            )
            latencies[i] = lat_ms
            retrans[i] = n_ret
            long_rows.append(
                {
                    "algorithm": prim.algorithm,
                    "family": prim.family,
                    "latency_ms": lat_ms,
                    "retransmissions": int(n_ret),
                }
            )

        samples_by_algo[prim.algorithm] = latencies
        p25, p50, p75, p95, p99 = np.percentile(latencies, [25, 50, 75, 95, 99])
        ci_low, ci_high = bootstrap_median_ci(latencies, n_boot=400, seed=seed)
        fragments = compute_fragment_count(prim.handshake_wire_bytes, mtu_bytes=profile.mtu_bytes)
        p_success = theoretical_first_try_success(loss_rate, fragments) * 100.0

        summary_rows.append(
            {
                "algorithm": prim.algorithm,
                "family": prim.family,
                "primitive_type": prim.primitive_type,
                "standard": prim.standard,
                "pk_bytes": prim.pk_bytes,
                "artifact_bytes": prim.artifact_bytes,
                "handshake_wire_bytes": prim.handshake_wire_bytes,
                "mtu_fragments": fragments,
                "first_try_success_pct": round(p_success, 1),
                "cpu_ms": prim.total_cpu_ms,
                "p50_ms": round(float(p50), 2),
                "ci95_low_ms": ci_low,
                "ci95_high_ms": ci_high,
                "p95_ms": round(float(p95), 2),
                "p99_ms": round(float(p99), 2),
                "iqr_ms": round(float(p75 - p25), 2),
                "retrans_rate_pct": round(float(np.mean(retrans > 0) * 100.0), 1),
            }
        )

    # Testes formais Mann-Whitney U (PQC vs. Clássico equivalente)
    hypothesis_tests: List[Dict[str, Any]] = []
    pairs = [
        ("ML-KEM-768", "X25519"),
        ("ML-DSA-65", "ECDSA-P256"),
        ("ML-DSA-65", "RSA-2048"),
    ]
    for pqc_alg, cls_alg in pairs:
        if pqc_alg in samples_by_algo and cls_alg in samples_by_algo:
            hypothesis_tests.append(
                mann_whitney_comparison(
                    samples_by_algo[pqc_alg],
                    samples_by_algo[cls_alg],
                    pqc_name=pqc_alg,
                    classical_name=cls_alg,
                )
            )

    tipping_data = compute_tipping_point_sweep(
        primitives=primitives,
        profile=profile,
        jitter_ms=jitter_ms,
        sla_limit_ms=sla_limit_ms,
        trials_per_point=max(60, min(140, n_iter // 2)),
        seed=seed + 59,
    )

    return {
        "summary_df": pd.DataFrame(summary_rows),
        "samples_df": pd.DataFrame(long_rows),
        "hypothesis_tests": hypothesis_tests,
        "tipping": tipping_data,
        "profile": profile,
        "loss_pct": float(loss_pct),
        "jitter_ms": float(jitter_ms),
        "n_simulations": n_iter,
        "sla_limit_ms": float(sla_limit_ms),
    }
