"""Testes unitários do Chaos Crypto Bench (NIST FIPS 203/204, MTU, Monte Carlo & Mann-Whitney U)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.channel_simulator import (
    LINK_PROFILES,
    compute_fragment_count,
    theoretical_first_try_success,
)
from src.crypto_primitives import OFFICIAL_SPECS, run_crypto_benchmarks
from src.stats_analyzer import (
    bootstrap_median_ci,
    mann_whitney_comparison,
    run_monte_carlo_suite,
)


def test_nist_fips_203_204_and_classical_byte_sizes() -> None:
    """Valida tamanhos oficiais em bytes de chaves e artefatos (RFC / NIST FIPS 203 & 204)."""
    results = {b.algorithm: b for b in run_crypto_benchmarks(rounds=3)}

    assert results["X25519"].pk_bytes == 32
    assert results["ECDSA-P256"].pk_bytes == 64
    assert results["RSA-2048"].pk_bytes == 256

    # NIST FIPS 203 — ML-KEM-768
    assert results["ML-KEM-768"].pk_bytes == 1184
    assert results["ML-KEM-768"].artifact_bytes == 1088

    # NIST FIPS 204 — ML-DSA-65
    assert results["ML-DSA-65"].pk_bytes == 1952
    assert results["ML-DSA-65"].artifact_bytes == 3309

    for bench in results.values():
        assert bench.total_cpu_ms > 0.0
        assert bench.total_crypto_bytes == bench.pk_bytes + bench.artifact_bytes


def test_mtu_fragmentation_and_delivery_probability() -> None:
    """Verifica contagem de fragmentos MTU (1500B) e decaimento exponencial (1 - p)^k."""
    x25519_wire = OFFICIAL_SPECS["X25519"]["pk_bytes"] + OFFICIAL_SPECS["X25519"]["artifact_bytes"] + 180
    mlkem_wire = OFFICIAL_SPECS["ML-KEM-768"]["pk_bytes"] + OFFICIAL_SPECS["ML-KEM-768"]["artifact_bytes"] + 200
    mldsa_wire = OFFICIAL_SPECS["ML-DSA-65"]["pk_bytes"] + OFFICIAL_SPECS["ML-DSA-65"]["artifact_bytes"] + 300

    k_x25519 = compute_fragment_count(x25519_wire, mtu_bytes=1500)
    k_mlkem = compute_fragment_count(mlkem_wire, mtu_bytes=1500)
    k_mldsa = compute_fragment_count(mldsa_wire, mtu_bytes=1500)

    assert k_x25519 == 1
    assert k_mlkem == 2
    assert k_mldsa == 4

    # A 10% de perda: (0.9)^1 = 0.90 vs (0.9)^4 = 0.6561
    assert theoretical_first_try_success(0.10, k_x25519) == pytest.approx(0.90)
    assert theoretical_first_try_success(0.10, k_mldsa) == pytest.approx(0.90 ** 4, abs=1e-4)
    assert theoretical_first_try_success(0.10, k_mldsa) < theoretical_first_try_success(0.10, k_x25519)


def test_bootstrap_ci_and_mann_whitney_u() -> None:
    """Valida IC 95% Bootstrap e teste não-paramétrico Mann-Whitney U."""
    rng = np.random.default_rng(123)
    fast_samples = rng.normal(loc=100.0, scale=10.0, size=200)
    slow_samples = rng.normal(loc=320.0, scale=25.0, size=200)

    ci_low, ci_high = bootstrap_median_ci(fast_samples, n_boot=300, seed=42)
    med = float(np.median(fast_samples))
    assert ci_low <= med <= ci_high

    sig_res = mann_whitney_comparison(slow_samples, fast_samples, "ML-DSA-65", "ECDSA-P256")
    assert sig_res["significant"] is True
    assert sig_res["p_value"] < 0.001
    assert sig_res["median_diff_ms"] > 150.0

    same_res = mann_whitney_comparison(fast_samples, fast_samples, "A", "B")
    assert same_res["significant"] is False
    assert same_res["p_value"] >= 0.05


def test_monte_carlo_suite_under_tactical_radio_degradation() -> None:
    """Executa suíte Monte Carlo completa em rádio tático degradado e verifica coerência estatística."""
    primitives = run_crypto_benchmarks(rounds=3)
    profile = LINK_PROFILES["Rádio Tático / Drone (EW)"]

    suite = run_monte_carlo_suite(
        primitives=primitives,
        profile=profile,
        loss_pct=12.0,
        jitter_ms=50.0,
        n_simulations=150,
        sla_limit_ms=1000.0,
        seed=42,
    )

    summary_df = suite["summary_df"]
    assert len(summary_df) == 5
    assert len(suite["hypothesis_tests"]) == 3
    assert len(suite["tipping"]["sweep_df"]) == 5 * 11

    for _, row in summary_df.iterrows():
        assert row["ci95_low_ms"] <= row["p50_ms"] <= row["ci95_high_ms"]
        assert row["p50_ms"] <= row["p95_ms"] <= row["p99_ms"]

    # Sob 12% de perda, ML-DSA-65 (4 fragmentos) deve sofrer mais retransmissões que X25519 (1 fragmento)
    ret_x25519 = float(summary_df[summary_df["algorithm"] == "X25519"]["retrans_rate_pct"].iloc[0])
    ret_mldsa = float(summary_df[summary_df["algorithm"] == "ML-DSA-65"]["retrans_rate_pct"].iloc[0])
    assert ret_mldsa > ret_x25519
