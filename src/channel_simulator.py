"""Simulador estocástico de canais táticos degradados e fragmentação MTU.

Modela:
  - Perda de pacotes em rajada pelo modelo de Markov de 2 estados **Gilbert-Elliott**;
  - Jitter assimétrico com distribuição Gamma / Log-normal;
  - Fragmentação de payloads pós-quânticos sobre MTU (padrão 1500 bytes);
  - Probabilidade analítica de entrega sem perda: P(sucesso) = (1 - p)^k;
  - Retransmissões TCP/QUIC com backoff exponencial quando qualquer fragmento é perdido.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class LinkProfile:
    """Parâmetros físicos padrão de um enlace de comunicação."""

    name: str
    description: str
    base_rtt_ms: float
    default_jitter_ms: float
    default_loss_pct: float
    bandwidth_mbps: float
    mtu_bytes: int = 1500
    burst_correlation: float = 0.25  # Tendência de perdas em rajada (Gilbert-Elliott)


LINK_PROFILES: Dict[str, LinkProfile] = {
    "Fibra Óptica (Data Center)": LinkProfile(
        name="Fibra Óptica (Data Center)",
        description="Enlace terrestre de altíssima disponibilidade e baixa latência.",
        base_rtt_ms=8.0,
        default_jitter_ms=1.5,
        default_loss_pct=0.2,
        bandwidth_mbps=1000.0,
        mtu_bytes=1500,
        burst_correlation=0.10,
    ),
    "4G / 5G Urbano": LinkProfile(
        name="4G / 5G Urbano",
        description="Rede móvel celular sujeita a handover, congestão e micro-rajadas.",
        base_rtt_ms=42.0,
        default_jitter_ms=14.0,
        default_loss_pct=2.0,
        bandwidth_mbps=120.0,
        mtu_bytes=1500,
        burst_correlation=0.22,
    ),
    "Satélite LEO (Tático)": LinkProfile(
        name="Satélite LEO (Tático)",
        description="Enlace orbital de baixa altitude com jitter moderado e perdas intermitentes.",
        base_rtt_ms=120.0,
        default_jitter_ms=30.0,
        default_loss_pct=4.5,
        bandwidth_mbps=50.0,
        mtu_bytes=1500,
        burst_correlation=0.30,
    ),
    "Rádio Tático / Drone (EW)": LinkProfile(
        name="Rádio Tático / Drone (EW)",
        description="Enlace contestado de guerra eletrônica (jamming, baixo throughput e alta perda em rajada).",
        base_rtt_ms=260.0,
        default_jitter_ms=65.0,
        default_loss_pct=10.0,
        bandwidth_mbps=4.0,
        mtu_bytes=1500,
        burst_correlation=0.42,
    ),
}


def compute_fragment_count(
    wire_bytes: int,
    mtu_bytes: int = 1500,
    header_overhead_bytes: int = 40,
) -> int:
    """Calcula quantos fragmentos IP (k) são necessários para transportar `wire_bytes`."""
    effective_mss = max(256, int(mtu_bytes) - int(header_overhead_bytes))
    return max(1, int(math.ceil(max(1, int(wire_bytes)) / effective_mss)))


def theoretical_first_try_success(loss_rate: float, fragments: int) -> float:
    """Probabilidade analítica de entregar todos os k fragmentos sem perda: (1 - p)^k."""
    p = float(np.clip(loss_rate, 0.0, 0.999))
    k = max(1, int(fragments))
    return float((1.0 - p) ** k)


def _gilbert_elliott_packet_losses(
    n_fragments: int,
    mean_loss: float,
    burst_corr: float,
    rng: np.random.Generator,
) -> bool:
    """Simula a perda de k fragmentos consecutivos usando cadeia de Markov Gilbert-Elliott.

    Estado G (Good): baixa taxa de perda; Estado B (Bad/Jamming): alta taxa de perda.
    Retorna `True` se **pelo menos 1** dos `k` fragmentos foi perdido.
    """
    if mean_loss <= 0.0:
        return False
    if mean_loss >= 0.99:
        return True

    # Calibra probabilidades de transição p_gb (G->B) e p_bg (B->G) para manter perda média ≈ mean_loss
    p_loss_good = mean_loss * 0.25
    p_loss_bad = min(0.85, max(mean_loss * 2.8, mean_loss + 0.20))
    pi_bad = float(np.clip((mean_loss - p_loss_good) / max(1e-6, p_loss_bad - p_loss_good), 0.01, 0.95))

    p_bg = float(np.clip(1.0 - burst_corr, 0.15, 0.95))
    p_gb = float(np.clip(p_bg * (pi_bad / max(1e-6, 1.0 - pi_bad)), 0.005, 0.95))

    # Estado inicial estacionário
    in_bad_state = bool(rng.random() < pi_bad)
    for _ in range(n_fragments):
        drop_prob = p_loss_bad if in_bad_state else p_loss_good
        if rng.random() < drop_prob:
            return True
        if in_bad_state:
            if rng.random() < p_bg:
                in_bad_state = False
        else:
            if rng.random() < p_gb:
                in_bad_state = True
    return False


def _sample_jitter_ms(jitter_ms: float, rng: np.random.Generator) -> float:
    """Amostra jitter assimétrico positivo usando distribuição Gamma (cauda longa realista)."""
    if jitter_ms <= 0.0:
        return 0.0
    # shape=2.0 produz distribuição assimétrica à direita com média = jitter_ms
    return float(rng.gamma(shape=2.0, scale=jitter_ms / 2.0))


def simulate_handshake_trial(
    wire_bytes: int,
    cpu_ms: float,
    base_rtt_ms: float,
    jitter_ms: float,
    loss_rate: float,
    bandwidth_mbps: float = 50.0,
    mtu_bytes: int = 1500,
    burst_correlation: float = 0.25,
    max_retransmissions: int = 6,
    rng: np.random.Generator | None = None,
) -> Tuple[float, int]:
    """Simula 1 rodada completa de handshake TLS sobre canal degradado.

    Returns:
        Tupla `(latencia_total_ms, num_retransmissoes)`.
    """
    gen = rng if rng is not None else np.random.default_rng()
    fragments = compute_fragment_count(wire_bytes, mtu_bytes=mtu_bytes)

    # Tempo de serialização no link (bits / bandwidth)
    serialization_ms = (wire_bytes * 8.0) / (max(0.5, bandwidth_mbps) * 1_000.0)

    # 1 RTT inicial + jitter + serialização + tempo real de CPU
    total_ms = cpu_ms + base_rtt_ms + _sample_jitter_ms(jitter_ms, gen) + serialization_ms
    retransmissions = 0

    # Retransmissões TCP/QUIC com backoff progressivo (RTO ≈ 1.45 * RTT) quando qualquer fragmento cai
    rto_base_ms = max(40.0, base_rtt_ms * 1.45 + jitter_ms * 1.5)

    for attempt in range(max_retransmissions):
        lost = _gilbert_elliott_packet_losses(
            n_fragments=fragments,
            mean_loss=loss_rate,
            burst_corr=burst_correlation,
            rng=gen,
        )
        if not lost:
            break
        retransmissions += 1
        backoff = min(4.0, 1.35 ** attempt)
        total_ms += (rto_base_ms * backoff) + _sample_jitter_ms(jitter_ms, gen) + serialization_ms

    return round(float(total_ms), 2), retransmissions
