# Chaos Crypto Bench

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square)
![NIST PQC](https://img.shields.io/badge/NIST-FIPS%20203%20%7C%20204-2563EB?style=flat-square)
![Stats](https://img.shields.io/badge/Stats-Monte%20Carlo%20%7C%20Bootstrap%20%7C%20Mann--Whitney-0891B2?style=flat-square)
![Pytest](https://img.shields.io/badge/Tests-4%20passed-10B981?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

Benchmark estatístico e simulador estocástico de enlaces degradados comparando Criptografia Pós-Quântica padronizada pelo NIST (`ML-KEM-768` e `ML-DSA-65`) contra algoritmos clássicos (`X25519`, `ECDSA-P256` e `RSA-2048`) sob perda de pacotes em rajada, jitter e fragmentação MTU.

## Motivação

Em enlaces de fibra óptica com perda próxima de zero, o custo computacional de `ML-KEM-768` e `ML-DSA-65` é competitivo com primitivas clássicas. O gargalo real surge em canais degradados (rádio tático, enlaces de drones sob interferência, satélite LEO e redes móveis congestionadas): os artefatos pós-quânticos são dezenas de vezes maiores, forçando a fragmentação do handshake em múltiplos pacotes IP. Construí este projeto para quantificar, com simulações de Monte Carlo e testes não-paramétricos, exatamente em qual taxa de perda a fragmentação MTU faz o handshake pós-quântico violar o SLA.

## Preview do Laboratório

> Prints opcionais podem ser adicionados em `docs/images/` conforme `docs/images/README.md`.

| Stress Test e Curva de Ruptura SLA | Fragmentação MTU e Inferência Estatística |
| :---: | :---: |
| ![Stress Test e Curva de Ruptura](docs/images/dashboard_stress.png) | ![Fragmentação MTU e Inferência](docs/images/dashboard_inference.png) |

## Principais Achados Experimentais

Na simulação de referência sobre o perfil **Rádio Tático / Drone (EW)** (`RTT base = 260 ms`, `jitter = 65 ms`, `perda = 10%`, `MTU = 1500 B`, `N = 350` rodadas Monte Carlo, `SLA = 1000 ms`):

- **Amplificação de retransmissões por fragmentação MTU:**
  - `X25519` (`k = 1` pacote): `p50 = 322,5 ms`, `p95 = 860,7 ms`, taxa de retransmissão `10,0%`.
  - `ECDSA-P256` (`k = 1` pacote): `p50 = 327,7 ms`, `p95 = 870,6 ms`, taxa de retransmissão `12,3%`.
  - `RSA-2048` (`k = 1` pacote): `p50 = 407,2 ms`, `p95 = 953,4 ms`, taxa de retransmissão `8,6%`.
  - `ML-KEM-768` (`k = 2` pacotes): `p50 = 335,4 ms`, `p95 = 983,2 ms`, taxa de retransmissão `20,0%`.
  - `ML-DSA-65` (`k = 4` pacotes): `p50 = 353,0 ms`, `p95 = 1668,9 ms`, taxa de retransmissão `30,0%` (cauda p95 `1,92×` maior que `ECDSA-P256`).
- **Significância estatística (Mann-Whitney U):**
  - `ML-KEM-768 vs. X25519`: $U = 71\,303{,}5$, $p = 1{,}71 \times 10^{-4}$ ($\Delta\text{mediana} = +12{,}9\text{ ms}$).
  - `ML-DSA-65 vs. ECDSA-P256`: $U = 76\,830{,}5$, $p = 5{,}74 \times 10^{-9}$ ($\Delta\text{mediana} = +25{,}4\text{ ms}$, com impacto crítico concentrado na cauda p95).
- **Ponto de Ruptura SLA (`p95 >= 1000 ms`, varredura 0%–20% com regressão polinomial):**
  - `ML-DSA-65` (`k = 4`) viola o SLA já em **4,8% de perda**.
  - `ML-KEM-768` (`k = 2`) viola o SLA em **9,0% de perda**.
  - `X25519` (`k = 1`) e `ECDSA-P256` (`k = 1`) sustentam até **14,2%** e **15,0%**, respectivamente.

## Arquitetura

```mermaid
flowchart LR
    subgraph Crypto["Primitivas (src/crypto_primitives.py)"]
        CL["X25519, ECDSA-P256, RSA-2048 (cryptography)"]
        PQ["ML-KEM-768 & ML-DSA-65 (liboqs ou Emulacao Calibrada NumPy+SHAKE-256)"]
    end

    subgraph Channel["Canal Estocastico (src/channel_simulator.py)"]
        MTU["Fragmentacao MTU 1500B -> k pacotes"]
        GE["Perda em Rajada Gilbert-Elliott + Jitter Gamma + Backoff"]
        MTU --> GE
    end

    subgraph Stats["Inferencia (src/stats_analyzer.py)"]
        MC["Monte Carlo + p50/p95/p99 + IQR + IC 95% Bootstrap"]
        MW["Mann-Whitney U + Curva Tipping Point (0%-20%)"]
    end

    subgraph UI["Interface (src/app.py)"]
        DASH["Dashboard Scientific Slate (Streamlit + Plotly)"]
    end

    CL --> Channel
    PQ --> Channel
    Channel --> MC --> MW --> DASH
```

## Metodologia Estatística

| Algoritmo | Padrão | Chave Pública | Ciphertext / Assinatura | Fragmentos MTU (`1500 B`) | $P(\text{sucesso})$ a 10% perda |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `X25519` | RFC 7748 | 32 B | 32 B | 1 | 90,0% |
| `ECDSA-P256` | FIPS 186-5 | 64 B | 64 B | 1 | 90,0% |
| `RSA-2048` | RFC 8017 | 256 B | 256 B | 1 | 90,0% |
| `ML-KEM-768` | NIST FIPS 203 | 1.184 B | 1.088 B | 2 | 81,0% |
| `ML-DSA-65` | NIST FIPS 204 | 1.952 B | 3.309 B | 4 | 65,6% |

- **Fragmentação MTU:** a probabilidade analítica de entrega sem retransmissão decai segundo $P(\text{sucesso}) = (1 - p)^k$.
- **Perda em rajada:** o canal utiliza cadeia de Markov de 2 estados (**Gilbert-Elliott**) combinada a jitter **Gamma** e backoff exponencial em retransmissões.
- **Inferência não-paramétrica:** como distribuições com retransmissões têm cauda longa assimétrica, utiliza-se **IC 95% Bootstrap** para a mediana e **teste de Mann-Whitney U** em vez de testes paramétricos baseados em normalidade.
- **Modo de execução PQC:** `src/crypto_primitives.py` detecta `oqs`/`liboqs` nativo em C automaticamente e, na sua ausência, executa emulação determinística baseada em operações de reticulados em `numpy` + `hashlib.shake_256` calibrada nos tamanhos oficiais NIST, exibindo o modo ativo no cabeçalho do dashboard.

## Estrutura do Repositório

```text
Chaos_Crypto_Bench/
├── .streamlit/
│   └── config.toml
├── docs/
│   └── images/
│       └── README.md
├── src/
│   ├── __init__.py
│   ├── crypto_primitives.py
│   ├── channel_simulator.py
│   ├── stats_analyzer.py
│   └── app.py
├── tests/
│   └── test_bench.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Execução

```bash
git clone https://github.com/Telhum/Chaos_Crypto_Bench.git
cd Chaos_Crypto_Bench
python -m venv .venv
```

Ative o ambiente virtual e instale as dependências:

```powershell
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```bash
# Linux / macOS
source .venv/bin/activate
pip install -r requirements.txt
```

Execute o dashboard ou a suíte de testes:

```bash
streamlit run src/app.py
pytest -v
```
