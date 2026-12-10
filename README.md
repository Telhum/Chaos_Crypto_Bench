# 📡 Chaos Crypto Bench — Benchmark PQC em Canais Táticos Degradados

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NIST PQC](https://img.shields.io/badge/NIST-FIPS%20203%20%7C%20204-2563EB?style=for-the-badge)
![Monte Carlo](https://img.shields.io/badge/Stats-Monte%20Carlo%20%7C%20Bootstrap%20%7C%20Mann--Whitney-0891B2?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Telemetry%20Lab-Streamlit%20%2B%20Plotly-0F172A?style=for-the-badge)
![Pytest](https://img.shields.io/badge/Tests-Pytest-059669?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

> **Laboratório estocástico de guerra eletrônica e engenharia de comunicações para medir estatisticamente o comportamento da Criptografia Pós-Quântica do NIST (`ML-KEM-768` e `ML-DSA-65`) frente a algoritmos clássicos (`X25519`, `ECDSA-P256`, `RSA-2048`) sob perda de pacotes em rajada, jitter e fragmentação MTU.**

---

## 💡 Explicação Simples (Para Qualquer Pessoa Entender)

A migração para a **Criptografia Pós-Quântica (PQC)** não é difícil por causa da velocidade do processador — na fibra óptica de um data center, `ML-KEM-768` é quase instantâneo.

**Onde está o verdadeiro gargalo em cenários críticos (drones, satélites, rádio tático e redes móveis congestionadas)?**
No **tamanho dos pacotes na rede**:
- Uma chave `X25519` clássica cabe facilmente em **1 único pacote IP** (MTU 1500 bytes).
- Uma assinatura pós-quântica **`ML-DSA-65` (FIPS 204)** tem mais de **5.200 bytes** somando chave pública e assinatura — exigindo **4 pacotes fragmentados**.
- Se o canal está sob interferência (*jamming*) perdendo 10% dos pacotes, perder **qualquer um** dos 4 fragmentos obriga a retransmitir e dispara a latência!

O **Chaos Crypto Bench** combina medições reais de CPU com **simulações estocásticas de Monte Carlo (Gilbert-Elliott + Jitter Gamma)**, calcula **Intervalos de Confiança de 95% via Bootstrap**, aplica o **Teste de Mann-Whitney U** e descobre o **Ponto de Ruptura (Tipping Point)** exato onde o enlace viola o SLA.

---

## 📸 Preview do Laboratório (Telemetry Lab / Scientific Slate)

> *(Salve os prints em `docs/images/` conforme `docs/images/README.md` para exibição automática no GitHub.)*

| Stress Test & Curva de Ruptura SLA | Anatomia de Fragmentação & Mann-Whitney U |
| :---: | :---: |
| ![Stress Test e Curva de Ruptura](docs/images/dashboard_stress.png) | ![Fragmentação MTU e Inferência](docs/images/dashboard_inference.png) |

---

## 1. Arquitetura do Sistema

```mermaid
flowchart LR
    subgraph Crypto["Camada Criptografica (src/crypto_primitives.py)"]
        CL["Classicos Nativos: X25519, ECDSA-P256, RSA-2048 (cryptography)"]
        PQ["NIST PQC: ML-KEM-768 & ML-DSA-65 (liboqs ou Emulacao Calibrada NumPy+SHAKE-256)"]
    end

    subgraph Channel["Canal Degradado (src/channel_simulator.py)"]
        MTU["Fragmentacao MTU 1500B -> k pacotes"]
        GE["Perda em Rajada (Markov Gilbert-Elliott) + Jitter Gamma"]
        RET["Backoff & Retransmissao TCP/QUIC"]
        MTU --> GE --> RET
    end

    subgraph Stats["Inferencia Estatistica (src/stats_analyzer.py)"]
        MC["Monte Carlo (N=100..1000)"]
        BS["p50/p95/p99, IQR & IC 95% Bootstrap"]
        MW["Teste Mann-Whitney U (U, p-value)"]
        TP["Regressao Polinomial & Tipping Point SLA (0%-20%)"]
        MC --> BS
        MC --> MW
        MC --> TP
    end

    subgraph UI["Telemetry Lab (src/app.py)"]
        DASH["Dashboard Scientific Slate (Streamlit + Plotly)"]
    end

    CL --> Channel
    PQ --> Channel
    Channel --> MC
    BS --> DASH
    MW --> DASH
    TP --> DASH
```

---

## 2. Tamanhos Oficiais NIST vs. Clássicos & Guia de Defesa Técnica

| Algoritmo | Padrão | Chave Pública | Ciphertext / Assinatura | Pacotes MTU (1500 B) | $P(\text{sucesso})$ a 10% perda |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`X25519`** | RFC 7748 | 32 B | 32 B | **1** | 90,0% |
| **`ECDSA-P256`** | FIPS 186-5 | 64 B | 64 B | **1** | 90,0% |
| **`RSA-2048`** | RFC 8017 | 256 B | 256 B | **1** | 90,0% |
| **`ML-KEM-768`** | NIST FIPS 203 | **1.184 B** | **1.088 B** | **2** | 81,0% |
| **`ML-DSA-65`** | NIST FIPS 204 | **1.952 B** | **3.309 B** | **4** | **65,6%** |

### Pontos-Chave para Entrevistas (Cibersegurança, Defesa, PF & ABIN)
1. **Por que usar Mann-Whitney U e Bootstrap em vez de Média e Teste *t*?**
   Latências de rede com retransmissões têm **cauda longa fortemente assimétrica** (não seguem distribuição normal). Mediana + IQR + Bootstrap 95% + Mann-Whitney U são estatisticamente corretos e imunes à distorção de outliers extremos.
2. **Por que o modelo Gilbert-Elliott?**
   Em enlaces táticos/sem fio, perdas ocorrem em **rajadas** (interferência/jamming), não isoladas — a cadeia de Markov de 2 estados modela esse acoplamento temporal entre fragmentos consecutivos.
3. **Transparência sobre `liboqs`:**
   O módulo `crypto_primitives.py` tenta usar `oqs` nativo em C automaticamente e, caso não esteja compilado no SO, ativa emulação matemática determinística de reticulados (`numpy` + `hashlib.shake_256`) com os tamanhos exatos em bytes do NIST FIPS 203/204 — exibindo o modo ativo no topo do laboratório.

---

## 3. Estrutura do Repositório

```text
Chaos_Crypto_Bench/
├── docs/
│   └── images/
│       └── README.md             # Guia dos prints exibidos no README
├── src/
│   ├── __init__.py               # Metadados do pacote
│   ├── crypto_primitives.py      # Benchmark real (cryptography + liboqs / emulação calibrada NIST)
│   ├── channel_simulator.py      # Gilbert-Elliott burst loss, Jitter Gamma, MTU e retransmissão
│   ├── stats_analyzer.py         # Monte Carlo, Bootstrap IC 95%, Mann-Whitney U e Tipping Point
│   └── app.py                    # Dashboard Scientific Slate / Telemetry Lab (Streamlit + Plotly)
├── tests/
│   └── test_bench.py             # Testes unitários com pytest
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 4. Como Executar

### 1. Clonar e configurar o ambiente virtual

**Windows (PowerShell):**
```powershell
git clone https://github.com/Telhum/Chaos_Crypto_Bench.git
cd Chaos_Crypto_Bench
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
git clone https://github.com/Telhum/Chaos_Crypto_Bench.git
cd Chaos_Crypto_Bench
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Executar o Laboratório Interativo
```bash
streamlit run src/app.py
```
Acesse em `http://localhost:8501`.

### 3. Rodar os Testes Unitários (`pytest`)
```bash
pytest -v
```
