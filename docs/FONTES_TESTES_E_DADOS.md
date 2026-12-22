# Fontes de Questões de Prova, Benchmarks e Datasets Públicos (DES / Teoria das Filas)

Este documento reúne as referências acadêmicas, problemas resolvidos usados como gabarito nos testes e repositórios públicos de dados discretos para avaliação do agente.

---

## 1. Questões Clássicas de Prova e Exemplos de Referência

| Caso de Teste | Origem / Referência | Parâmetros do Problema | Gabarito Analítico |
|---|---|---|---|
| `test_exam_mm1_georgia_tech` | Problema clássico M/M/1 (Georgia Tech ISyE / AtoZmath) | $\lambda = 10\text{/h}$ (6 min), $\mu = 12\text{/h}$ (5 min), $c = 1$ | $\rho = 0{,}8333$, $L_q \approx 4{,}17$, $W_q \approx 25\text{ min}$ |
| `test_exam_mm2_georgia_tech` | Problema comparativo M/M/2 (Georgia Tech ISyE / AtoZmath) | $\lambda = 10\text{/h}$ (6 min), $\mu = 6\text{/h}$ por servidor (10 min), $c = 2$ | $\rho = 0{,}8333$, $P_0 = 1/11$, $L_q \approx 3{,}79$, $W_q \approx 22{,}7\text{ min}$ |
| `test_exam_priority_non_preemptive_mm1` | Fila M/M/1 com 2 classes de prioridade não-preemptiva (IIT Kanpur / Real-Statistics) | $\lambda_{\text{alta}} = 2\text{/h}$, $\lambda_{\text{normal}} = 3\text{/h}$, $\mu = 10\text{/h}$ | $\rho = 0{,}50$, $W_q^{(\text{alta})} = 3{,}75\text{ min}$, $W_q^{(\text{normal})} = 7{,}50\text{ min}$ |
| `test_two_servers_priority_with_normal_fallback` | Política mista de atendimento (`priority_overflow`) | 2 servidores: S1 exclusivo Normal; S2 preferencial Prioritário com fallback Normal | Estabiliza mesmo com $\lambda_{\text{normal}} > \mu$ e reduz espera dos prioritários |

---

## 2. Links de Exemplos SimPy e Literatura

- **SimPy Official Examples (`Bank Renege`, `Movie Renege`, `Gas Station`)**:
  https://simpy.readthedocs.io/en/latest/examples/index.html

---

## 3. Links para Datasets Públicos de Sistemas Discretos

- **Technion SEEM Lab — Call Center Data ("Anonymous Bank", 12 meses de registros reais com timestamps de chegada, início/fim de atendimento e códigos de prioridade)**:
  https://iew.technion.ac.il/serveng/callcenterdata/index.html
- **GitHub `Rajesh-Nair/Call-centre-timeseries-data-analysis`** (análise e scripts sobre os logs do Technion):
  https://github.com/Rajesh-Nair/Call-centre-timeseries-data-analysis
- **GitHub `h2oai/app-mojo-servlet`** (inclui `callcenter_data.csv` derivado do Technion com tipos de serviço/prioridade):
  https://github.com/h2oai/app-mojo-servlet
- **GitHub `1lmao/Queuing-Theory`** (implementações M/M/1, M/M/k, M/G/1 em Python):
  https://github.com/1lmao/Queuing-Theory
- **Kaggle** (busca direta pelos títulos):
  - *Smart Queue Wait-Time Dataset (Bank & Hospital)*
  - *Call Centre Queue Simulation*
  - *Emergency Service - Triage Application*
