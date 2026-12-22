---
name: queueing-theory-distributions
description: Regras de teoria das filas e ajuste estatístico de distribuições para simulação de eventos discretos (DES).
---

# Skill: Teoria das Filas e Ajuste de Distribuições

1. **Dados mínimos necessários**:
   - **Interchegadas**: exigem timestamps individuais de chegada ordenados cronologicamente dentro do mesmo turno/janela operacional.
   - **Tempos de serviço**: exigem par `(início, fim)` do atendimento ou duração medida individualmente.
   - **Dados agregados por hora**: permitem estimar taxa média ($\lambda$), mas **não** recuperam a variabilidade individual; devem ser marcados como limitação explícita.
2. **Não forçar família paramétrica**:
   - Comparar `exponential`, `gamma`, `lognormal`, `weibull`, `triangular`, `uniform` e `constant` por KS-test e AIC/BIC.
   - Se nenhuma família paramétrica tiver aderência aceitável ou houver multimodalidade, usar **distribuição empírica** (`empirical`).
3. **Sazonalidade e turnos**:
   - Verificar variação da taxa de chegada por hora do dia. Se houver picos/turnos distintos, alertar o usuário antes de assumir regime estacionário.
4. **Estabilidade**:
   - Calcular $\rho = \lambda / (c \mu)$. Se $\rho \ge 1$, o sistema é instável e a Lei de Little estacionária ($L = \lambda W$) não se aplica.
5. **Transparência**:
   - Toda premissa sem evidência nos dados deve ser perguntada via HITL (uma pergunta por vez, priorizada por impacto) ou marcada explicitamente como `provisional_assumption`.
