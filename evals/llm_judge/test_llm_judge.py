import json
import os
from pathlib import Path

import pytest
from pydantic import BaseModel, Field

from src.providers.llm import get_chat_model

CASES_PATH = Path(__file__).parent / "judge_cases.json"
CASES = json.loads(CASES_PATH.read_text(encoding="utf-8"))


class JudgeEvaluation(BaseModel):
    accessible_language: int = Field(ge=1, le=5, description="Clareza para público não-técnico (1-5)")
    covers_all_params: int = Field(ge=1, le=5, description="Cobre chegadas, saídas, espera média/P95, fila e utilização (1-5)")
    actionable_recommendation: int = Field(ge=1, le=5, description="Identifica gargalo, o que expandir e para quanto (1-5)")
    rationale: str


@pytest.mark.llm_judge
@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_llm_as_a_judge_explanation(case):
    agent_llm = get_chat_model(temperature=0.2)
    prompt = (
        f"Você é um engenheiro de simulação explicando os resultados para um gestor.\n"
        f"Processo: {case['process_description']}\n"
        f"Dados da simulação: {case['metrics_context']}\n"
        f"Explique em linguagem acessível todos os parâmetros de saída (chegadas, saídas, espera média, P95, "
        f"tamanho da fila, utilização, estabilidade) e faça uma recomendação clara do que expandir e para quanto."
    )
    explanation = str(agent_llm.invoke(prompt).content)

    judge_llm = get_chat_model(
        model_override=os.getenv("JUDGE_MODEL", "google/gemini-2.5-flash-lite"),
        temperature=0.0,
    ).with_structured_output(JudgeEvaluation)

    verdict: JudgeEvaluation = judge_llm.invoke(
        f"Avalie a explicação abaixo para o contexto: {case['metrics_context']}\n\nExplicação:\n{explanation}"
    )
    assert verdict.accessible_language >= 4, verdict.rationale
    assert verdict.covers_all_params >= 4, verdict.rationale
    assert verdict.actionable_recommendation >= 4, verdict.rationale
