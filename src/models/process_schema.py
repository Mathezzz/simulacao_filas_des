from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class TimeUnit(str, Enum):
    SECONDS = "s"
    MINUTES = "min"
    HOURS = "h"
    DAYS = "d"


_TO_SECONDS: dict[TimeUnit, float] = {
    TimeUnit.SECONDS: 1.0,
    TimeUnit.MINUTES: 60.0,
    TimeUnit.HOURS: 3600.0,
    TimeUnit.DAYS: 86400.0,
}


def convert_time(value: float, from_unit: TimeUnit, to_unit: TimeUnit) -> float:
    """Converte um valor numérico entre unidades de tempo."""
    if from_unit == to_unit:
        return float(value)
    return float(value) * _TO_SECONDS[from_unit] / _TO_SECONDS[to_unit]


class Provenance(str, Enum):
    DATA_OBSERVED = "data_observed"
    USER_CONFIRMED = "user_confirmed"
    PROVISIONAL_ASSUMPTION = "provisional_assumption"


DistributionFamily = Literal[
    "constant",
    "exponential",
    "normal",
    "lognormal",
    "gamma",
    "weibull",
    "triangular",
    "uniform",
    "empirical",
]


class DistributionSpec(BaseModel):
    """Especificação estatística de uma distribuição de tempo."""

    family: DistributionFamily
    params: dict[str, float] = Field(default_factory=dict)
    unit: TimeUnit = TimeUnit.MINUTES
    empirical_values: list[float] = Field(default_factory=list)
    sample_size: int | None = None
    fit_method: str | None = None
    ks_stat: float | None = None
    ks_pvalue: float | None = None
    aic: float | None = None
    limitations: list[str] = Field(default_factory=list)
    provenance: Provenance = Provenance.PROVISIONAL_ASSUMPTION

    @model_validator(mode="after")
    def _validate_family_params(self) -> DistributionSpec:
        if self.family == "empirical" and not self.empirical_values:
            raise ValueError("Distribuição empírica exige 'empirical_values' não vazio.")
        if self.family == "constant" and "value" not in self.params:
            raise ValueError("Distribuição 'constant' exige parâmetro 'value'.")
        if self.family == "exponential" and "mean" not in self.params:
            raise ValueError("Distribuição 'exponential' exige parâmetro 'mean'.")
        return self

    def mean_in_unit(self, target_unit: TimeUnit) -> float | None:
        """Retorna a média teórica/empírica convertida para target_unit, quando disponível."""
        val: float | None = None
        if self.family == "constant":
            val = self.params.get("value")
        elif self.family == "exponential":
            val = self.params.get("mean")
        elif self.family == "normal":
            val = self.params.get("mean")
        elif self.family == "triangular":
            a, m, b = self.params.get("min"), self.params.get("mode"), self.params.get("max")
            if a is not None and m is not None and b is not None:
                val = (a + m + b) / 3.0
        elif self.family == "uniform":
            a, b = self.params.get("min"), self.params.get("max")
            if a is not None and b is not None:
                val = (a + b) / 2.0
        elif self.family == "empirical" and self.empirical_values:
            val = sum(self.empirical_values) / len(self.empirical_values)
        elif "mean" in self.params:
            val = self.params["mean"]

        if val is None:
            return None
        return convert_time(val, self.unit, target_unit)


class ArrivalSource(BaseModel):
    """Fonte de entidades análoga ao EntityGenerator do JaamSim."""

    name: str = "Gerador_1"
    entity_type: str = "Cliente"
    priority: int = Field(default=1, ge=0, description="Menor número = maior prioridade (0=Alta, 1=Normal)")
    interarrival_distribution: DistributionSpec
    first_arrival: float = 0.0
    first_arrival_unit: TimeUnit = TimeUnit.MINUTES
    batch_size: int = Field(default=1, ge=1)
    max_entities: int | None = Field(default=None, ge=1)
    provenance: Provenance = Provenance.PROVISIONAL_ASSUMPTION


class RouteOption(BaseModel):
    """Rota condicional após término do serviço em uma estação."""

    target_station: str | None = Field(
        default=None, description="Nome da próxima estação; None encerra no EntitySink."
    )
    probability: float = Field(default=1.0, gt=0.0, le=1.0)
    entity_type: str | None = Field(
        default=None, description="Opcional: restringe esta rota a um tipo específico de entidade."
    )


class StationSpec(BaseModel):
    """Estação de atendimento análoga a Queue + Server/Resource no JaamSim."""

    name: str = "Estacao_1"
    queue_rule: Literal["FIFO", "PRIORITY"] = "FIFO"
    server_policy: Literal["shared", "priority_overflow"] = "shared"
    queue_capacity: int | None = Field(default=None, ge=1)
    servers: int = Field(default=1, ge=1)
    service_distribution: DistributionSpec
    renege_distribution: DistributionSpec | None = Field(
        default=None, description="Paciência máxima na fila antes de abandonar (reneging)."
    )
    routes: list[RouteOption] = Field(
        default_factory=list, description="Rotas condicionais após atendimento; vazio = sequencial."
    )
    provenance: Provenance = Provenance.PROVISIONAL_ASSUMPTION

    @model_validator(mode="after")
    def _validate_policy(self) -> StationSpec:
        if self.server_policy == "priority_overflow" and self.servers < 2:
            raise ValueError("server_policy='priority_overflow' exige pelo menos 2 servidores.")
        return self


class ScenarioSpec(BaseModel):
    """Variação comparativa sobre o caso-base."""

    name: str
    description: str = ""
    station_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)


class SLATarget(BaseModel):
    """Meta de nível de serviço para dimensionamento automático de servidores."""

    max_avg_wait: float | None = Field(default=None, gt=0)
    max_p95_wait: float | None = Field(default=None, gt=0)
    max_renege_rate: float | None = Field(default=None, ge=0, le=1.0)
    max_servers_to_try: int = Field(default=10, ge=1, le=50)


class SimulationConfig(BaseModel):
    """Parâmetros de controle da simulação."""

    base_unit: TimeUnit = TimeUnit.MINUTES
    horizon: float = Field(default=480.0, gt=0)
    warmup_duration: float = Field(default=60.0, ge=0)
    replications: int = Field(default=20, ge=1, le=200)
    base_seed: int = 42
    scenarios: list[ScenarioSpec] = Field(default_factory=list)
    sla_target: SLATarget | None = None

    @model_validator(mode="after")
    def _validate_warmup(self) -> SimulationConfig:
        if self.warmup_duration >= self.horizon:
            raise ValueError("warmup_duration deve ser menor que horizon.")
        return self


class AssumptionRecord(BaseModel):
    """Premissa explícita registrada no modelo."""

    key: str
    description: str
    value: Any
    provenance: Provenance = Provenance.PROVISIONAL_ASSUMPTION


class PendingQuestion(BaseModel):
    """Pergunta HITL priorizada por impacto no modelo."""

    id: str
    question: str
    impact: Literal["high", "medium", "low"] = "high"
    field_path: str
    suggested_options: list[str] = Field(default_factory=list)
    default_value: Any = None
    answered: bool = False
    answer: Any = None


class ProcessModel(BaseModel):
    """Modelo intermediário independente do motor de simulação."""

    schema_version: str = "1.0"
    name: str = "Processo_Fila_Simples"
    description: str = ""
    sources: list[ArrivalSource] = Field(min_length=1)
    stations: list[StationSpec] = Field(min_length=1)
    simulation: SimulationConfig = Field(default_factory=SimulationConfig)
    assumptions: list[AssumptionRecord] = Field(default_factory=list)
    pending_questions: list[PendingQuestion] = Field(default_factory=list)
