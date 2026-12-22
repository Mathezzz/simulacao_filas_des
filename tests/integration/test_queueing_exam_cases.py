from src.models.process_schema import (
    ArrivalSource,
    DistributionSpec,
    ProcessModel,
    SimulationConfig,
    StationSpec,
    TimeUnit,
)
from src.sim.compiler import validate_and_compile_model
from src.sim.engine import check_littles_law, run_replications


def test_exam_mm1_georgia_tech():
    """Caso de prova M/M/1 (Georgia Tech / AtoZmath):
    Descrição: Balcão único com chegadas Poisson (lambda = 10 clientes/h -> média 6 min)
    e tempo de atendimento exponencial por 1 servidor rápido (mu = 12 clientes/h -> média 5 min).
    Gabarito analítico: rho = 0.8333, Lq = 4.17 clientes, Wq = 25.0 min, Little consistente.
    """
    model = ProcessModel(
        name="Exam_MM1_GeorgiaTech",
        description="Questão clássica de prova M/M/1: 1 servidor rápido (lambda=10/h, mu=12/h).",
        sources=[
            ArrivalSource(
                name="Chegadas_MM1",
                entity_type="Cliente",
                interarrival_distribution=DistributionSpec(
                    family="exponential", params={"mean": 6.0}, unit=TimeUnit.MINUTES
                ),
            )
        ],
        stations=[
            StationSpec(
                name="Guiche_Unico",
                queue_rule="FIFO",
                servers=1,
                service_distribution=DistributionSpec(
                    family="exponential", params={"mean": 5.0}, unit=TimeUnit.MINUTES
                ),
            )
        ],
        simulation=SimulationConfig(
            base_unit=TimeUnit.MINUTES,
            horizon=6000.0,
            warmup_duration=600.0,
            replications=20,
            base_seed=201,
        ),
    )
    compiled = validate_and_compile_model(model)
    assert compiled["is_system_stable"] is True
    assert abs(compiled["max_rho"] - (10.0 / 12.0)) < 1e-4

    res = run_replications(model)
    s = res["summary"]
    assert abs(s["utilization"]["mean"] - 0.8333) < 0.05
    assert 18.0 <= s["avg_wait"]["mean"] <= 34.0
    assert 2.8 <= s["avg_queue_length"]["mean"] <= 5.8
    little = check_littles_law(
        avg_queue_len=s["avg_queue_length"]["mean"],
        arrival_rate=1.0 / 6.0,
        avg_wait=s["avg_wait"]["mean"],
        tol=0.15,
    )
    assert little["passed"]


def test_exam_mm2_georgia_tech():
    """Caso de prova M/M/2 (Georgia Tech / AtoZmath):
    Descrição: Mesmo fluxo de chegadas (lambda = 10/h -> média 6 min), mas com 2 servidores
    paralelos trabalhando cada um a mu = 6/h (média 10 min), mantendo capacidade total 12/h.
    Gabarito analítico: rho = 0.8333, Lq = 3.79 clientes, Wq = 22.7 min (< 25 min do M/M/1).
    """
    model = ProcessModel(
        name="Exam_MM2_GeorgiaTech",
        description="Questão clássica de prova M/M/2: 2 servidores paralelos (lambda=10/h, mu=6/h cada).",
        sources=[
            ArrivalSource(
                name="Chegadas_MM2",
                entity_type="Cliente",
                interarrival_distribution=DistributionSpec(
                    family="exponential", params={"mean": 6.0}, unit=TimeUnit.MINUTES
                ),
            )
        ],
        stations=[
            StationSpec(
                name="Guiche_Duplo",
                queue_rule="FIFO",
                servers=2,
                service_distribution=DistributionSpec(
                    family="exponential", params={"mean": 10.0}, unit=TimeUnit.MINUTES
                ),
            )
        ],
        simulation=SimulationConfig(
            base_unit=TimeUnit.MINUTES,
            horizon=6000.0,
            warmup_duration=600.0,
            replications=20,
            base_seed=202,
        ),
    )
    compiled = validate_and_compile_model(model)
    assert compiled["is_system_stable"] is True
    assert abs(compiled["max_rho"] - (10.0 / 12.0)) < 1e-4

    res = run_replications(model)
    s = res["summary"]
    assert abs(s["utilization"]["mean"] - 0.8333) < 0.05
    assert 16.0 <= s["avg_wait"]["mean"] <= 30.0
    little = check_littles_law(
        avg_queue_len=s["avg_queue_length"]["mean"],
        arrival_rate=1.0 / 6.0,
        avg_wait=s["avg_wait"]["mean"],
        tol=0.15,
    )
    assert little["passed"]


def test_exam_priority_non_preemptive_mm1():
    """Caso de prova de Fila com Prioridade Não-Preemptiva (IIT Kanpur / Real-Statistics):
    Descrição: Helpdesk M/M/1 com 2 classes: Alta Prioridade (priority=0, lambda=2/h -> 30 min)
    e Normal (priority=1, lambda=3/h -> 20 min), atendimento comum mu=10/h (6 min).
    Gabarito analítico: rho=0.5, Wq(Alta) = 3.75 min e Wq(Normal) = 7.50 min.
    """
    model = ProcessModel(
        name="Exam_Priority_MM1",
        description="Fila M/M/1 com prioridade não-preemptiva (Alta=2/h, Normal=3/h, Serviço=10/h).",
        sources=[
            ArrivalSource(
                name="Chamados_Alta_Prioridade",
                entity_type="Prioritario",
                priority=0,
                interarrival_distribution=DistributionSpec(
                    family="exponential", params={"mean": 30.0}, unit=TimeUnit.MINUTES
                ),
            ),
            ArrivalSource(
                name="Chamados_Normais",
                entity_type="Normal",
                priority=1,
                interarrival_distribution=DistributionSpec(
                    family="exponential", params={"mean": 20.0}, unit=TimeUnit.MINUTES
                ),
            ),
        ],
        stations=[
            StationSpec(
                name="Helpdesk",
                queue_rule="PRIORITY",
                server_policy="shared",
                servers=1,
                service_distribution=DistributionSpec(
                    family="exponential", params={"mean": 6.0}, unit=TimeUnit.MINUTES
                ),
            )
        ],
        simulation=SimulationConfig(
            base_unit=TimeUnit.MINUTES,
            horizon=6000.0,
            warmup_duration=600.0,
            replications=25,
            base_seed=303,
        ),
    )
    compiled = validate_and_compile_model(model)
    assert compiled["is_system_stable"] is True
    assert abs(compiled["max_rho"] - 0.5) < 1e-4

    res = run_replications(model)
    by_type = res["stations_summary"][0]["by_entity_type"]
    wq_prio = by_type["Prioritario"]["avg_wait_mean"]
    wq_norm = by_type["Normal"]["avg_wait_mean"]

    # Verifica aderência ao gabarito analítico (3.75 min vs 7.50 min)
    assert 2.5 <= wq_prio <= 5.2
    assert 5.5 <= wq_norm <= 10.0
    assert wq_prio < wq_norm


def test_two_servers_priority_with_normal_fallback():
    """Caso especial de 2 servidores com fila preferencial + fallback para fila normal:
    Descrição: 2 servidores, onde o Servidor 1 atende somente clientes Normais (priority=1) e o
    Servidor 2 atende clientes Prioritários (priority=0) caso existam na fila, mas consome da
    fila dos Normais sempre que não houver Prioritário aguardando (server_policy='priority_overflow').
    Com taxa Normal acima da capacidade de 1 servidor (IAT=4 min, serviço=5 min -> 1.25 > 1), o sistema
    só permanece estável e com baixa espera graças ao fallback do Servidor 2 para a fila Normal.
    """
    model = ProcessModel(
        name="Two_Servers_Priority_Overflow",
        description="2 servidores: 1 dedicado normal + 1 preferencial prioridade com fallback normal.",
        sources=[
            ArrivalSource(
                name="Clientes_Prioritarios",
                entity_type="Prioritario",
                priority=0,
                interarrival_distribution=DistributionSpec(
                    family="exponential", params={"mean": 20.0}, unit=TimeUnit.MINUTES
                ),
            ),
            ArrivalSource(
                name="Clientes_Normais",
                entity_type="Normal",
                priority=1,
                interarrival_distribution=DistributionSpec(
                    family="exponential", params={"mean": 4.0}, unit=TimeUnit.MINUTES
                ),
            ),
        ],
        stations=[
            StationSpec(
                name="Atendimento_Misto",
                queue_rule="PRIORITY",
                server_policy="priority_overflow",
                servers=2,
                service_distribution=DistributionSpec(
                    family="exponential", params={"mean": 5.0}, unit=TimeUnit.MINUTES
                ),
            )
        ],
        simulation=SimulationConfig(
            base_unit=TimeUnit.MINUTES,
            horizon=4000.0,
            warmup_duration=400.0,
            replications=20,
            base_seed=404,
        ),
    )
    compiled = validate_and_compile_model(model)
    # lambda_total = 1/20 + 1/4 = 0.30/min; capacidade 2 servidores * (1/5) = 0.40/min -> rho = 0.75
    assert compiled["is_system_stable"] is True
    assert abs(compiled["max_rho"] - 0.75) < 1e-4

    res = run_replications(model)
    st_sum = res["stations_summary"][0]
    by_type = st_sum["by_entity_type"]

    # Prioritários esperam muito menos que Normais
    assert by_type["Prioritario"]["avg_wait_mean"] < by_type["Normal"]["avg_wait_mean"]
    # O servidor preferencial realmente consome clientes Normais como fallback
    role_counts = res["replication_details"][0]["stations"][0]["server_role_counts"]
    pref_counts = role_counts["Servidor_Prioritario_Fallback"]
    assert pref_counts.get("Prioritario", 0) > 0
    assert pref_counts.get("Normal", 0) > 0
    # Servidor Normal atende exclusivamente Normais
    norm_counts = role_counts["Servidor_Normal_1"]
    assert norm_counts.get("Prioritario", 0) == 0
    assert norm_counts.get("Normal", 0) > 0
