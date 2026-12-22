from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import simpy

from src.models.process_schema import (
    DistributionSpec,
    ProcessModel,
    TimeUnit,
    convert_time,
)


class DistributionSampler:
    """Amostrador determinístico de distribuições em unidade-base da simulação."""

    def __init__(self, spec: DistributionSpec, base_unit: TimeUnit, seed: int) -> None:
        self.spec = spec
        self.base_unit = base_unit
        self.rng = np.random.default_rng(np.random.PCG64(seed))

    def _conv(self, val: float) -> float:
        return convert_time(val, self.spec.unit, self.base_unit)

    def sample(self) -> float:
        fam = self.spec.family
        p = self.spec.params

        if fam == "constant":
            return max(1e-9, self._conv(p["value"]))
        if fam == "exponential":
            return max(1e-9, self._conv(float(self.rng.exponential(scale=p["mean"]))))
        if fam == "normal":
            val = float(self.rng.normal(loc=p["mean"], scale=max(1e-9, p.get("std", 1.0))))
            return max(1e-9, self._conv(val))
        if fam == "lognormal":
            # params: mu (log-scale) e sigma (log-scale)
            val = float(self.rng.lognormal(mean=p["mu"], sigma=max(1e-9, p["sigma"])))
            return max(1e-9, self._conv(val))
        if fam == "gamma":
            val = float(self.rng.gamma(shape=p["shape"], scale=p["scale"]))
            return max(1e-9, self._conv(val))
        if fam == "weibull":
            val = float(p["scale"] * self.rng.weibull(a=p["shape"]))
            return max(1e-9, self._conv(val))
        if fam == "triangular":
            val = float(self.rng.triangular(left=p["min"], mode=p["mode"], right=p["max"]))
            return max(1e-9, self._conv(val))
        if fam == "uniform":
            val = float(self.rng.uniform(low=p["min"], high=p["max"]))
            return max(1e-9, self._conv(val))
        if fam == "empirical":
            idx = int(self.rng.integers(0, len(self.spec.empirical_values)))
            return max(1e-9, self._conv(self.spec.empirical_values[idx]))

        raise ValueError(f"Família de distribuição não suportada: {fam}")


@dataclass
class StationMonitor:
    """Coleta contínua de métricas de fila e servidor após o warm-up."""

    name: str
    servers: int
    warmup: float
    horizon: float
    last_event_time: float = 0.0
    area_queue_len: float = 0.0
    area_busy_servers: float = 0.0
    max_queue_len: int = 0
    arrivals: int = 0
    rejected: int = 0
    completed: int = 0
    wait_times: list[float] = field(default_factory=list)
    service_times: list[float] = field(default_factory=list)
    total_times: list[float] = field(default_factory=list)

    def record_state(self, now: float, queue_len: int, busy_servers: int) -> None:
        if now > self.warmup:
            start = max(self.last_event_time, self.warmup)
            dt = now - start
            if dt > 0:
                self.area_queue_len += queue_len * dt
                self.area_busy_servers += busy_servers * dt
            if queue_len > self.max_queue_len:
                self.max_queue_len = queue_len
        self.last_event_time = now

    def finalize(self) -> dict[str, Any]:
        effective_time = max(1e-9, self.horizon - self.warmup)
        waits = np.array(self.wait_times, dtype=float) if self.wait_times else np.array([0.0])
        totals = np.array(self.total_times, dtype=float) if self.total_times else np.array([0.0])
        services = np.array(self.service_times, dtype=float) if self.service_times else np.array([0.0])
        return {
            "station": self.name,
            "servers": self.servers,
            "arrivals": self.arrivals,
            "rejected": self.rejected,
            "completed": self.completed,
            "avg_wait": float(np.mean(waits)),
            "p50_wait": float(np.percentile(waits, 50)),
            "p90_wait": float(np.percentile(waits, 90)),
            "p95_wait": float(np.percentile(waits, 95)),
            "max_wait": float(np.max(waits)),
            "avg_service": float(np.mean(services)),
            "avg_system_time": float(np.mean(totals)),
            "avg_queue_length": self.area_queue_len / effective_time,
            "max_queue_length": self.max_queue_len,
            "utilization": self.area_busy_servers / (effective_time * self.servers),
        }


def run_single_replication(model: ProcessModel, seed: int) -> dict[str, Any]:
    """Executa uma réplica DES para 1 gerador, 1 fila direta e 1 servidor (MVP simples)."""
    if len(model.sources) != 1 or len(model.stations) != 1:
        raise ValueError(
            "O motor simples suporta exatamente 1 fonte e 1 estação. "
            "Use o motor completo para múltiplas fontes/estações."
        )

    sim_cfg = model.simulation
    base_unit = sim_cfg.base_unit
    horizon = sim_cfg.horizon
    warmup = sim_cfg.warmup_duration

    source = model.sources[0]
    station = model.stations[0]

    ss = np.random.SeedSequence(seed)
    arrival_seed, service_seed = [int(s.generate_state(1)[0]) for s in ss.spawn(2)]

    arrival_sampler = DistributionSampler(source.interarrival_distribution, base_unit, arrival_seed)
    service_sampler = DistributionSampler(station.service_distribution, base_unit, service_seed)

    env = simpy.Environment()
    resource = simpy.Resource(env, capacity=station.servers)
    monitor = StationMonitor(
        name=station.name,
        servers=station.servers,
        warmup=warmup,
        horizon=horizon,
    )

    def handle_entity(arrival_time: float) -> Any:
        if station.queue_capacity is not None and len(resource.queue) >= station.queue_capacity:
            if arrival_time >= warmup:
                monitor.rejected += 1
            return

        if arrival_time >= warmup:
            monitor.arrivals += 1

        monitor.record_state(env.now, len(resource.queue), resource.count)
        with resource.request() as req:
            yield req
            start_service = env.now
            monitor.record_state(env.now, len(resource.queue), resource.count)

            svc_time = service_sampler.sample()
            yield env.timeout(svc_time)

            end_service = env.now
            monitor.record_state(env.now, len(resource.queue), resource.count)

            if arrival_time >= warmup:
                wait = start_service - arrival_time
                monitor.completed += 1
                monitor.wait_times.append(wait)
                monitor.service_times.append(svc_time)
                monitor.total_times.append(end_service - arrival_time)

    def entity_generator() -> Any:
        first = convert_time(source.first_arrival, source.first_arrival_unit, base_unit)
        if first > 0:
            yield env.timeout(first)
        count = 0
        while True:
            if source.max_entities is not None and count >= source.max_entities:
                break
            env.process(handle_entity(env.now))
            count += 1
            iat = arrival_sampler.sample()
            yield env.timeout(iat)

    env.process(entity_generator())
    env.run(until=horizon)
    monitor.record_state(horizon, len(resource.queue), resource.count)

    station_metrics = monitor.finalize()
    return {
        "seed": seed,
        "unit": base_unit.value,
        "horizon": horizon,
        "warmup": warmup,
        "stations": [station_metrics],
        "system": {
            "total_arrivals": station_metrics["arrivals"],
            "total_completed": station_metrics["completed"],
            "avg_wait": station_metrics["avg_wait"],
            "p95_wait": station_metrics["p95_wait"],
            "avg_system_time": station_metrics["avg_system_time"],
            "avg_queue_length": station_metrics["avg_queue_length"],
            "utilization": station_metrics["utilization"],
        },
    }


def run_replications(model: ProcessModel) -> dict[str, Any]:
    """Executa N réplicas independentes e consolida média e IC 95%."""
    n = model.simulation.replications
    base_seed = model.simulation.base_seed
    reps = [run_single_replication(model, base_seed + i) for i in range(n)]

    metric_keys = [
        "total_arrivals",
        "total_completed",
        "avg_wait",
        "p95_wait",
        "avg_system_time",
        "avg_queue_length",
        "utilization",
    ]
    summary: dict[str, dict[str, float]] = {}
    for k in metric_keys:
        vals = np.array([r["system"][k] for r in reps], dtype=float)
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        ci95 = 1.96 * std / math.sqrt(n) if n > 1 else 0.0
        summary[k] = {"mean": mean, "std": std, "ci95": ci95}

    return {
        "replications": n,
        "unit": model.simulation.base_unit.value,
        "summary": summary,
        "replication_details": reps,
    }


def check_littles_law(avg_queue_len: float, arrival_rate: float, avg_wait: float, tol: float = 0.20) -> dict[str, Any]:
    """Verifica consistência pela Lei de Little (Lq = lambda * Wq) em sistemas estáveis."""
    expected_lq = arrival_rate * avg_wait
    denom = max(expected_lq, 1e-6)
    rel_error = abs(avg_queue_len - expected_lq) / denom
    return {
        "observed_lq": avg_queue_len,
        "expected_lq": expected_lq,
        "relative_error": rel_error,
        "passed": rel_error <= tol,
    }
