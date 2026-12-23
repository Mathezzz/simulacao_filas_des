from __future__ import annotations

import math
from collections import deque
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
    """Coleta contínua de métricas de fila e servidor após o warm-up, incluindo por tipo de entidade."""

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
    reneged: int = 0
    completed: int = 0
    wait_times: list[float] = field(default_factory=list)
    service_times: list[float] = field(default_factory=list)
    total_times: list[float] = field(default_factory=list)
    wait_by_type: dict[str, list[float]] = field(default_factory=dict)
    completed_by_type: dict[str, int] = field(default_factory=dict)
    server_role_counts: dict[str, dict[str, int]] = field(default_factory=dict)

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

    def record_completion(
        self,
        entity_type: str,
        wait: float,
        svc_time: float,
        total_time: float,
        server_name: str | None = None,
    ) -> None:
        self.completed += 1
        self.wait_times.append(wait)
        self.service_times.append(svc_time)
        self.total_times.append(total_time)
        self.wait_by_type.setdefault(entity_type, []).append(wait)
        self.completed_by_type[entity_type] = self.completed_by_type.get(entity_type, 0) + 1
        if server_name:
            counts = self.server_role_counts.setdefault(server_name, {})
            counts[entity_type] = counts.get(entity_type, 0) + 1

    def finalize(self) -> dict[str, Any]:
        effective_time = max(1e-9, self.horizon - self.warmup)
        waits = np.array(self.wait_times, dtype=float) if self.wait_times else np.array([0.0])
        totals = np.array(self.total_times, dtype=float) if self.total_times else np.array([0.0])
        services = np.array(self.service_times, dtype=float) if self.service_times else np.array([0.0])

        by_type = {}
        for etype, wlist in self.wait_by_type.items():
            arr = np.array(wlist, dtype=float)
            by_type[etype] = {
                "completed": self.completed_by_type.get(etype, 0),
                "avg_wait": float(np.mean(arr)),
                "p95_wait": float(np.percentile(arr, 95)),
            }

        return {
            "station": self.name,
            "servers": self.servers,
            "arrivals": self.arrivals,
            "rejected": self.rejected,
            "reneged": self.reneged,
            "renege_rate": self.reneged / max(1, self.arrivals),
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
            "by_entity_type": by_type,
            "server_role_counts": self.server_role_counts,
        }


class _PriorityOverflowStation:
    """Estação com 2+ servidores: servidor(es) normal(is) atendem apenas fila normal (priority >= 1);
    servidor preferencial (index 0) atende fila prioritária (priority == 0) se existir, senão fila normal.
    """

    def __init__(
        self,
        env: simpy.Environment,
        servers: int,
        capacity: int | None,
        warmup: float,
        svc_sampler: DistributionSampler,
        mon: StationMonitor,
    ) -> None:
        self.env = env
        self.servers = servers
        self.capacity = capacity
        self.warmup = warmup
        self.svc_sampler = svc_sampler
        self.mon = mon
        self.prio_queue: deque[tuple[float, str, simpy.Event]] = deque()
        self.norm_queue: deque[tuple[float, str, simpy.Event]] = deque()
        self.busy_count = 0
        self.arrival_signal = env.event()

        # Servidor 0: preferencial para prioridade com fallback para normal
        env.process(self._worker("Servidor_Prioritario_Fallback", allow_priority=True, allow_normal=True))
        # Demais servidores: dedicados à fila normal
        for idx in range(1, servers):
            env.process(self._worker(f"Servidor_Normal_{idx}", allow_priority=False, allow_normal=True))

    def total_q_len(self) -> int:
        return len(self.prio_queue) + len(self.norm_queue)

    def _wake_workers(self) -> None:
        if not self.arrival_signal.triggered:
            self.arrival_signal.succeed()
        self.arrival_signal = self.env.event()

    def _worker(self, server_name: str, allow_priority: bool, allow_normal: bool) -> Any:
        while True:
            item = None
            if allow_priority and self.prio_queue:
                item = self.prio_queue.popleft()
            elif allow_normal and self.norm_queue:
                item = self.norm_queue.popleft()

            if item is None:
                yield self.arrival_signal
                continue

            stage_arrival, entity_type, done_event = item
            start_svc = self.env.now
            self.busy_count += 1
            self.mon.record_state(self.env.now, self.total_q_len(), self.busy_count)

            svc_time = self.svc_sampler.sample()
            yield self.env.timeout(svc_time)

            end_svc = self.env.now
            self.busy_count -= 1
            self.mon.record_state(self.env.now, self.total_q_len(), self.busy_count)

            wait = start_svc - stage_arrival
            if stage_arrival >= self.warmup:
                self.mon.record_completion(
                    entity_type=entity_type,
                    wait=wait,
                    svc_time=svc_time,
                    total_time=end_svc - stage_arrival,
                    server_name=server_name,
                )
            done_event.succeed(wait)

    def process_entity(self, entity_type: str, priority: int) -> Any:
        stage_arrival = self.env.now
        if self.capacity is not None and self.total_q_len() >= self.capacity:
            if stage_arrival >= self.warmup:
                self.mon.rejected += 1
            return None

        if stage_arrival >= self.warmup:
            self.mon.arrivals += 1

        done = self.env.event()
        if priority == 0:
            self.prio_queue.append((stage_arrival, entity_type, done))
        else:
            self.norm_queue.append((stage_arrival, entity_type, done))

        self.mon.record_state(self.env.now, self.total_q_len(), self.busy_count)
        self._wake_workers()
        wait = yield done
        return wait


def run_single_replication(model: ProcessModel, seed: int) -> dict[str, Any]:
    """Executa uma réplica DES suportando múltiplos geradores, lotes, prioridades, overflow e N estações."""
    sim_cfg = model.simulation
    base_unit = sim_cfg.base_unit
    horizon = sim_cfg.horizon
    warmup = sim_cfg.warmup_duration

    n_samplers = len(model.sources) + len(model.stations) + len(model.stations) + 1
    ss = np.random.SeedSequence(seed)
    seeds = [int(s.generate_state(1)[0]) for s in ss.spawn(n_samplers)]

    arrival_samplers = [
        DistributionSampler(src.interarrival_distribution, base_unit, seeds[i])
        for i, src in enumerate(model.sources)
    ]
    service_samplers = [
        DistributionSampler(st.service_distribution, base_unit, seeds[len(model.sources) + j])
        for j, st in enumerate(model.stations)
    ]
    renege_samplers = {
        j: DistributionSampler(
            st.renege_distribution, base_unit, seeds[len(model.sources) + len(model.stations) + j]
        )
        for j, st in enumerate(model.stations)
        if st.renege_distribution is not None
    }
    route_rng = np.random.default_rng(np.random.PCG64(seeds[-1]))
    station_idx_map = {st.name: i for i, st in enumerate(model.stations)}

    env = simpy.Environment()
    monitors = [
        StationMonitor(name=st.name, servers=st.servers, warmup=warmup, horizon=horizon)
        for st in model.stations
    ]

    resources: list[Any] = []
    overflow_stations: dict[int, _PriorityOverflowStation] = {}
    for idx, st in enumerate(model.stations):
        if st.server_policy == "priority_overflow":
            resources.append(None)
            overflow_stations[idx] = _PriorityOverflowStation(
                env=env,
                servers=st.servers,
                capacity=st.queue_capacity,
                warmup=warmup,
                svc_sampler=service_samplers[idx],
                mon=monitors[idx],
            )
        elif st.queue_rule == "PRIORITY":
            resources.append(simpy.PriorityResource(env, capacity=st.servers))
        else:
            resources.append(simpy.Resource(env, capacity=st.servers))

    system_completed = 0
    system_total_times: list[float] = []
    system_wait_times: list[float] = []

    def _pick_next_station(curr_idx: int, entity_type: str) -> int | None:
        st = model.stations[curr_idx]
        if not st.routes:
            return curr_idx + 1 if curr_idx + 1 < len(model.stations) else None
        candidates = [r for r in st.routes if r.entity_type is None or r.entity_type == entity_type]
        if not candidates:
            candidates = list(st.routes)
        probs = np.array([c.probability for c in candidates], dtype=float)
        probs = probs / probs.sum()
        chosen = candidates[int(route_rng.choice(len(candidates), p=probs))]
        if chosen.target_station is None:
            return None
        return station_idx_map.get(chosen.target_station)

    def entity_flow(entity_arrival_time: float, entity_type: str, priority: int) -> Any:
        nonlocal system_completed
        total_wait = 0.0
        idx: int | None = 0
        hops = 0
        max_hops = 50

        while idx is not None and hops < max_hops:
            hops += 1
            st = model.stations[idx]
            mon = monitors[idx]
            if idx in overflow_stations:
                wait = yield env.process(overflow_stations[idx].process_entity(entity_type, priority))
                if wait is None:
                    return
                total_wait += float(wait)
                idx = _pick_next_station(idx, entity_type)
                continue

            res = resources[idx]
            svc_sampler = service_samplers[idx]
            stage_arrival = env.now

            if st.queue_capacity is not None and len(res.queue) >= st.queue_capacity:
                if stage_arrival >= warmup:
                    mon.rejected += 1
                return

            if stage_arrival >= warmup:
                mon.arrivals += 1

            mon.record_state(env.now, len(res.queue), res.count)
            req = res.request(priority=priority) if st.queue_rule == "PRIORITY" else res.request()
            with req:
                if idx in renege_samplers:
                    patience = renege_samplers[idx].sample()
                    results = yield req | env.timeout(patience)
                    if req not in results:
                        if stage_arrival >= warmup:
                            mon.reneged += 1
                        mon.record_state(env.now, len(res.queue), res.count)
                        return
                else:
                    yield req

                start_svc = env.now
                mon.record_state(env.now, len(res.queue), res.count)

                svc_time = svc_sampler.sample()
                yield env.timeout(svc_time)

                end_svc = env.now
                mon.record_state(env.now, len(res.queue), res.count)

                wait = start_svc - stage_arrival
                total_wait += wait
                if stage_arrival >= warmup:
                    mon.record_completion(
                        entity_type=entity_type,
                        wait=wait,
                        svc_time=svc_time,
                        total_time=end_svc - stage_arrival,
                    )
            idx = _pick_next_station(idx, entity_type)

        if entity_arrival_time >= warmup:
            system_completed += 1
            system_wait_times.append(total_wait)
            system_total_times.append(env.now - entity_arrival_time)

    def make_generator(src_idx: int) -> Any:
        src = model.sources[src_idx]
        sampler = arrival_samplers[src_idx]
        first = convert_time(src.first_arrival, src.first_arrival_unit, base_unit)
        if first > 0:
            yield env.timeout(first)
        count = 0
        while True:
            if src.max_entities is not None and count >= src.max_entities:
                break
            for _ in range(src.batch_size):
                if src.max_entities is not None and count >= src.max_entities:
                    break
                env.process(entity_flow(env.now, src.entity_type, src.priority))
                count += 1
            iat = sampler.sample()
            yield env.timeout(iat)

    for i in range(len(model.sources)):
        env.process(make_generator(i))

    env.run(until=horizon)
    for idx in range(len(model.stations)):
        if idx in overflow_stations:
            ov = overflow_stations[idx]
            monitors[idx].record_state(horizon, ov.total_q_len(), ov.busy_count)
        else:
            monitors[idx].record_state(horizon, len(resources[idx].queue), resources[idx].count)

    station_metrics = [m.finalize() for m in monitors]
    sys_waits = np.array(system_wait_times, dtype=float) if system_wait_times else np.array([0.0])
    sys_totals = np.array(system_total_times, dtype=float) if system_total_times else np.array([0.0])

    return {
        "seed": seed,
        "unit": base_unit.value,
        "horizon": horizon,
        "warmup": warmup,
        "stations": station_metrics,
        "system": {
            "total_arrivals": station_metrics[0]["arrivals"],
            "total_completed": system_completed,
            "total_reneged": sum(m["reneged"] for m in station_metrics),
            "avg_wait": float(np.mean(sys_waits)),
            "p95_wait": float(np.percentile(sys_waits, 95)),
            "avg_system_time": float(np.mean(sys_totals)),
            "avg_queue_length": sum(m["avg_queue_length"] for m in station_metrics),
            "utilization": max(m["utilization"] for m in station_metrics),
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
        "total_reneged",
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

    station_summary: list[dict[str, Any]] = []
    for st_idx, st in enumerate(model.stations):
        st_entry: dict[str, Any] = {"station": st.name, "servers": st.servers}
        for sk in [
            "arrivals",
            "rejected",
            "reneged",
            "renege_rate",
            "completed",
            "avg_wait",
            "p50_wait",
            "p90_wait",
            "p95_wait",
            "avg_queue_length",
            "max_queue_length",
            "utilization",
        ]:
            vals = np.array([r["stations"][st_idx][sk] for r in reps], dtype=float)
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if n > 1 else 0.0
            ci95 = 1.96 * std / math.sqrt(n) if n > 1 else 0.0
            st_entry[sk] = {"mean": mean, "std": std, "ci95": ci95}

        # Agregar médias de espera por tipo de entidade entre as réplicas
        entity_types = set()
        for r in reps:
            entity_types.update(r["stations"][st_idx].get("by_entity_type", {}).keys())
        by_type_agg: dict[str, dict[str, float]] = {}
        for et in sorted(entity_types):
            waits_et = [
                r["stations"][st_idx]["by_entity_type"][et]["avg_wait"]
                for r in reps
                if et in r["stations"][st_idx].get("by_entity_type", {})
            ]
            comp_et = [
                r["stations"][st_idx]["by_entity_type"][et]["completed"]
                for r in reps
                if et in r["stations"][st_idx].get("by_entity_type", {})
            ]
            by_type_agg[et] = {
                "avg_wait_mean": float(np.mean(waits_et)) if waits_et else 0.0,
                "completed_mean": float(np.mean(comp_et)) if comp_et else 0.0,
            }
        st_entry["by_entity_type"] = by_type_agg
        station_summary.append(st_entry)

    return {
        "replications": n,
        "unit": model.simulation.base_unit.value,
        "summary": summary,
        "stations_summary": station_summary,
        "replication_details": reps,
    }


def check_littles_law(
    avg_queue_len: float, arrival_rate: float, avg_wait: float, tol: float = 0.20
) -> dict[str, Any]:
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
