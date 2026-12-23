from __future__ import annotations

from typing import Any, TypedDict


class ExecutionStep(TypedDict):
    node: str
    status: str  # "running" | "completed" | "waiting_hitl" | "error"
    summary: str
    timestamp: str


class SimulationAgentState(TypedDict, total=False):
    process_description: str
    file_path: str
    sheet_name: str | None
    sla_max_avg_wait: float | None
    execution_trace: list[ExecutionStep]
    data_profile: dict[str, Any]
    column_mapping: dict[str, str | None]
    distribution_report: dict[str, Any]
    text_extraction: dict[str, Any]
    process_model: dict[str, Any]
    hitl_history: list[dict[str, Any]]
    model_confirmed: bool
    compiled_summary: dict[str, Any]
    simulation_results: dict[str, Any]
    executive_summary: str
    report_md: str
    report_html: str
    errors: list[str]
