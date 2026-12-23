from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

LOGS_DIR = Path("logs")
APP_LOG_PATH = LOGS_DIR / "app.log"
AI_LOG_PATH = LOGS_DIR / "ai_usage.jsonl"
_TZ = ZoneInfo("America/Sao_Paulo")


def get_app_logger(name: str = "simulacao_des") -> logging.Logger:
    """Retorna logger estruturado para logs/app.log e stdout (Google Cloud Logging)."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        logger.propagate = False
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler = logging.FileHandler(APP_LOG_PATH, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
    return logger


def extract_token_usage(response: Any) -> dict[str, int]:
    """Extrai contagem de tokens de um AIMessage do LangChain."""
    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict) and usage:
        return {
            "prompt_tokens": int(usage.get("input_tokens", 0)),
            "completion_tokens": int(usage.get("output_tokens", 0)),
            "total_tokens": int(usage.get("total_tokens", 0)),
        }

    resp_meta = getattr(response, "response_metadata", None)
    if isinstance(resp_meta, dict):
        tu = resp_meta.get("token_usage") or resp_meta.get("usage") or {}
        if isinstance(tu, dict) and tu:
            p = int(tu.get("prompt_tokens", tu.get("input_tokens", 0)))
            c = int(tu.get("completion_tokens", tu.get("output_tokens", 0)))
            t = int(tu.get("total_tokens", p + c))
            return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": t}

    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def log_ai_usage(
    *,
    caller: str,
    provider: str,
    model: str,
    tokens: dict[str, int],
    latency_ms: float,
    status: str = "ok",
    error: str | None = None,
) -> None:
    """Registra consumo de tokens em logs/ai_usage.jsonl e emite JSON estruturado no stdout (Cloud Logging)."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "severity": "ERROR" if status == "error" else "INFO",
        "timestamp": datetime.now(_TZ).isoformat(timespec="seconds"),
        "category": "AI",
        "caller": caller,
        "provider": provider,
        "model": model,
        "prompt_tokens": tokens.get("prompt_tokens", 0),
        "completion_tokens": tokens.get("completion_tokens", 0),
        "total_tokens": tokens.get("total_tokens", 0),
        "latency_ms": round(latency_ms, 1),
        "status": status,
        "error": error,
    }
    line = json.dumps(record, ensure_ascii=False)
    with AI_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")

    # Emite JSON estruturado no stdout para indexação automática no Google Cloud Logging
    print(line, file=sys.stdout, flush=True)

    logger = get_app_logger("simulacao_des.ai")
    logger.info(
        "[AI] caller=%s provider=%s model=%s in=%d out=%d total=%d latency_ms=%.1f status=%s",
        caller,
        provider,
        model,
        record["prompt_tokens"],
        record["completion_tokens"],
        record["total_tokens"],
        record["latency_ms"],
        status,
    )
