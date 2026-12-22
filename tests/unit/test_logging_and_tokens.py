import json
from types import SimpleNamespace

from src.utils import logger as app_logger


def test_extract_token_usage_and_logging(tmp_path, monkeypatch):
    monkeypatch.setattr(app_logger, "LOGS_DIR", tmp_path)
    monkeypatch.setattr(app_logger, "APP_LOG_PATH", tmp_path / "app.log")
    monkeypatch.setattr(app_logger, "AI_LOG_PATH", tmp_path / "ai_usage.jsonl")

    fake_resp = SimpleNamespace(usage_metadata={"input_tokens": 120, "output_tokens": 45, "total_tokens": 165})
    tokens = app_logger.extract_token_usage(fake_resp)
    assert tokens == {"prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165}

    app_logger.log_ai_usage(
        caller="test_node",
        provider="openrouter",
        model="google/gemini-2.5-flash-lite",
        tokens=tokens,
        latency_ms=250.5,
    )

    ai_lines = (tmp_path / "ai_usage.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(ai_lines) == 1
    rec = json.loads(ai_lines[0])
    assert rec["total_tokens"] == 165
    assert rec["category"] == "AI"
