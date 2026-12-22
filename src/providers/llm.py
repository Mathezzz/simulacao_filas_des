from __future__ import annotations

import os
import time
from typing import Any

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel

from src.utils.logger import extract_token_usage, log_ai_usage

load_dotenv()


def get_chat_model(model_override: str | None = None, temperature: float = 0.2) -> BaseChatModel:
    """Instancia o modelo de chat conforme LLM_PROVIDER no .env."""
    provider = os.getenv("LLM_PROVIDER", "openrouter").lower()

    if provider == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY", "")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY não definida no .env")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model_override or os.getenv("OPENROUTER_MODEL", "google/gemini-2.5-flash-lite"),
            api_key=api_key,
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            temperature=temperature,
        )

    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY", "")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY não definida no .env")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model_override or os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            api_key=api_key,
            temperature=temperature,
        )

    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY", "")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY não definida no .env")
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=model_override or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            api_key=api_key,
            temperature=temperature,
        )

    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=model_override or os.getenv("OLLAMA_LLM_MODEL", "qwen2.5:3b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=temperature,
    )


def invoke_with_logging(llm: BaseChatModel, prompt: Any, caller: str = "unknown") -> Any:
    """Invoca o LLM e registra latência e consumo de tokens em logs/ai_usage.jsonl e logs/app.log."""
    provider = os.getenv("LLM_PROVIDER", "openrouter").lower()
    model_name = getattr(llm, "model_name", None) or getattr(llm, "model", "unknown")
    t0 = time.perf_counter()
    try:
        resp = llm.invoke(prompt)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        tokens = extract_token_usage(resp)
        log_ai_usage(
            caller=caller,
            provider=provider,
            model=str(model_name),
            tokens=tokens,
            latency_ms=latency_ms,
            status="ok",
        )
        return resp
    except Exception as exc:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        log_ai_usage(
            caller=caller,
            provider=provider,
            model=str(model_name),
            tokens={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            latency_ms=latency_ms,
            status="error",
            error=str(exc),
        )
        raise
