from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel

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
