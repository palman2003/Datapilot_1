"""
Thin factory around langchain_openai.ChatOpenAI pointed at Qwen's
OpenAI-compatible endpoint (DashScope by default, or Hugging Face
Inference Endpoints as a drop-in alternative).

Both providers expose an OpenAI-compatible `/chat/completions` route
that supports function/tool calling for qwen-plus / qwen-max /
Qwen2.5-Instruct family models, which is what lets LangGraph bind
tools directly onto the model.
"""
from langchain_openai import ChatOpenAI

from app.config import settings


def get_llm(temperature: float = 0.1) -> ChatOpenAI:
    if settings.QWEN_PROVIDER == "huggingface":
        if not settings.HF_API_KEY:
            raise RuntimeError("HF_API_KEY is not set in the environment / .env file")
        return ChatOpenAI(
            model=settings.HF_MODEL,
            api_key=settings.HF_API_KEY,
            base_url=settings.HF_BASE_URL,
            temperature=temperature,
        )

    # default: dashscope
    if not settings.QWEN_API_KEY:
        raise RuntimeError("QWEN_API_KEY is not set in the environment / .env file")
    return ChatOpenAI(
        model=settings.QWEN_MODEL,
        api_key=settings.QWEN_API_KEY,
        base_url=settings.QWEN_BASE_URL,
        temperature=temperature,
    )
