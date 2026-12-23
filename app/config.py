"""
Central configuration for DataPilot.
Reads from environment variables / .env file.
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM provider selection
    QWEN_PROVIDER: str = "dashscope"  # dashscope | huggingface

    # DashScope (Qwen native / OpenAI-compatible)
    QWEN_API_KEY: str = ""
    QWEN_BASE_URL: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    QWEN_MODEL: str = "qwen-plus"

    # Hugging Face alternative
    HF_API_KEY: str = ""
    HF_BASE_URL: str = "https://api-inference.huggingface.co/v1"
    HF_MODEL: str = "Qwen/Qwen2.5-72B-Instruct"

    # App behavior
    APP_ENV: str = "development"
    MAX_UPLOAD_MB: int = 50
    AGENT_MAX_ITERATIONS: int = 8


settings = Settings()
