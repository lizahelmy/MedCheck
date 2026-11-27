"""
Central place for secrets (from .env) and constants.
Import `settings` anywhere:  from settings import settings
"""
from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# ---------- Constants (not secret, don't need .env) ----------
PROVIDER_BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://localhost:11434/v1",
}

MAX_AUDIO_MB = 25                 # Groq Whisper upload limit
ALLOWED_AUDIO_TYPES = {"audio/mpeg", "audio/wav", "audio/x-wav", "audio/mp4", "audio/webm", "audio/ogg"}
LOW_CONFIDENCE_THRESHOLD = 0.6    # below this -> verdict becomes "uncertain"
MIN_TRANSCRIPT_CHARS = 20         # too short = not enough info to judge
DISCLAIMER = "Decision support only. The doctor makes the final decision."


# ---------- Settings (loaded from .env) ----------
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # app
    app_name: str = "Prescription Alignment API"
    debug: bool = False

    # llm
    llm_provider: Literal["groq", "openrouter", "ollama"] = "groq"
    llm_model: str = "llama-3.3-70b-versatile"
    llm_temperature: float = 0.0

    # keys (SecretStr hides the value when printed or logged)
    groq_api_key: SecretStr = SecretStr("")
    openrouter_api_key: SecretStr = SecretStr("")

    # stt
    stt_model: str = "whisper-large-v3"
    stt_language: str | None = None   # "ar" for Arabic, None = auto-detect

    # ----- derived values -----
    @property
    def llm_base_url(self) -> str:
        return PROVIDER_BASE_URLS[self.llm_provider]

    @property
    def llm_api_key(self) -> str:
        if self.llm_provider == "groq":
            return self.groq_api_key.get_secret_value()
        if self.llm_provider == "openrouter":
            return self.openrouter_api_key.get_secret_value()
        return "ollama"  # Ollama ignores the key but the client needs a non-empty string

    @property
    def crewai_model(self) -> str:
        """CrewAI/LiteLLM wants a provider prefix, e.g. 'groq/llama-3.3-70b-versatile'."""
        return f"{self.llm_provider}/{self.llm_model}"


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
