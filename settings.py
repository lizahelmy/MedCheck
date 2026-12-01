"""
Central place for secrets (from .env) and constants.
Import `settings` anywhere:  from settings import settings

This is the only file that reads .env. Nobody else reads environment
variables directly. Provider URLs live in llm/config.py, not here.
"""
from functools import lru_cache
from typing import Literal

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# ---------- Constants ----------
# Speech-to-text (Groq Whisper)
MAX_AUDIO_MB = 25                 # Groq Whisper upload limit (free tier)
# transcribe() receives only the file name (not the MIME type), so the
# check is done on the file extension. These are the formats Groq accepts.
ALLOWED_AUDIO_EXTENSIONS = {".flac", ".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".ogg", ".wav", ".webm"}

# Agent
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
    llm_model: str = "openai/gpt-oss-120b"   # check `models.list()` on Groq: old models get removed
    llm_temperature: float = 0.0

    # keys (SecretStr hides the value when printed or logged)
    groq_api_key: SecretStr = SecretStr("")
    openrouter_api_key: SecretStr = SecretStr("")

    # stt (always Groq Whisper, whatever the LLM provider is)
    stt_model: str = "whisper-large-v3"
    stt_language: str | None = "en"   # "en", "ar", ... ; empty = auto-detect
    # A short hint that helps Whisper spell medical words. No patient data here.
    stt_prompt: str = (
        "A patient describes symptoms to a doctor. Medical terms and drug names "
        "such as paracetamol, ibuprofen, amoxicillin, metformin, omeprazole."
    )

    # agent
    USE_CREW: bool = True   # false -> one plain LLM call instead of the CrewAI team
    MIN_TRANSCRIPT_CHARS: int = MIN_TRANSCRIPT_CHARS
    DISCLAIMER: str = DISCLAIMER

    @field_validator("stt_language", mode="before")
    @classmethod
    def _empty_language_means_auto(cls, value):
        # STT_LANGUAGE= (empty) in .env means "let Whisper detect the language"
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def llm_api_key(self) -> str:
        if self.llm_provider == "groq":
            return self.groq_api_key.get_secret_value()
        if self.llm_provider == "openrouter":
            return self.openrouter_api_key.get_secret_value()
        return "ollama"  # Ollama ignores the key but the client needs a non-empty string

    @property
    def stt_api_key(self) -> str:
        """Speech-to-text always uses Groq, so it always needs the Groq key."""
        return self.groq_api_key.get_secret_value()


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
