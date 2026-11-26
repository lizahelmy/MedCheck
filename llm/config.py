import os
from dataclasses import dataclass

PROVIDERS = {
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://localhost:11434/v1",
}

@dataclass
class LLMConfig:
    provider: str = os.getenv("LLM_PROVIDER", "groq")
    model: str = os.getenv("LLM_MODEL", "")
    api_key: str = os.getenv("LLM_API_KEY", "")

    @property
    def base_url(self) -> str:
        return PROVIDERS[self.provider]

config = LLMConfig()