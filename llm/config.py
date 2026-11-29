from dataclasses import dataclass

from settings import settings

PROVIDER_BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://localhost:11434/v1",
}


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    model: str
    api_key: str
    temperature: float

    @property
    def base_url(self) -> str:
        return PROVIDER_BASE_URLS[self.provider]

    @property
    def crewai_model(self) -> str:
        # CrewAI/LiteLLM wants a provider prefix, e.g. "groq/llama-3.3-70b-versatile"
        return f"{self.provider}/{self.model}"


config = LLMConfig(
    provider=settings.llm_provider,
    model=settings.llm_model,
    api_key=settings.llm_api_key,
    temperature=settings.llm_temperature,
)