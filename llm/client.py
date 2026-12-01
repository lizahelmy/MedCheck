from langchain_openai import ChatOpenAI
from .config import config

def get_llm(temperature: float | None = None) :
    if temperature is None:
        temperature = config.temperature
        
    return ChatOpenAI(
        model=config.model,
        base_url=config.base_url,
        api_key=config.api_key,
        temperature=temperature,
    )