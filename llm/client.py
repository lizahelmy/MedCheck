from langchain_openai import ChatOpenAI
from .config import config

def get_llm(temperature: float = 0):
    return ChatOpenAI(
        model=config.model,
        base_url=config.base_url,
        api_key=config.api_key,
        temperature=temperature,
    )