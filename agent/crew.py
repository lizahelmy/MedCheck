# crew/agents.py
from crewai import Agent, LLM
from settings import settings

crew_llm = LLM(model=settings.crewai_model, api_key=settings.llm_api_key, temperature=0)

reviewer = Agent(
    role="Clinical Reviewer",
    goal="Check if each medication matches the patient's described symptoms",
    backstory="An experienced physician who reviews prescriptions carefully.",
    llm=crew_llm,        # without this, CrewAI tries OpenAI
    verbose=True,
)