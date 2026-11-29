"""Connects the steps with LangGraph and exposes run_agent().

    START --(transcript long enough)--> extract_symptoms -> crew_review -> build_report -> END
      |
      +--(transcript too short)-------------------------------------------> build_report

Dependency rule: this file imports from agent/ and app/models.py only
(plus settings). Nothing here knows about HTTP.
"""

from typing import Literal

from langgraph.graph import END, START, StateGraph

from agent.nodes import AgentError, build_report, crew_review, extract_symptoms
from agent.state import AgentState
from app.models import AlignmentReport, MedicationItem
from settings import settings

__all__ = ["AgentError", "build_graph", "graph", "run_agent"]


def route_after_start(state: AgentState) -> Literal["extract_symptoms", "build_report"]:
    """Conditional edge: skip the AI when the transcript is too short."""

    if len(state["transcript"].strip()) < settings.MIN_TRANSCRIPT_CHARS:
        return "build_report"
    return "extract_symptoms"


def build_graph():
    """Create and compile the workflow graph."""

    builder = StateGraph(AgentState)

    builder.add_node("extract_symptoms", extract_symptoms)
    builder.add_node("crew_review", crew_review)
    builder.add_node("build_report", build_report)

    builder.add_conditional_edges(
        START,
        route_after_start,
        {"extract_symptoms": "extract_symptoms", "build_report": "build_report"},
    )
    builder.add_edge("extract_symptoms", "crew_review")
    builder.add_edge("crew_review", "build_report")
    builder.add_edge("build_report", END)

    return builder.compile()


graph = build_graph()


def run_agent(
    visit_id: str, transcript: str, medications: list[MedicationItem]
) -> AlignmentReport:
    """Check a prescription against a visit transcript and return the report.

    Raises AgentError (or ValueError for an empty medication list). It never
    returns a made-up result, and it never blocks or edits a prescription.
    """

    if not medications:
        raise ValueError("medications must not be empty")

    final_state = graph.invoke(
        {"visit_id": visit_id, "transcript": transcript, "medications": medications}
    )
    return final_state["report"]
