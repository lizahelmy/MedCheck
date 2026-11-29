"""The data that flows through the LangGraph workflow.

Every graph step (node) reads this state and returns a dict with only the
keys it wants to update. LangGraph merges that dict into the state.

Dependency rule: this file may import from app/models.py (shared contract)
and from nobody else.
"""

from typing import TypedDict

from app.models import (
    AlignmentReport,
    ExtractedSymptoms,
    MedicationAssessment,
    MedicationItem,
)


class AgentState(TypedDict, total=False):
    """State passed from node to node.

    Inputs (set by run_agent): visit_id, transcript, medications.
    Filled by the nodes: symptoms, assessments, report.

    total=False because the keys are filled step by step. If the transcript
    is too short, "symptoms" and "assessments" are never set, and
    build_report uses that to know the AI steps were skipped.
    """

    visit_id: str
    transcript: str
    medications: list[MedicationItem]
    symptoms: ExtractedSymptoms
    assessments: list[MedicationAssessment]
    report: AlignmentReport
