"""
All Pydantic models of MedCheck.

This file is the shared contract between every part of the project:
app/ (requests and responses), stt/ and agent/ all import from here.
It must not import anything else from the project.
"""
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class Verdict(str, Enum):
    ALIGNED = "aligned"
    NOT_ALIGNED = "not_aligned"
    UNCERTAIN = "uncertain"


# Requests (what the API receives)
class MedicationItem(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(min_length=1, description="Medication name, as the doctor wrote it")
    dose: str | None = Field(default=None, description="For example: 500 mg")
    frequency: str | None = Field(default=None, description="For example: every 8 hours")


class PrescriptionRequest(BaseModel):
    visit_id: str = Field(description="The id returned by POST /visits")
    medications: list[MedicationItem] = Field(min_length=1)

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "visit_id": "a1b2c3d4e5f6",
                    "medications": [
                        {"name": "Paracetamol", "dose": "500 mg", "frequency": "every 6 hours"},
                        {"name": "Amoxicillin", "dose": "500 mg", "frequency": "three times a day"},
                    ],
                }
            ]
        }
    )


class TextVisitRequest(BaseModel):
    """Typed transcript: used for testing, and as a demo fallback if STT fails."""

    model_config = ConfigDict(str_strip_whitespace=True)

    transcript: str = Field(min_length=1, description="What the patient said, as text")


# Responses (what the API returns)
class VisitResponse(BaseModel):
    visit_id: str
    transcript: str


class MedicationAssessment(BaseModel):
    medication: str
    verdict: Verdict
    reasoning: str
    evidence_quote: str | None = Field(
        default=None,
        description="Exact words from the transcript that support the verdict",
    )


class AlignmentReport(BaseModel):
    visit_id: str
    assessments: list[MedicationAssessment]
    safety_flags: list[str] = []
    overall: Verdict
    disclaimer: str


# Internal (used inside the agent, not returned by the API)
class ExtractedSymptoms(BaseModel):
    symptoms: list[str]
    duration: str | None = None
    allergies: list[str] = []
    current_medications: list[str] = []