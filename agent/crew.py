"""
The CrewAI team: a Clinical Reviewer and a SafetyAuditor give a second opinion
on every prescribed medication.

This is the only file that knows CrewAI. It lives inside the crew_review node.
It knows nothing about HTTP. The model comes from llm/config.py (never created
anywhere else), and keys come from settings through that config.

Public function (signature is part of the team contract, do not change it):
    run_crew_review(transcript, symptoms, medications) -> list[MedicationAssessment]
"""
import json
import os

from crewai import Agent, Crew, LLM, Process, Task
from pydantic import BaseModel

from app.models import (
    ExtractedSymptoms,
    MedicationAssessment,
    MedicationItem,
    Verdict,
)
from llm.config import config

_KEY_ENV = {"groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY"}

class CrewAssessments(BaseModel):
    """Wrapper so the final task can return a list as one Pydantic output."""

    assessments: list[MedicationAssessment]


# Agent and task texts (live here, not in prompts.py)

REVIEWER_ROLE = "Clinical Reviewer"
REVIEWER_GOAL = (
    "Decide, for each prescribed medication, whether it matches the complaint "
    "the patient described during the visit."
)
REVIEWER_BACKSTORY = (
    "An experienced physician who reviews prescriptions carefully. You only "
    "trust what is written in the transcript and you say 'uncertain' when "
    "the transcript does not give enough information."
)

SAFETY_ROLE = "Safety Auditor"
SAFETY_GOAL = (
    "Find safety problems in the prescription: allergies, medications the "
    "patient already takes, contraindications and dangerous interactions."
)
SAFETY_BACKSTORY = (
    "A clinical pharmacist focused on patient safety. You never invent "
    "allergies or conditions: you only use what the patient said."
)

# {transcript}, {symptoms} and {medications} are filled by crew.kickoff(inputs=...).
REVIEW_TASK_DESCRIPTION = """\
Check each prescribed medication against what the patient said.

Transcript (English):
\"\"\"
{transcript}
\"\"\"

Extracted summary (JSON): {symptoms}

Prescribed medications (JSON): {medications}

For EACH medication give:
- verdict: aligned, not_aligned or uncertain
- reasoning: one or two short sentences, in English
- evidence_quote: words copied EXACTLY from the transcript, in the original language

Rules:
- Use only the transcript. Never assume symptoms the patient did not mention.
- uncertain is always a valid answer. Never guess.
- aligned and not_aligned REQUIRE an exact quote (no translation, no '...', no paraphrase). \
If you cannot find an exact quote, the verdict is uncertain.
"""
REVIEW_TASK_EXPECTED = "One assessment per prescribed medication, with verdict, reasoning and exact quote."

SAFETY_TASK_DESCRIPTION = """\
Take the Clinical Reviewer's assessments and audit them for safety, using the same \
transcript and medications.

Transcript:
\"\"\"
{transcript}
\"\"\"

Extracted summary (JSON): {symptoms}

Prescribed medications (JSON): {medications}

Look for: a reported allergy to a prescribed drug or to its drug family, medications \
the patient already takes that interact badly with a prescribed one, and \
contraindications the patient described.

Then produce the FINAL list, with exactly one assessment per prescribed medication, \
using the medication name as the doctor wrote it:
- If you find a safety problem, set that medication's verdict to not_aligned, explain \
the problem in the reasoning, and quote the exact transcript words that show it.
- Otherwise keep the Clinical Reviewer's verdict, reasoning and quote.
- Never invent allergies or conditions. Use only what the patient said.
- uncertain is always allowed. aligned and not_aligned need an exact transcript quote; \
without one, the verdict is uncertain.
- Write the reasoning in English. Keep quotes in the original language, unchanged.
"""
SAFETY_TASK_EXPECTED = "The final list of assessments, one per prescribed medication."


# Building the crew
def _build_llm() -> LLM:
    # Some CrewAI internals look for the key in the environment, so we expose it there.
    # The key still comes from settings through llm/config.py, so .env is read in one place only.
    env_name = _KEY_ENV.get(config.provider)
    if env_name:
        os.environ[env_name] = config.api_key

    return LLM(
        model=config.crewai_model,
        api_key=config.api_key,
        base_url=config.base_url,
        temperature=0,
    )
def _build_crew() -> Crew:
    llm = _build_llm()

    reviewer = Agent(
        role=REVIEWER_ROLE,
        goal=REVIEWER_GOAL,
        backstory=REVIEWER_BACKSTORY,
        llm=llm,
        allow_delegation=False,
        verbose=False,  # verbose would print the transcript to the console
    )
    auditor = Agent(
        role=SAFETY_ROLE,
        goal=SAFETY_GOAL,
        backstory=SAFETY_BACKSTORY,
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )

    review_task = Task(
        description=REVIEW_TASK_DESCRIPTION,
        expected_output=REVIEW_TASK_EXPECTED,
        agent=reviewer,
    )
    safety_task = Task(
        description=SAFETY_TASK_DESCRIPTION,
        expected_output=SAFETY_TASK_EXPECTED,
        agent=auditor,
        context=[review_task],
        output_pydantic=CrewAssessments,  # Pydantic output on the final task
    )

    return Crew(
        agents=[reviewer, auditor],
        tasks=[review_task, safety_task],
        process=Process.sequential,
        memory=False,  # CrewAI memory stays off
        verbose=False,
    )


# Public function
def _complete(
    assessments: list[MedicationAssessment],
    medications: list[MedicationItem],
) -> list[MedicationAssessment]:
    """Return exactly one assessment per prescribed medication, in prescription order.

    If the crew skipped a medication, we do not invent a verdict: we mark it uncertain.
    """
    by_name = {a.medication.strip().lower(): a for a in assessments}
    result: list[MedicationAssessment] = []
    for med in medications:
        found = by_name.get(med.name.strip().lower())
        if found is None:
            found = MedicationAssessment(
                medication=med.name,
                verdict=Verdict.UNCERTAIN,
                reasoning="The review did not return an assessment for this medication.",
                evidence_quote=None,
            )
        result.append(found)
    return result


def run_crew_review(
    transcript: str,
    symptoms: ExtractedSymptoms,
    medications: list[MedicationItem],
) -> list[MedicationAssessment]:
    """Run the two-agent review. Retries once, then raises: never returns a made-up result."""
    inputs = {
        "transcript": transcript,
        "symptoms": symptoms.model_dump_json(),
        "medications": json.dumps([m.model_dump() for m in medications], ensure_ascii=False),
    }

    last_error = "no structured output"
    for _ in range(2):  # first try + one retry
        try:
            output = _build_crew().kickoff(inputs=inputs)
            parsed = output.pydantic
            if parsed is not None:
                return _complete(parsed.assessments, medications)
        except Exception as exc:
            # Keep only the error type: never put transcripts or prescriptions in messages.
            last_error = type(exc).__name__

    raise RuntimeError(f"Crew review failed ({last_error}).")



# Never send prompts or transcripts to CrewAI's servers, and never wait for a prompt.
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")