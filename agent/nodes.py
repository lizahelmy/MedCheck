"""The steps of the MedCheck workflow: one function per graph node.

Each node reads the state and returns a dict with the keys it updates.

    extract_symptoms -> fills state["symptoms"]     (one LLM call)
    crew_review      -> fills state["assessments"]  (CrewAI, or one plain LLM call)
    build_report     -> fills state["report"]       (plain Python, no LLM)

Dependency rule: this file imports from llm/, settings, agent/ and the shared
models in app/models.py. It never imports from app/routes.py or app/services.py.

Medical safety rules enforced here (section 10 of the plan):
  - "uncertain" is always a legal answer; the model is never forced to guess.
  - Evidence quotes are checked BY CODE against the transcript.
  - The allergy match is a plain string comparison, not a question to the LLM.
  - Failures raise a clear AgentError. A made-up result is never returned.
  - Nothing patient-related is printed or logged, and error messages never
    contain transcript text.
"""

import json
import re

from pydantic import BaseModel

import unicodedata

from app.models import MedicationAssessment, MedicationItem, Verdict

from agent.crew import run_crew_review
from agent.prompts import EXTRACT_SYMPTOMS_PROMPT, JUDGING_PROMPT
from agent.state import AgentState
from app.models import (
    AlignmentReport,
    ExtractedSymptoms,
    MedicationAssessment,
    MedicationItem,
    Verdict,
)
from llm.client import get_llm
from settings import settings

# One call plus one retry when a model returns invalid output.
MAX_ATTEMPTS = 2
# Shortest evidence quote (letters and digits) that counts as real evidence.
MIN_QUOTE_CHARS = 6


class AgentError(RuntimeError):
    """The agent could not produce a trustworthy result.

    The message names the failed step and the error type only. It never
    contains transcript text, because patient data must not reach the logs.
    """


class _AssessmentList(BaseModel):
    """Wrapper so one structured-output call can return a list of assessments."""

    assessments: list[MedicationAssessment]


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------



def _ask_structured(schema: type[BaseModel], system_prompt: str, user_text: str, step: str):
    """Call the LLM with structured output, retrying once on any failure."""

    structured_llm = get_llm().with_structured_output(schema)
    last_error_name = "unknown error"
    for _ in range(MAX_ATTEMPTS):
        try:
            result = structured_llm.invoke([("system", system_prompt), ("human", user_text)])
            return result if isinstance(result, schema) else schema.model_validate(result)
        except Exception as error:  # noqa: BLE001 - any failure gets one retry
            last_error_name = type(error).__name__
    # "from None": the original error text can contain the transcript.
    raise AgentError(
        f"{step} failed after {MAX_ATTEMPTS} attempts ({last_error_name})."
    ) from None


def _uncertain(medication: str, reasoning: str) -> MedicationAssessment:
    return MedicationAssessment(
        medication=medication,
        verdict=Verdict.UNCERTAIN,
        reasoning=reasoning,
        evidence_quote=None,
    )


def _plain_review(
    transcript: str, symptoms: ExtractedSymptoms, medications: list[MedicationItem]
) -> list[MedicationAssessment]:
    """The no-crew path: one plain LLM call using the judging prompt."""

    prompt = JUDGING_PROMPT.format(
        transcript=transcript,
        symptoms=symptoms.model_dump_json(),
        medications=json.dumps([m.model_dump() for m in medications], ensure_ascii=False),
    )
    return _ask_structured(
        _AssessmentList,
        prompt,
        "Review each prescribed medication as instructed.",
        "crew_review",
    ).assessments

def _match_to_prescription(
    returned: list[MedicationAssessment], medications: list[MedicationItem]
) -> list[MedicationAssessment]:
    """Return exactly one assessment per prescribed drug, in prescription order.

    - A drug the reviewer skipped gets an honest "uncertain" placeholder.
    - An assessment for a drug that was not prescribed is dropped.
    - The report always uses the doctor's spelling of the drug name.
    """

    by_name: dict[str, MedicationAssessment] = {}
    for assessment in returned:
        by_name.setdefault(_loose(assessment.medication), assessment)

    result = []
    for medication in medications:
        found = by_name.get(_loose(medication.name))
        if found is None:
            result.append(
                _uncertain(medication.name, "The review returned no assessment for this medication.")
            )
        else:
            result.append(found.model_copy(update={"medication": medication.name}))
    return result


def _names_match(drug: str, allergy: str) -> bool:
    """Plain string comparison between a drug name and a reported allergy.

    Limitation (by design): it cannot know that amoxicillin is a penicillin.
    A drug-class conflict has to be caught by the Safety Auditor and the doctor.
    """

    drug, allergy = _loose(drug), _loose(allergy)
    if len(drug) < 3 or len(allergy) < 3:
        return False
    return drug == allergy or drug in allergy or allergy in drug


def _allergy_flags(medications: list[MedicationItem], allergies: list[str]) -> list[str]:
    flags: list[str] = []
    for medication in medications:
        for allergy in allergies:
            if _names_match(medication.name, allergy):
                flags.append(
                    f"Possible allergy conflict: the patient reported an allergy to "
                    f"'{allergy}' and '{medication.name}' was prescribed."
                )
    return flags




def _overall_verdict(assessments: list[MedicationAssessment], flags: list[str]) -> Verdict:
    """Any not_aligned or safety flag -> not_aligned; else any uncertain -> uncertain."""

    if not assessments:
        return Verdict.UNCERTAIN
    if flags or any(a.verdict == Verdict.NOT_ALIGNED for a in assessments):
        return Verdict.NOT_ALIGNED
    if any(a.verdict == Verdict.UNCERTAIN for a in assessments):
        return Verdict.UNCERTAIN
    return Verdict.ALIGNED


# --------------------------------------------------------------------------
# The three graph nodes
# --------------------------------------------------------------------------


def extract_symptoms(state: AgentState) -> dict:
    """One LLM call: turn the transcript into ExtractedSymptoms."""

    prompt = EXTRACT_SYMPTOMS_PROMPT.format(transcript=state["transcript"])
    symptoms = _ask_structured(
        ExtractedSymptoms,
        prompt,
        "Extract the information from the transcript above.",
        "extract_symptoms",
    )
    return {"symptoms": symptoms}

def crew_review(state: AgentState) -> dict:
    """Judge each prescribed drug against the symptoms.

    USE_CREW true  -> the CrewAI team (Clinical Reviewer + Safety Auditor).
    USE_CREW false -> one plain LLM call with the judging prompt (the safe fallback).
    """

    transcript, symptoms, medications = state["transcript"], state["symptoms"], state["medications"]

    if settings.USE_CREW:
        try:
            returned = run_crew_review(transcript, symptoms, medications)
        except Exception as error:  # noqa: BLE001
            raise AgentError(f"crew_review failed ({type(error).__name__}).") from None
    else:
        returned = _plain_review(transcript, symptoms, medications)

    return {"assessments": _match_to_prescription(returned, medications)}


def build_report(state: AgentState) -> dict:
    """Plain Python: run the safety checks and assemble the final report.

    If "assessments" is missing, the AI steps were skipped (transcript too
    short) and every medication is reported as uncertain.
    """

    transcript = state["transcript"]
    medications = state["medications"]
    assessments = state.get("assessments")

    if assessments is None:
        assessments = [
            _uncertain(m.name, "The visit transcript is too short to check this medication.")
            for m in medications
        ]
        flags: list[str] = []
    else:
        assessments = [_check_evidence(a, transcript) for a in assessments]
        symptoms = state.get("symptoms")
        flags = _allergy_flags(medications, symptoms.allergies if symptoms else [])

    report = AlignmentReport(
        visit_id=state["visit_id"],
        assessments=assessments,
        safety_flags=flags,
        overall=_overall_verdict(assessments, flags),
        disclaimer=settings.DISCLAIMER,
    )
    return {"report": report}
"""
Drop-in replacement for the helper functions used by build_report
(in agent/nodes.py). Replace your current versions of:
    MIN_QUOTE_CHARS, _loose, _check_evidence, _allergy_flags
Keep your existing _uncertain, _overall_verdict and build_report.

Imports needed at the top of the file:
    import re
    import unicodedata
    from settings import DISCLAIMER          # module constant, not settings.DISCLAIMER
    from app.models import MedicationAssessment, MedicationItem, Verdict

And in build_report, change:
    disclaimer=settings.DISCLAIMER   ->   disclaimer=DISCLAIMER
(only if DISCLAIMER is still a module-level constant in settings.py)
"""
import re
import unicodedata

from app.models import MedicationAssessment, MedicationItem, Verdict

# A real quote is short. 6 letters (spaces ignored) blocks one-word junk
# matches but still accepts "bad headache" or "fever".
MIN_QUOTE_CHARS = 6

_ARABIC_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_ALEF_VARIANTS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"})


def _loose(text: str) -> str:
    """Normalize text for comparison only (never shown to the doctor).

    Lowercase, unify Arabic letter forms, drop diacritics, turn punctuation
    into spaces and collapse whitespace. Applied to BOTH the quote and the
    transcript, so a quote is still only accepted if the words really exist.
    """
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = _ARABIC_DIACRITICS.sub("", text)
    text = text.translate(_ALEF_VARIANTS)
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def _check_evidence(assessment: MedicationAssessment, transcript: str) -> MedicationAssessment:
    """Make sure the evidence quote really appears in the transcript.

    - aligned / not_aligned REQUIRE a quote found in the transcript.
      If it is missing or not found, the verdict becomes uncertain.
    - A quote that is not in the transcript is never kept.
    """
    quote = (assessment.evidence_quote or "").strip()
    loose_quote = _loose(quote)
    quote_is_real = (
        len(loose_quote.replace(" ", "")) >= MIN_QUOTE_CHARS
        and loose_quote in _loose(transcript)
    )

    if quote_is_real:
        return assessment

    update: dict = {"evidence_quote": None}
    if assessment.verdict in (Verdict.ALIGNED, Verdict.NOT_ALIGNED):
        update["verdict"] = Verdict.UNCERTAIN
        update["reasoning"] = (
            f"{assessment.reasoning} [Changed to uncertain: no matching evidence quote "
            "was found in the transcript.]"
        )
    return assessment.model_copy(update=update)


# Plain-code allergy families (string comparison only, no LLM).
# Small on purpose: extend it with the doctor if needed.
_ALLERGY_FAMILIES: dict[str, set[str]] = {
    "penicillin": {"penicillin", "amoxicillin", "ampicillin", "augmentin",
                   "amoxicillin clavulanate", "piperacillin", "flucloxacillin"},
    "nsaid": {"ibuprofen", "diclofenac", "naproxen", "ketoprofen", "aspirin"},
    "sulfa": {"sulfamethoxazole", "trimethoprim sulfamethoxazole", "septrin", "bactrim"},
}


def _allergy_flags(medications: list[MedicationItem], allergies: list[str]) -> list[str]:
    """One safety flag per prescribed drug that matches a reported allergy."""
    flags: list[str] = []
    seen: set[tuple[str, str]] = set()

    for med in medications:
        med_name = _loose(med.name)
        if not med_name:
            continue
        for allergy in allergies:
            allergy_name = _loose(allergy)
            if not allergy_name:
                continue

            direct = allergy_name in med_name or med_name in allergy_name
            family = any(
                allergy_name in members or any(allergy_name == m for m in members)
                for members in _ALLERGY_FAMILIES.values()
                if any(m in med_name for m in members)
            )
            if (direct or family) and (med.name, allergy) not in seen:
                seen.add((med.name, allergy))
                flags.append(
                    f"{med.name}: the patient reported an allergy ({allergy}). "
                    "Please check before prescribing."
                )
    return flags