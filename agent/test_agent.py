"""Tests for the LangGraph workflow, using a fake LLM (no API key, no network).

Run from the project root:  python -m pytest tests -q
"""

import pytest

import agent.nodes as nodes
from agent.graph import AgentError, run_agent
from app.models import (
    ExtractedSymptoms,
    MedicationAssessment,
    MedicationItem,
    Verdict,
)
from settings import settings

TRANSCRIPT = (
    "I have had a sore throat and a high fever for three days. "
    "I am allergic to penicillin and my head hurts a lot."
)


class FakeLLM:
    """Returns queued answers, one per structured call. An Exception is raised."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = 0
        self.schemas = []

    def with_structured_output(self, schema):
        self.schemas.append(schema)
        outer = self

        class _Structured:
            def invoke(self, messages):
                outer.calls += 1
                answer = outer.answers.pop(0)
                if isinstance(answer, Exception):
                    raise answer
                return answer

        return _Structured()


@pytest.fixture
def fake_llm(monkeypatch):
    def install(answers):
        llm = FakeLLM(answers)
        monkeypatch.setattr(nodes, "get_llm", lambda: llm)
        return llm

    monkeypatch.setattr(settings, "USE_CREW", False)
    monkeypatch.setattr(settings, "MIN_TRANSCRIPT_CHARS", 30)
    return install


def symptoms(allergies=None):
    return ExtractedSymptoms(
        symptoms=["sore throat", "fever"], duration="3 days", allergies=allergies or []
    )


def assessment(med, verdict, quote="sore throat", reasoning="because"):
    return MedicationAssessment(
        medication=med, verdict=verdict, reasoning=reasoning, evidence_quote=quote
    )


def plain(*assessments):
    return nodes._AssessmentList(assessments=list(assessments))


MEDS = [MedicationItem(name="Amoxicillin")]


def test_aligned_report(fake_llm):
    fake_llm([symptoms(), plain(assessment("Amoxicillin", Verdict.ALIGNED))])
    report = run_agent("v1", TRANSCRIPT, MEDS)
    assert report.overall == Verdict.ALIGNED
    assert report.visit_id == "v1"
    assert report.safety_flags == []
    assert report.assessments[0].evidence_quote == "sore throat"
    assert report.disclaimer == settings.DISCLAIMER


def test_any_not_aligned_makes_overall_not_aligned(fake_llm):
    meds = [MedicationItem(name="Amoxicillin"), MedicationItem(name="Ibuprofen")]
    fake_llm(
        [
            symptoms(),
            plain(
                assessment("Amoxicillin", Verdict.ALIGNED),
                assessment("Ibuprofen", Verdict.NOT_ALIGNED, quote="head hurts a lot"),
            ),
        ]
    )
    assert run_agent("v1", TRANSCRIPT, meds).overall == Verdict.NOT_ALIGNED


def test_uncertain_gives_uncertain_overall(fake_llm):
    fake_llm([symptoms(), plain(assessment("Amoxicillin", Verdict.UNCERTAIN, quote=None))])
    assert run_agent("v1", TRANSCRIPT, MEDS).overall == Verdict.UNCERTAIN


def test_allergy_flag_beats_an_aligned_verdict(fake_llm):
    fake_llm(
        [
            symptoms(allergies=["Amoxicillin"]),
            plain(assessment("Amoxicillin", Verdict.ALIGNED)),
        ]
    )
    report = run_agent("v1", TRANSCRIPT, MEDS)
    assert len(report.safety_flags) == 1
    assert "Amoxicillin" in report.safety_flags[0]
    assert report.overall == Verdict.NOT_ALIGNED


def test_invented_quote_turns_verdict_uncertain_and_is_dropped(fake_llm):
    fake_llm(
        [
            symptoms(),
            plain(assessment("Amoxicillin", Verdict.ALIGNED, quote="chest pain for a week")),
        ]
    )
    report = run_agent("v1", TRANSCRIPT, MEDS)
    item = report.assessments[0]
    assert item.verdict == Verdict.UNCERTAIN
    assert item.evidence_quote is None
    assert "no matching evidence quote" in item.reasoning
    assert report.overall == Verdict.UNCERTAIN


def test_aligned_without_any_quote_is_uncertain(fake_llm):
    fake_llm([symptoms(), plain(assessment("Amoxicillin", Verdict.ALIGNED, quote=None))])
    assert run_agent("v1", TRANSCRIPT, MEDS).assessments[0].verdict == Verdict.UNCERTAIN


def test_quote_check_ignores_case_and_punctuation(fake_llm):
    fake_llm(
        [symptoms(), plain(assessment("Amoxicillin", Verdict.ALIGNED, quote='"Sore  THROAT"'))]
    )
    assert run_agent("v1", TRANSCRIPT, MEDS).overall == Verdict.ALIGNED


def test_short_transcript_skips_the_ai(fake_llm):
    llm = fake_llm([])  # any LLM call would fail with IndexError
    report = run_agent("v1", "my head hurts", MEDS)
    assert llm.calls == 0
    assert report.overall == Verdict.UNCERTAIN
    assert len(report.assessments) == 1
    assert report.assessments[0].medication == "Amoxicillin"
    assert "too short" in report.assessments[0].reasoning


def test_missing_assessment_is_uncertain_and_extra_is_dropped(fake_llm):
    meds = [MedicationItem(name="Amoxicillin"), MedicationItem(name="Ibuprofen")]
    fake_llm(
        [
            symptoms(),
            plain(
                assessment("amoxicillin", Verdict.ALIGNED),  # name case differs: still matches
                assessment("Warfarin", Verdict.ALIGNED),  # not prescribed: dropped
            ),
        ]
    )
    report = run_agent("v1", TRANSCRIPT, meds)
    assert [a.medication for a in report.assessments] == ["Amoxicillin", "Ibuprofen"]
    assert report.assessments[0].verdict == Verdict.ALIGNED
    assert report.assessments[1].verdict == Verdict.UNCERTAIN


def test_one_retry_then_success(fake_llm):
    llm = fake_llm(
        [ValueError("bad json"), symptoms(), plain(assessment("Amoxicillin", Verdict.ALIGNED))]
    )
    assert run_agent("v1", TRANSCRIPT, MEDS).overall == Verdict.ALIGNED
    assert llm.calls == 3  # 2 for extract_symptoms (1 retry) + 1 for the review


def test_two_failures_raise_a_clear_error_without_patient_text(fake_llm):
    fake_llm([ValueError(TRANSCRIPT), ValueError(TRANSCRIPT)])
    with pytest.raises(AgentError) as error:
        run_agent("v1", TRANSCRIPT, MEDS)
    assert "extract_symptoms" in str(error.value)
    assert "penicillin" not in str(error.value)


def test_dict_output_is_validated(fake_llm):
    fake_llm(
        [
            {"symptoms": ["fever"], "allergies": []},
            {"assessments": [assessment("Amoxicillin", Verdict.ALIGNED).model_dump()]},
        ]
    )
    assert run_agent("v1", TRANSCRIPT, MEDS).overall == Verdict.ALIGNED


def test_crew_is_used_only_when_enabled(fake_llm, monkeypatch):
    llm = fake_llm([symptoms()])
    called = {}

    def fake_crew(transcript, syms, medications):
        called["yes"] = True
        return [assessment("Amoxicillin", Verdict.ALIGNED)]

    monkeypatch.setattr(nodes, "run_crew_review", fake_crew)
    monkeypatch.setattr(settings, "USE_CREW", True)
    report = run_agent("v1", TRANSCRIPT, MEDS)
    assert called == {"yes": True}
    assert llm.calls == 1  # only extract_symptoms used the LLM
    assert report.overall == Verdict.ALIGNED


def test_crew_failure_raises_agent_error(fake_llm, monkeypatch):
    fake_llm([symptoms()])

    def broken_crew(*args):
        raise RuntimeError(TRANSCRIPT)

    monkeypatch.setattr(nodes, "run_crew_review", broken_crew)
    monkeypatch.setattr(settings, "USE_CREW", True)
    with pytest.raises(AgentError) as error:
        run_agent("v1", TRANSCRIPT, MEDS)
    assert "crew_review" in str(error.value)
    assert "penicillin" not in str(error.value)


def test_empty_medication_list_is_rejected():
    with pytest.raises(ValueError):
        run_agent("v1", TRANSCRIPT, [])
