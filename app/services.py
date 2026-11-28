"""
The logic behind the endpoints.

routes.py stays thin and calls the functions in this file.
This file talks to stt/ (audio -> text) and agent/ (the prescription check).
It knows nothing about HTTP: it raises the plain errors defined below,
and main.py turns them into HTTP responses.

Visits are kept in a plain dictionary (no database). They are lost when the
server restarts, which is fine for this project.
"""
import logging
from uuid import uuid4

from agent.graph import run_agent
from app.models import AlignmentReport, PrescriptionRequest
from stt.transcriber import transcribe

logger = logging.getLogger(__name__)

# visit_id -> transcript text
_visits: dict[str, str] = {}


# Errors (main.py maps each one to an HTTP status code)
class VisitNotFoundError(Exception):
    """The visit_id does not exist."""


class InvalidAudioError(Exception):
    """The audio file is empty, too big or has an unsupported type."""


class TranscriptionError(Exception):
    """The speech-to-text step failed."""


class AgentError(Exception):
    """The agent failed while checking the prescription."""



# Visits
def _new_visit_id() -> str:
    return uuid4().hex[:12]


def save_visit(audio_bytes: bytes, filename: str) -> str:
    """Convert the audio to text, store the transcript, return the visit_id."""
    if not audio_bytes:
        raise InvalidAudioError("The audio file is empty.")

    try:
        transcript = transcribe(audio_bytes, filename)
    except ValueError as exc:  # transcribe() raises ValueError for a bad file type or size
        raise InvalidAudioError(str(exc)) from exc
    except Exception as exc:
        # Log only the error type: never log transcripts or patient data.
        logger.error("Transcription failed: %s", type(exc).__name__)
        raise TranscriptionError("Speech-to-text failed. Please try again.") from exc

    if not transcript.strip():
        raise InvalidAudioError("No speech was detected in the audio.")

    return save_text_visit(transcript)


def save_text_visit(transcript: str) -> str:
    """Store a typed transcript (testing / demo fallback) and return the visit_id."""
    visit_id = _new_visit_id()
    _visits[visit_id] = transcript.strip()
    return visit_id


def get_transcript(visit_id: str) -> str:
    try:
        return _visits[visit_id]
    except KeyError:
        raise VisitNotFoundError(f"Visit '{visit_id}' was not found.") from None


# Prescription check
def check_prescription(request: PrescriptionRequest) -> AlignmentReport:
    """Find the visit transcript, run the agent, return the report."""
    transcript = get_transcript(request.visit_id)

    try:
        return run_agent(request.visit_id, transcript, request.medications)
    except Exception as exc:
        # Log only the visit id and the error type: never log transcripts or prescriptions.
        logger.error("Agent failed for visit %s: %s", request.visit_id, type(exc).__name__)
        raise AgentError("The agent could not check this prescription.") from exc