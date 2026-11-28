"""
The API endpoints. HTTP only: take the request, call one function in
services.py, return the result. No AI logic and no business logic here.

Routes are plain `def` (not `async def`) on purpose: speech-to-text and the
agent are slow, blocking calls, and FastAPI runs plain `def` routes in a
thread pool so they do not freeze the server.
"""
from fastapi import APIRouter, File, UploadFile, status

from app import services
from app.models import (
    AlignmentReport,
    PrescriptionRequest,
    TextVisitRequest,
    VisitResponse,
)

router = APIRouter()


@router.get("/health", tags=["system"])
def health() -> dict:
    return {"status": "ok"}


@router.post(
    "/visits",
    response_model=VisitResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["visits"],
    summary="Upload the visit audio",
)
def create_visit(audio: UploadFile = File(..., description="The patient's recorded visit")):
    """Convert the audio to text and save it. Returns the visit_id and the transcript."""
    visit_id = services.save_visit(audio.file.read(), audio.filename or "audio")
    return VisitResponse(visit_id=visit_id, transcript=services.get_transcript(visit_id))


@router.post(
    "/visits/text",
    response_model=VisitResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["visits"],
    summary="Send a typed transcript (testing / demo fallback)",
)
def create_text_visit(body: TextVisitRequest):
    """Same as POST /visits, but with typed text instead of audio."""
    visit_id = services.save_text_visit(body.transcript)
    return VisitResponse(visit_id=visit_id, transcript=services.get_transcript(visit_id))


@router.post(
    "/prescription",
    response_model=AlignmentReport,
    tags=["prescription"],
    summary="Check a prescription against the visit",
)
def check_prescription(body: PrescriptionRequest):
    """Check whether the prescribed medications match what the patient described."""
    return services.check_prescription(body)