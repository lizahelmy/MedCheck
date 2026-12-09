"""
Creates the FastAPI app, plugs in the routes, and turns the errors raised
in services.py into HTTP responses.

Run from the project root:   uvicorn app.main:app --reload
Then open:                   http://localhost:8000/docs
"""
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app import services
from app.routes import router
from settings import settings
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles


app = FastAPI(
    title=settings.app_name,
    description=(
        "Checks whether the medications a doctor prescribed match what the patient "
        "described during the visit. Decision support only: the doctor makes the final decision."
    ),
)
app.include_router(router)


def _error_handler(status_code: int):
    async def handler(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=status_code, content={"detail": str(exc)})

    return handler

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)
app.add_exception_handler(services.VisitNotFoundError, _error_handler(404))
app.add_exception_handler(services.InvalidAudioError, _error_handler(400))
app.add_exception_handler(services.TranscriptionError, _error_handler(502))
app.add_exception_handler(services.AgentError, _error_handler(500))

app.mount("/ui", StaticFiles(directory="app/static", html=True), name="ui")