"""
The ears of MedCheck: audio bytes in, text out.

Only this file knows which speech model is used (Groq Whisper). To change
the speech model, change this file and nothing else.

Errors:
  - ValueError    : the file is empty, too big, or has an unsupported type.
                    services.py turns it into a 400 error.
  - anything else : Groq failed (missing key, network, rate limit...).
                    services.py turns it into a 502 error.

Privacy: the transcript is never printed or logged, and the original file
name (which may contain a patient's name) is never sent to Groq.
"""
from functools import lru_cache
from pathlib import PurePath

from groq import Groq

from settings import ALLOWED_AUDIO_EXTENSIONS, MAX_AUDIO_MB, settings

_MAX_AUDIO_BYTES = MAX_AUDIO_MB * 1024 * 1024
_REQUEST_TIMEOUT_SECONDS = 120


@lru_cache
def _client() -> Groq:
    api_key = settings.stt_api_key
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set in .env (needed for speech-to-text).")
    return Groq(api_key=api_key, timeout=_REQUEST_TIMEOUT_SECONDS, max_retries=2)


def _check_audio(audio_bytes: bytes, filename: str) -> str:
    """Validate the file and return its extension (for example '.mp3')."""
    if not audio_bytes:
        raise ValueError("The audio file is empty.")

    extension = PurePath(filename or "").suffix.lower()
    if extension not in ALLOWED_AUDIO_EXTENSIONS:
        allowed = ", ".join(sorted(ext.lstrip(".") for ext in ALLOWED_AUDIO_EXTENSIONS))
        raise ValueError(f"Unsupported audio type '{extension or 'none'}'. Allowed: {allowed}.")

    if len(audio_bytes) > _MAX_AUDIO_BYTES:
        size_mb = len(audio_bytes) / (1024 * 1024)
        raise ValueError(f"The audio file is {size_mb:.1f} MB. The limit is {MAX_AUDIO_MB} MB.")

    return extension


def transcribe(audio_bytes: bytes, filename: str) -> str:
    """Convert a recorded visit to text with Groq Whisper."""
    extension = _check_audio(audio_bytes, filename)

    options = {
        "model": settings.stt_model,
        "response_format": "json",
        "temperature": 0.0,
    }
    if settings.stt_language:
        options["language"] = settings.stt_language
    if settings.stt_prompt:
        options["prompt"] = settings.stt_prompt

    # Send a neutral name: Groq only needs the extension to know the format.
    result = _client().audio.transcriptions.create(
        file=(f"visit{extension}", audio_bytes),
        **options,
    )
    return (result.text or "").strip()
