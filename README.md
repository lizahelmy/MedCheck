# MedCheck

Backend and AI agent that checks whether the medications a doctor prescribed are **consistent with what the patient described during the visit**, and returns a short alignment report.

> **Decision support only.** MedCheck never blocks or edits a prescription. The doctor always makes the final decision. Every report carries a disclaimer saying so.

Built as a one-day university project by a 5-person team. There is no frontend.

---

## How it works

Two inputs, one output.

| | |
|---|---|
| **Visit record** | The patient describes their case. Audio is converted to text by speech-to-text (Whisper on Groq), or a typed transcript is sent directly. |
| **Prescription** | Written by the doctor, sent to `POST /prescription`. |
| **Output** | An `AlignmentReport`: per medication a verdict (`aligned`, `not_aligned`, `uncertain`), reasoning, an exact evidence quote from the transcript, plus safety flags and a disclaimer. |

### API flow

1. `POST /visits` (audio file) → STT → transcript saved → returns `visit_id`
2. `POST /prescription` (`visit_id` + medications) → agent checks → returns the report in the same response

No job queue, no background tasks, no status endpoint. The check takes a few seconds.

### Agent pipeline (LangGraph)

```
extract_symptoms  ->  crew_review  ->  build_report
```

- **extract_symptoms**: one LLM call, structured output (`ExtractedSymptoms`). Uses only what is in the transcript.
- **crew_review**: CrewAI team (Clinical Reviewer + Safety Auditor). If `USE_CREW=false`, one plain LLM call is used instead.
- **build_report**: plain Python. Allergy check, evidence-quote check, overall verdict, disclaimer.
- If the transcript is shorter than `MIN_TRANSCRIPT_CHARS`, the AI is skipped and an `uncertain` report is returned.

### Verdict rules

- `uncertain` is a legal answer. The model is never forced to guess.
- Every evidence quote must appear **exactly** in the transcript, checked by code. If not, that verdict becomes `uncertain`.
- A prescribed drug matching a reported allergy adds a safety flag (simple string comparison, not an LLM question).
- **Overall:** any `not_aligned` or any safety flag → `not_aligned`; otherwise any `uncertain` → `uncertain`; otherwise `aligned`.

---

## Architecture

```
MedCheck/
  settings.py              keys and constants (reads .env)
  .env                     API keys (never committed)
  requirements.txt         pinned versions
  app/
    main.py                creates the FastAPI app, maps errors to HTTP codes
    routes.py              the endpoints (HTTP only, thin)
    models.py              all Pydantic models (shared contract)
    services.py            logic behind the endpoints + in-memory visit storage
  stt/
    transcriber.py         transcribe(audio) -> text
  llm/
    config.py              provider table and model choice
    client.py              get_llm(): returns the chat model
  agent/
    state.py               data flowing through the graph
    prompts.py             all prompt texts
    nodes.py               graph steps
    graph.py               LangGraph wiring, exposes run_agent()
    crew.py                the CrewAI team
```

**Dependency rule:** `app` → `stt`, `agent`; `agent` → `llm`; `stt` and `llm` → `settings`. Nothing calls upward. `app/models.py` is the one shared exception: everyone may import it, and it imports nobody.

---

## Getting started

### Requirements

- Python 3.11+
- A [Groq](https://console.groq.com) API key (or OpenRouter, or a local Ollama)

### Install

```bash
git clone <repo-url>
cd MedCheck
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Configure

Copy the example file and fill in your own key. **Never commit `.env`.**

```bash
cp .env.example .env             # Windows: copy .env.example .env
```

| Variable | Description | Example |
|---|---|---|
| `LLM_PROVIDER` | `groq`, `openrouter` or `ollama` | `groq` |
| `LLM_MODEL` | Model name for the chosen provider | `llama-3.3-70b-versatile` |
| `LLM_TEMPERATURE` | Sampling temperature | `0` |
| `GROQ_API_KEY` | Groq key | `gsk_...` |
| `OPENROUTER_API_KEY` | OpenRouter key (only if used) | `sk-...` |
| `STT_MODEL` | Speech-to-text model | `whisper-large-v3` |
| `STT_LANGUAGE` | `en`, `ar`, or empty for auto-detect | `en` |
| `USE_CREW` | `true` runs the CrewAI team, `false` uses one plain LLM call | `true` |
| `DEBUG` | Debug mode | `false` |

To switch provider (for example if Groq rate-limits you), change only `LLM_PROVIDER` and `LLM_MODEL` in `.env`. No code change is needed.

### Run

```bash
uvicorn app.main:app --reload
```

Open Swagger at <http://localhost:8000/docs>.

---

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `POST` | `/visits` | Upload visit audio (multipart, field `audio`). Returns `visit_id` and transcript. |
| `POST` | `/visits/text` | Send a typed transcript. For testing and as a demo fallback if STT fails. |
| `POST` | `/prescription` | Check a prescription against a saved visit. Returns the `AlignmentReport`. |

### Example

```bash
# 1. Save a typed visit
curl -X POST http://localhost:8000/visits/text \
  -H "Content-Type: application/json" \
  -d '{"transcript": "I have had a headache and fever for two days."}'
# -> {"visit_id": "a1b2c3d4e5f6", "transcript": "..."}

# 2. Check the prescription
curl -X POST http://localhost:8000/prescription \
  -H "Content-Type: application/json" \
  -d '{
        "visit_id": "a1b2c3d4e5f6",
        "medications": [
          {"name": "Paracetamol", "dose": "500 mg", "frequency": "every 6 hours"}
        ]
      }'
```

### Response

```json
{
  "visit_id": "a1b2c3d4e5f6",
  "assessments": [
    {
      "medication": "Paracetamol",
      "verdict": "aligned",
      "reasoning": "Paracetamol is appropriate for headache and fever.",
      "evidence_quote": "headache and fever for two days"
    }
  ],
  "safety_flags": [],
  "overall": "aligned",
  "disclaimer": "Decision support only. The doctor makes the final decision."
}
```

---

## Test cases

All data is **invented**. No real patient data is ever used in tests or demos.

| # | Scenario | Transcript (summary) | Medications | Expected | Result |
|---|---|---|---|---|---|
| 1 | Clearly aligned | Headache and fever for two days | Paracetamol 500 mg | `aligned` | _TBD_ |
| 2 | Clearly aligned | Sore throat, painful swallowing, fever | Amoxicillin 500 mg | `aligned` | _TBD_ |
| 3 | Wrong drug | Patient describes a skin rash only | Omeprazole 20 mg | `not_aligned` | _TBD_ |
| 4 | Wrong drug | Patient describes a dry cough | Metformin 500 mg | `not_aligned` | _TBD_ |
| 5 | Allergy conflict | Sore throat; says "I am allergic to penicillin" | Amoxicillin 500 mg | `not_aligned` + safety flag | _TBD_ |
| 6 | Vague transcript | "I don't feel well" | Paracetamol 500 mg | `uncertain` | _TBD_ |
| 7 | Too short | "Hello" | Any | `uncertain` (AI skipped) | _TBD_ |
| 8 | Several medications | Cough, fever and stomach pain | Paracetamol + one unrelated drug | Mixed per drug, overall `not_aligned` | _TBD_ |
| 9 | Arabic | Patient describes stomach pain and heartburn in Egyptian Arabic | Omeprazole 20 mg | `aligned` | _TBD_ |
| 10 | Mixed Arabic and English | Arabic description of headache, drug names in English | Ibuprofen 400 mg | `aligned` | _TBD_ |

Fill in the **Result** column after running each case through the real pipeline, and note any failure and its owner.

### Error-case checks

- Unknown `visit_id`
- Empty medication list
- Wrong file type
- Empty audio file

### Demo cases

1. One `aligned`
2. One `not_aligned`
3. One `uncertain`

---

## Medical safety rules

1. The report is decision support. Every report carries the disclaimer. Nothing in the API blocks a prescription.
2. `uncertain` is always allowed. Never force a guess.
3. Evidence quotes are required for `aligned` and `not_aligned`, and verified by code.
4. Exact checks (such as allergies) use plain code, not the LLM.
5. No patient data in logs. Transcripts, names and prescriptions are never printed.
6. Fake data only. Audio and text sent to Groq or OpenRouter leave our servers, so privacy, consent and hosting must be discussed with the doctor before any real patient data is used.

---

## Fallbacks

| Problem | Fix |
|---|---|
| CrewAI slow or unstable | Set `USE_CREW=false` |
| STT quality is poor (accents, noise, drug names) | Use `POST /visits/text` with a typed transcript |
| Groq rate limit or outage | Set `LLM_PROVIDER=openrouter` in `.env` |
| Model returns invalid output | Retried once in the node, then a clear error is raised |

---

## Tech stack

Python · FastAPI · Pydantic · LangGraph · CrewAI · Groq (Whisper + LLM) · OpenRouter / Ollama (optional)
