from fastapi import FastAPI

from .routes import router


app = FastAPI(
    title="Prescription Alignment API",
    description="An API for MedCheck, a medical application that provides health-related services and information.",
    version="1.0.0",
)



app.include_router(router)