"""
NiScore NIDS API — FastAPI backend serving real-time intrusion-detection
predictions, batch scoring, and SHAP-based explanations from the models
trained by `python -m nids.train`.

Run locally:
    uvicorn api.main:app --reload --port 8000

Docs:
    http://localhost:8000/docs
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routers import health, predict
from nids.config import API_TITLE, API_VERSION
from nids.utils.logger import get_logger

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artifacts at startup rather than on the first request,
    so the first real prediction isn't slowed down by a cold model load."""
    try:
        from nids.predict import get_predictor
        get_predictor()
        log.info("Model artifacts loaded — API ready.")
    except FileNotFoundError as e:
        log.warning(f"Startup without trained models: {e}")
    yield


app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description=(
        "Real-time Network Intrusion Detection System. Classifies NSL-KDD-style "
        "connection records as normal or anomalous, identifies the attack family "
        "(DoS / Probe / R2L / U2R), flags unsupervised outliers, and explains "
        "individual predictions with SHAP."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(predict.router)


@app.get("/", tags=["monitoring"])
def root():
    return {
        "service": API_TITLE,
        "version": API_VERSION,
        "docs": "/docs",
        "endpoints": ["/health", "/metrics", "/v1/predict", "/v1/predict/batch", "/v1/explain"],
    }
