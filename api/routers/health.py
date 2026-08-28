import json

from fastapi import APIRouter, HTTPException

from api.schemas import HealthResponse, MetricsResponse
from nids.config import MODEL_ARTIFACT_PATHS
from nids.predict import get_predictor

router = APIRouter(tags=["monitoring"])


@router.get("/health", response_model=HealthResponse)
def health():
    try:
        predictor = get_predictor()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return HealthResponse(
        status="ok",
        champion_model=predictor.registry["champion_binary_model"],
        trained_on=predictor.registry["trained_on"],
        n_features=len(predictor.feature_names),
    )


@router.get("/metrics", response_model=MetricsResponse)
def metrics():
    if not MODEL_ARTIFACT_PATHS["metrics"].exists():
        raise HTTPException(status_code=503, detail="Model metrics not found — run training first.")
    with open(MODEL_ARTIFACT_PATHS["metrics"]) as f:
        data = json.load(f)
    return data
