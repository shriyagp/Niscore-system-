from collections import Counter

from fastapi import APIRouter, HTTPException

from api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    ConnectionRecord,
    ExplainResponse,
    PredictionResponse,
)
from nids.predict import get_predictor

router = APIRouter(prefix="/v1", tags=["intrusion-detection"])


@router.post("/predict", response_model=PredictionResponse)
def predict(record: ConnectionRecord):
    try:
        predictor = get_predictor()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    result = predictor.predict_one(record.model_dump())
    return result


@router.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(request: BatchPredictRequest):
    if not request.records:
        raise HTTPException(status_code=400, detail="No records provided.")
    if len(request.records) > 5000:
        raise HTTPException(status_code=413, detail="Batch too large — max 5000 records per call.")
    try:
        predictor = get_predictor()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))

    records = [r.model_dump() for r in request.records]
    results = predictor.predict_batch(records)

    verdicts = Counter(r["prediction"] for r in results)
    families = Counter(r["attack_family"] for r in results if r["is_attack"])
    summary = {
        "total": len(results),
        "normal": verdicts.get("normal", 0),
        "anomaly": verdicts.get("anomaly", 0),
        "attack_rate": round(verdicts.get("anomaly", 0) / len(results), 4),
        "attack_family_breakdown": dict(families),
    }
    return BatchPredictResponse(results=results, summary=summary)


@router.post("/explain", response_model=ExplainResponse)
def explain(record: ConnectionRecord):
    try:
        predictor = get_predictor()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return predictor.explain_one(record.model_dump())
