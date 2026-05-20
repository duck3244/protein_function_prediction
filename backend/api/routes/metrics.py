"""Training / evaluation metrics endpoints (serve precomputed JSON)."""
import json

from fastapi import APIRouter, HTTPException

from api.deps import settings
from api.schemas import TrainingHistory, EvaluationMetrics

router = APIRouter(prefix="/metrics", tags=["metrics"])


def _read_json(path) -> dict:
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"파일을 찾을 수 없습니다: {path.name}")
    with path.open() as f:
        return json.load(f)


@router.get("/training", response_model=TrainingHistory)
def training_history() -> TrainingHistory:
    return TrainingHistory(**_read_json(settings.outputs_dir / "training_history.json"))


@router.get("/evaluation", response_model=EvaluationMetrics)
def evaluation_results() -> EvaluationMetrics:
    return EvaluationMetrics(**_read_json(settings.outputs_dir / "evaluation_results.json"))
