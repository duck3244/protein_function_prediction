"""Sequence prediction endpoint."""
from fastapi import APIRouter, Depends, HTTPException

from api.deps import settings, get_predictor, get_go_descriptions
from api.schemas import PredictRequest, PredictResponse, Prediction

router = APIRouter(prefix="/predict", tags=["predict"])

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
AMBIGUOUS_AA = set("BJOUXZ")
VALID_AA = STANDARD_AA | AMBIGUOUS_AA


def sanitize_sequence(raw: str) -> str:
    """Uppercase and strip everything that is not a letter."""
    return "".join(c for c in raw.upper() if c.isalpha())


def validate_sequence(cleaned: str) -> None:
    if len(cleaned) < 5:
        raise HTTPException(status_code=400, detail="시퀀스가 너무 짧습니다 (최소 5자).")
    invalid = sum(1 for c in cleaned if c not in VALID_AA)
    if invalid / len(cleaned) > 0.1:
        raise HTTPException(
            status_code=400,
            detail="비표준 아미노산 문자 비율이 10%를 초과합니다.",
        )


@router.post("/sequence", response_model=PredictResponse)
def predict_sequence(
    req: PredictRequest,
    predictor=Depends(get_predictor),
    go_descriptions=Depends(get_go_descriptions),
) -> PredictResponse:
    cleaned = sanitize_sequence(req.sequence)
    validate_sequence(cleaned)

    truncated = len(cleaned) > settings.max_seq_length - 2
    raw = predictor.predict(
        cleaned,
        threshold=req.threshold,
        top_k=req.top_k,
        max_length=settings.max_seq_length,
    )

    predictions = []
    for p in raw:
        info = go_descriptions.get(p["go_id"], {"name": "", "namespace": "unknown"})
        predictions.append(
            Prediction(
                go_id=p["go_id"],
                score=p["score"],
                name=info["name"],
                namespace=info["namespace"],
            )
        )

    return PredictResponse(
        sequence_length=len(cleaned),
        truncated=truncated,
        threshold=req.threshold,
        top_k=req.top_k,
        predictions=predictions,
    )
