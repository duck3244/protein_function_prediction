"""Model metadata endpoints."""
from fastapi import APIRouter, Depends

from api.deps import settings, get_predictor, get_go_descriptions
from api.schemas import ModelInfo, LabelsResponse, LabelEntry

router = APIRouter(prefix="/model", tags=["model"])


@router.get("/info", response_model=ModelInfo)
def model_info(
    predictor=Depends(get_predictor),
    go_descriptions=Depends(get_go_descriptions),
) -> ModelInfo:
    return ModelInfo(
        num_labels=predictor.num_labels,
        model_type=settings.model_type,
        model_name=settings.model_name,
        checkpoint_path=str(settings.model_checkpoint),
        best_val_f1=predictor.best_f1,
        best_epoch=predictor.best_epoch,
        threshold_recommended=settings.threshold_recommended,
        device=str(predictor.device),
        obo_terms_loaded=len(go_descriptions),
    )


@router.get("/labels", response_model=LabelsResponse)
def model_labels(
    predictor=Depends(get_predictor),
    go_descriptions=Depends(get_go_descriptions),
) -> LabelsResponse:
    labels = []
    for idx in sorted(predictor.idx_to_go):
        go_id = predictor.idx_to_go[idx]
        info = go_descriptions.get(go_id, {"name": "", "namespace": "unknown"})
        labels.append(LabelEntry(go_id=go_id, name=info["name"], namespace=info["namespace"]))
    return LabelsResponse(labels=labels)
