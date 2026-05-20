from typing import Optional, List, Dict, Literal
from pydantic import BaseModel, Field


Namespace = Literal["molecular_function", "biological_process", "cellular_component", "unknown"]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    gpu: bool
    device: str
    model_loaded: bool
    num_labels: int
    threshold_recommended: float


class ModelInfo(BaseModel):
    num_labels: int
    model_type: str
    model_name: str
    checkpoint_path: str
    best_val_f1: Optional[float] = None
    best_epoch: Optional[int] = None
    threshold_recommended: float
    device: str
    obo_terms_loaded: int


class PredictRequest(BaseModel):
    sequence: str = Field(..., min_length=5, max_length=10000)
    threshold: float = Field(0.4555, ge=0.0, le=1.0)
    top_k: Optional[int] = Field(10, ge=1, le=200)


class Prediction(BaseModel):
    go_id: str
    score: float
    name: str
    namespace: Namespace


class PredictResponse(BaseModel):
    sequence_length: int
    truncated: bool
    threshold: float
    top_k: Optional[int]
    predictions: List[Prediction]


class LabelEntry(BaseModel):
    go_id: str
    name: str
    namespace: Namespace


class LabelsResponse(BaseModel):
    labels: List[LabelEntry]


class TrainingHistory(BaseModel):
    train_loss: List[float]
    val_loss: List[float]
    val_f1: List[float]
    val_precision: List[float]
    val_recall: List[float]


class EvaluationMetrics(BaseModel):
    metrics: Dict[str, float]
    num_samples: Optional[int] = None
    protein_ids: Optional[List[str]] = None
