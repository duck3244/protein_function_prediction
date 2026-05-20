"""FastAPI application entrypoint.

Run from the backend/ directory:
    uvicorn api.main:app --reload --port 8000 --host 127.0.0.1
"""
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.deps import settings
from api.go_ontology import load_go_descriptions
from api.routes import predict as predict_routes
from api.routes import metrics as metrics_routes
from api.routes import model as model_routes
from api.schemas import HealthResponse

# Imported after api.deps so that backend/src is on sys.path.
from predict import ProteinFunctionPredictor  # noqa: E402


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.go_descriptions = load_go_descriptions(settings.obo_path, settings.go_desc_cache)
    app.state.predictor = ProteinFunctionPredictor(
        checkpoint_path=str(settings.model_checkpoint),
        model_type=settings.model_type,
        model_name=settings.model_name,
    )
    yield


app = FastAPI(title="Protein Function Prediction API", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(predict_routes.router, prefix="/api")
app.include_router(metrics_routes.router, prefix="/api")
app.include_router(model_routes.router, prefix="/api")


@app.get("/api/health", response_model=HealthResponse, tags=["health"])
def health() -> HealthResponse:
    predictor = app.state.predictor
    return HealthResponse(
        status="ok",
        gpu=torch.cuda.is_available(),
        device=str(predictor.device),
        model_loaded=True,
        num_labels=predictor.num_labels,
        threshold_recommended=settings.threshold_recommended,
    )
