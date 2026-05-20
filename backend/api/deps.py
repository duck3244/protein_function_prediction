"""Shared configuration and FastAPI dependencies."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict

from fastapi import Request

BACKEND_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BACKEND_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


class Settings:
    def __init__(self) -> None:
        self.model_checkpoint = BACKEND_DIR / os.getenv("MODEL_CHECKPOINT", "outputs/best_model.pt")
        self.model_type = os.getenv("MODEL_TYPE", "simple")
        self.model_name = os.getenv("MODEL_NAME", "facebook/esm2_t33_650M_UR50D")
        self.obo_path = BACKEND_DIR / os.getenv("GO_OBO_PATH", "data/go-basic.obo")
        self.go_desc_cache = BACKEND_DIR / os.getenv("GO_DESC_CACHE", "outputs/go_descriptions.json")
        self.outputs_dir = BACKEND_DIR / os.getenv("OUTPUTS_DIR", "outputs")
        self.max_seq_length = int(os.getenv("MAX_SEQ_LENGTH", "512"))
        self.max_fasta_mb = int(os.getenv("MAX_FASTA_MB", "10"))
        self.threshold_recommended = float(os.getenv("THRESHOLD_RECOMMENDED", "0.4555"))


settings = Settings()


def get_predictor(request: Request):
    return request.app.state.predictor


def get_go_descriptions(request: Request) -> Dict[str, Dict[str, str]]:
    return request.app.state.go_descriptions
