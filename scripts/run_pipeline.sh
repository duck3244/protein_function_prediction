#!/bin/bash
# =============================================================================
# Protein Function Prediction Pipeline
# Optimized for Ubuntu 22.04 + RTX 4060 8GB
# =============================================================================

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Configuration
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${PROJECT_DIR}/data"
OUTPUT_DIR="${PROJECT_DIR}/outputs"
SRC_DIR="${PROJECT_DIR}/src"

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  Protein Function Prediction Pipeline${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""

# Check CUDA availability
echo -e "${YELLOW}Checking CUDA availability...${NC}"
python3 -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')" || {
    echo -e "${RED}PyTorch not installed or CUDA not available${NC}"
    exit 1
}
echo ""

# Step 1: Download and prepare data
echo -e "${GREEN}Step 1: Downloading and preparing data...${NC}"
echo "----------------------------------------------"
cd "${SRC_DIR}"
python3 data_preparation.py --data-dir "${DATA_DIR}" --min-go-count 2
echo -e "${GREEN}Data preparation complete!${NC}"
echo ""

# Step 2: Train model
echo -e "${GREEN}Step 2: Training model...${NC}"
echo "----------------------------------------------"

# Model type options:
# - simple: Frozen ESM2 + MLP classifier (fastest, lowest memory)
# - full: Fine-tune entire ESM2 (best performance, highest memory)
# - lora: LoRA fine-tuning (good balance)

MODEL_TYPE="simple"  # Best for RTX 4060 8GB

python3 train.py \
    --data-dir "${DATA_DIR}" \
    --output-dir "${OUTPUT_DIR}" \
    --model-type "${MODEL_TYPE}" \
    --epochs 10 \
    --batch-size 4 \
    --gradient-accumulation 8 \
    --learning-rate 1e-4 \
    --max-length 512 \
    --num-workers 4

echo -e "${GREEN}Training complete!${NC}"
echo ""

# Step 3: Evaluate model
echo -e "${GREEN}Step 3: Running evaluation...${NC}"
echo "----------------------------------------------"
python3 evaluate.py \
    --data-dir "${DATA_DIR}" \
    --checkpoint "${OUTPUT_DIR}/best_model.pt" \
    --model-type "${MODEL_TYPE}" \
    --output "${OUTPUT_DIR}/evaluation_results.json"

echo -e "${GREEN}Evaluation complete!${NC}"
echo ""

# Step 4: Demo prediction
echo -e "${GREEN}Step 4: Running demo predictions...${NC}"
echo "----------------------------------------------"
python3 predict.py \
    --checkpoint "${OUTPUT_DIR}/best_model.pt" \
    --model-type "${MODEL_TYPE}" \
    --threshold 0.3 \
    --top-k 10

echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  Pipeline completed successfully!${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo "Results saved to: ${OUTPUT_DIR}"
echo ""
echo "To make predictions on your own proteins:"
echo "  python3 src/predict.py --checkpoint outputs/best_model.pt --fasta your_proteins.fasta"
