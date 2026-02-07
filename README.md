# 🧬 ESM2 Protein Function Prediction

ESM2 기반 단백질 기능 예측 프로젝트입니다. Gene Ontology (GO) term을 예측하여 단백질의 분자 기능, 생물학적 과정, 세포 구성요소를 분류합니다.

## 📋 프로젝트 개요

- **모델**: Facebook ESM2 (esm2_t33_650M_UR50D)
- **태스크**: Multi-label Classification (GO term 예측)
- **데이터**: UniProt/SwissProt 기반 샘플 데이터셋
- **하드웨어**: Ubuntu 22.04 + RTX 4060 8GB에 최적화

## 🗂️ 프로젝트 구조

```
protein_function_prediction/
├── configs/
│   └── config.yaml          # 설정 파일
├── data/
│   ├── processed/           # 전처리된 데이터
│   └── go-basic.obo         # GO ontology
├── models/                  # 저장된 모델
├── outputs/                 # 학습 결과
├── scripts/
│   └── run_pipeline.sh      # 전체 파이프라인 실행
├── src/
│   ├── data_preparation.py  # 데이터 다운로드 및 전처리
│   ├── dataset.py           # PyTorch Dataset
│   ├── model.py             # ESM2 기반 모델
│   ├── train.py             # 학습 스크립트
│   ├── evaluate.py          # 평가 스크립트
│   ├── predict.py           # 추론 스크립트
│   └── metrics.py           # 평가 메트릭
├── requirements.txt
└── README.md
```

## 🚀 빠른 시작

### 1. 환경 설정

```bash
# 가상환경 생성 (권장)
python3 -m venv venv
source venv/bin/activate

# 의존성 설치
pip install -r requirements.txt
```

### 2. 전체 파이프라인 실행

```bash
chmod +x scripts/run_pipeline.sh
./scripts/run_pipeline.sh
```

### 3. 단계별 실행

```bash
cd src

# Step 1: 데이터 준비
python data_preparation.py --data-dir ../data

# Step 2: 모델 학습
python train.py \
    --data-dir ../data \
    --output-dir ../outputs \
    --model-type simple \
    --epochs 10 \
    --batch-size 4

# Step 3: 평가
python evaluate.py \
    --checkpoint ../outputs/best_model.pt \
    --data-dir ../data

# Step 4: 예측
python predict.py \
    --checkpoint ../outputs/best_model.pt \
    --sequence "MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLST..."
```

## 📊 모델 옵션

| 모델 타입 | 설명 | VRAM 사용량 | 학습 시간 |
|----------|------|------------|----------|
| `simple` | ESM2 고정 + MLP 분류기 | ~4GB | 빠름 |
| `lora` | LoRA 어댑터 학습 | ~5GB | 중간 |
| `full` | 전체 ESM2 fine-tuning | ~7GB | 느림 |

**RTX 4060 8GB 권장 설정:**
```bash
python train.py \
    --model-type simple \
    --batch-size 4 \
    --gradient-accumulation 8 \
    --max-length 512
```

## 📈 예측 결과 예시

```
============================================================
============================================================

GO Term            Score  Description
-----------------------------------------------------------------
GO:0006955         0.521  immune response
GO:0005741         0.513  mitochondrial outer membrane
GO:0006355         0.508  regulation of transcription
GO:0005874         0.505  microtubule
GO:0005615         0.504  extracellular space
GO:0005524         0.504  ATP binding
GO:0005634         0.504  nucleus
GO:0005833         0.502  hemoglobin complex
GO:0003700         0.502  DNA-binding transcription factor activit
GO:0005737         0.502  cytoplasm
```

## 🔧 주요 파라미터

### 학습 파라미터
- `--epochs`: 학습 에포크 수 (기본: 10)
- `--batch-size`: 배치 크기 (기본: 4)
- `--learning-rate`: 학습률 (기본: 1e-4)
- `--gradient-accumulation`: 그래디언트 누적 스텝 (기본: 8)
- `--max-length`: 최대 시퀀스 길이 (기본: 512)

### 추론 파라미터
- `--threshold`: 예측 신뢰도 임계값 (기본: 0.3)
- `--top-k`: 상위 K개 예측 반환 (기본: 10)

## 📚 데이터셋

### 사용된 데이터
- **SwissProt**: 수동 검증된 단백질 시퀀스
- **Gene Ontology**: 단백질 기능 계층 구조

### GO 카테고리
- **MF (Molecular Function)**: 분자 수준 활동
- **BP (Biological Process)**: 생물학적 과정
- **CC (Cellular Component)**: 세포 위치

## 📏 평가 메트릭

- **F1 Score** (micro/macro): 정밀도와 재현율의 조화 평균
- **F-max**: 최적 임계값에서의 최대 F1 (CAFA 표준)
- **AUPR**: Precision-Recall 곡선 아래 면적

## 🔬 활용 예시

### Python API 사용

```python
from src.predict import ProteinFunctionPredictor

# 예측기 초기화
predictor = ProteinFunctionPredictor(
    checkpoint_path="outputs/best_model.pt",
    model_type="simple"
)

# 단일 시퀀스 예측
sequence = "MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLST..."
predictions = predictor.predict(sequence, threshold=0.3, top_k=10)

for pred in predictions:
    print(f"{pred['go_id']}: {pred['description']} ({pred['score']:.3f})")
```

### FASTA 파일 배치 예측

```bash
python src/predict.py \
    --checkpoint outputs/best_model.pt \
    --fasta data/sample_sequences.fasta \
    --output data/sample_annotations.tsv \
    --threshold 0.3
```

## ⚠️ 주의사항

1. **메모리 관리**: 긴 시퀀스(>512 aa)는 자동으로 truncate됩니다
2. **GPU 메모리**: 8GB VRAM에서 batch_size=4 권장
3. **Mixed Precision**: FP16 자동 활성화로 메모리 절약

## 📖 참고 문헌

1. Lin et al. (2023). "Evolutionary-scale prediction of atomic-level protein structure with a language model." Science.
2. Kulmanov & Hoehndorf (2020). "DeepGOPlus: improved protein function prediction from sequence." Bioinformatics.
3. Ashburner et al. (2000). "Gene Ontology: tool for the unification of biology." Nature Genetics.
