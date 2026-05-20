# 🧬 ESM2 Protein Function Prediction

ESM2 기반 단백질 기능 예측 프로젝트입니다. 아미노산 시퀀스로부터 Gene Ontology(GO) term을 예측하여 단백질의 분자 기능(MF), 생물학적 과정(BP), 세포 구성요소(CC)를 분류합니다.

ML 학습·추론 파이프라인(**backend**)과 학습된 모델을 사용하는 웹 애플리케이션(**frontend**)으로 구성된 모노레포입니다.

## 🖼️ 데모

![Protein Function Prediction 웹 앱 데모](demo.png)

> 웹 앱의 예측 탭 — 아미노산 시퀀스를 입력하고 임계값·top-k를 조정하면 GO term별 예측 점수가 분류(MF/BP/CC)와 함께 표시됩니다.

## 📋 프로젝트 개요

| 항목 | 내용 |
|------|------|
| 백본 모델 | Facebook ESM2 (`esm2_t33_650M_UR50D`, hidden 1280) |
| 태스크 | Multi-label Classification (GO term 예측) |
| 데이터 | UniProt/SwissProt 기반 샘플 데이터셋 + GO ontology |
| 백엔드 | Python · PyTorch · HuggingFace Transformers · FastAPI |
| 프론트엔드 | React 18 · TypeScript · Vite · Tailwind CSS · TanStack Query · Recharts |
| 하드웨어 타깃 | Ubuntu 22.04 + RTX 4060 8GB (FP16, gradient checkpointing/accumulation) |

자세한 설계는 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)와 [`docs/UML.md`](docs/UML.md)를 참고하세요.

## 🗂️ 프로젝트 구조

```
protein_function_prediction/
├── backend/
│   ├── src/                     # ML 코어 (CLI 실행 가능)
│   │   ├── data_preparation.py  # 데이터 다운로드·GO 전파·split 생성
│   │   ├── dataset.py           # PyTorch Dataset / DataModule
│   │   ├── model.py             # ESM2 기반 모델 3종 + get_model 팩토리
│   │   ├── train.py             # Trainer 학습 루프
│   │   ├── evaluate.py          # 테스트셋 평가
│   │   ├── predict.py           # 추론기 (ProteinFunctionPredictor)
│   │   └── metrics.py           # CAFA 메트릭 (F-max, AUPR, S-min)
│   ├── api/                     # FastAPI 서빙 레이어
│   │   ├── main.py              # 앱 엔트리포인트 + lifespan
│   │   ├── deps.py              # Settings + DI 의존성
│   │   ├── schemas.py           # Pydantic 요청/응답 모델
│   │   ├── go_ontology.py       # OBO 파싱 + JSON 캐시
│   │   └── routes/              # predict / metrics / model 라우터
│   ├── configs/config.yaml      # 학습 하이퍼파라미터
│   ├── outputs/                 # 체크포인트·학습이력·평가결과
│   ├── data/                    # go-basic.obo, 시퀀스/주석 샘플
│   ├── scripts/run_pipeline.sh  # 데이터→학습→평가→예측 일괄 실행
│   ├── requirements.txt         # ML 파이프라인 의존성
│   └── requirements-api.txt     # API 서버 의존성
├── frontend/                    # React SPA
│   └── src/
│       ├── App.tsx              # 탭 셸 (예측 / 메트릭 / 모델 정보)
│       ├── api/                 # fetch 클라이언트 + 타입
│       ├── hooks/queries.ts     # TanStack Query 훅
│       ├── components/          # 패널·차트·테이블 UI
│       └── lib/format.ts        # 표시용 포맷 유틸
├── docs/                        # 아키텍처 · UML 문서
└── Makefile                     # 개발 워크플로
```

## 🚀 빠른 시작

### 1. 사전 준비

- Python 3.10 (conda 환경 `py310_pt` 권장)
- Node.js 18+ / npm
- (선택) CUDA 지원 GPU — 없으면 CPU로 동작

### 2. 의존성 설치

```bash
# Makefile 사용 (API + 프론트엔드 한 번에)
make install

# 또는 수동 설치
cd backend && pip install -r requirements.txt        # ML 파이프라인 전체
cd backend && pip install -r requirements-api.txt    # API 서버만
cd frontend && npm install
```

> `requirements.txt`는 학습/평가/추론 전체 파이프라인용, `requirements-api.txt`는 API 서버 실행에 필요한 최소 의존성입니다.

### 3. 개발 서버 실행

```bash
# 백엔드 + 프론트엔드 동시 실행
make dev

# 개별 실행
make backend     # FastAPI  → http://127.0.0.1:8000 (문서: /docs)
make frontend    # Vite SPA → http://localhost:5173
```

프론트엔드는 Vite 프록시로 `/api` 요청을 백엔드(`127.0.0.1:8000`)로 전달합니다. 웹 앱을 사용하려면 학습된 체크포인트(`backend/outputs/best_model.pt`)가 필요합니다.

## 🔬 ML 파이프라인

웹 앱과 별개로, `backend/src/`의 스크립트는 CLI로 직접 실행할 수 있습니다.

### 전체 파이프라인 일괄 실행

```bash
cd backend
chmod +x scripts/run_pipeline.sh
./scripts/run_pipeline.sh        # 데이터 준비 → 학습 → 평가 → 데모 예측
```

### 단계별 실행

```bash
cd backend/src

# Step 1: 데이터 준비 (다운로드 · GO 조상 전파 · train/val/test 분할)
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
    --data-dir ../data \
    --output ../outputs/evaluation_results.json

# Step 4: 예측
python predict.py \
    --checkpoint ../outputs/best_model.pt \
    --sequence "MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLST..."
```

## 📊 모델 옵션

`get_model(model_type)` 팩토리가 정확도/메모리 트레이드오프에 따라 세 가지 모델을 생성합니다.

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

## 🌐 API 엔드포인트

FastAPI 서버는 학습된 체크포인트를 REST API로 노출합니다. 전체 명세는 `/docs`(Swagger UI)에서 확인할 수 있습니다.

| 메서드 | 경로 | 설명 |
|--------|------|------|
| GET | `/api/health` | 상태·GPU·디바이스·레이블 수 |
| POST | `/api/predict/sequence` | 시퀀스 정제·검증 후 GO term 예측 |
| GET | `/api/model/info` | 모델 메타데이터 (타입·best F1·디바이스 등) |
| GET | `/api/model/labels` | 학습된 GO term 레이블 목록 |
| GET | `/api/metrics/training` | 학습 이력 (`training_history.json`) |
| GET | `/api/metrics/evaluation` | 평가 결과 (`evaluation_results.json`) |

API 동작은 환경변수로 설정합니다 (`backend/api/deps.py`의 `Settings`):
`MODEL_CHECKPOINT`, `MODEL_TYPE`, `GO_OBO_PATH`, `MAX_SEQ_LENGTH`, `THRESHOLD_RECOMMENDED` 등.

## 🔧 주요 파라미터

### 학습 파라미터

- `--epochs`: 학습 에포크 수 (기본: 10)
- `--batch-size`: 배치 크기 (기본: 4)
- `--learning-rate`: 학습률 (기본: 1e-4)
- `--gradient-accumulation`: 그래디언트 누적 스텝 (기본: 8)
- `--max-length`: 최대 시퀀스 길이 (기본: 512)
- `--patience`: Early stopping patience (0이면 비활성화)

### 추론 파라미터

- `--threshold`: 예측 신뢰도 임계값 (기본: 0.3)
- `--top-k`: 상위 K개 예측 반환 (기본: 10)

## 📏 평가 메트릭

CAFA 표준 메트릭을 `backend/src/metrics.py`에서 구현합니다.

- **F1 Score** (micro/macro/sample): 정밀도와 재현율의 조화 평균
- **F-max**: 최적 임계값에서의 최대 F1 (CAFA 주요 지표)
- **AUPR**: Precision-Recall 곡선 아래 면적
- **S-min**: 최소 의미적 거리 (information content 가중)

## 📚 데이터셋

### 사용 데이터

- **SwissProt**: 수동 검증된 단백질 시퀀스
- **Gene Ontology** (`go-basic.obo`): 단백질 기능 계층 구조 (DAG)

데이터 준비 단계에서 GO DAG의 조상 term을 전파(propagation)한 뒤 train/val/test = 80/10/10으로 분할합니다.

### GO 카테고리

- **MF (Molecular Function)**: 분자 수준 활동
- **BP (Biological Process)**: 생물학적 과정
- **CC (Cellular Component)**: 세포 위치

## 🔬 활용 예시

### Python API 사용

```python
from predict import ProteinFunctionPredictor

predictor = ProteinFunctionPredictor(
    checkpoint_path="outputs/best_model.pt",
    model_type="simple",
)

sequence = "MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLST..."
predictions = predictor.predict(sequence, threshold=0.3, top_k=10)

for pred in predictions:
    print(f"{pred['go_id']}: {pred['description']} ({pred['score']:.3f})")
```

### FASTA 파일 배치 예측

```bash
cd backend/src
python predict.py \
    --checkpoint ../outputs/best_model.pt \
    --fasta ../data/sample_sequences.fasta \
    --output ../data/sample_annotations.tsv \
    --threshold 0.3
```

## ⚠️ 주의사항

1. **메모리 관리**: 긴 시퀀스(>512 aa)는 자동으로 truncate됩니다.
2. **GPU 메모리**: 8GB VRAM에서 `batch_size=4` 권장.
3. **Mixed Precision**: FP16 자동 활성화로 메모리 절약.
4. **체크포인트 의존**: 웹 앱과 API는 `backend/outputs/best_model.pt`가 있어야 동작합니다.

## 📖 참고 문헌

1. Lin et al. (2023). "Evolutionary-scale prediction of atomic-level protein structure with a language model." *Science*.
2. Kulmanov & Hoehndorf (2020). "DeepGOPlus: improved protein function prediction from sequence." *Bioinformatics*.
3. Ashburner et al. (2000). "Gene Ontology: tool for the unification of biology." *Nature Genetics*.
