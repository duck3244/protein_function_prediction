# 아키텍처 문서

ESM2 기반 단백질 기능 예측(Protein Function Prediction) 프로젝트의 시스템 아키텍처 문서입니다.
Gene Ontology(GO) term 다중 레이블 분류를 수행하는 ML 파이프라인과, 학습된 모델을 서빙하는 웹 애플리케이션으로 구성됩니다.

## 1. 시스템 개요

| 항목 | 내용 |
|------|------|
| 도메인 | 단백질 아미노산 시퀀스 → GO term 예측 (Multi-label Classification) |
| 백본 모델 | Facebook ESM2 (`esm2_t33_650M_UR50D`, hidden 1280) |
| 백엔드 | Python · PyTorch · HuggingFace Transformers · FastAPI |
| 프론트엔드 | React 18 · TypeScript · Vite · Tailwind CSS · TanStack Query · Recharts |
| 하드웨어 타깃 | Ubuntu 22.04 + RTX 4060 8GB (FP16, gradient checkpointing/accumulation) |

프로젝트는 두 개의 독립 배포 단위를 가진 모노레포입니다.

- **backend/** — ML 학습·추론 파이프라인 + REST API 서버
- **frontend/** — API를 소비하는 단일 페이지 웹 앱(SPA)

## 2. 디렉터리 구조

```
protein_function_prediction/
├── backend/
│   ├── src/                  # ML 코어 (CLI로도 실행 가능)
│   │   ├── data_preparation.py  # 데이터 다운로드·GO 전파·split 생성
│   │   ├── dataset.py           # PyTorch Dataset / DataModule
│   │   ├── model.py             # ESM2 기반 모델 3종 + 팩토리
│   │   ├── train.py             # Trainer 학습 루프
│   │   ├── evaluate.py          # 테스트셋 평가
│   │   ├── predict.py           # 추론기 (ProteinFunctionPredictor)
│   │   └── metrics.py           # CAFA 메트릭 (F-max, AUPR, S-min)
│   ├── api/                  # FastAPI 서빙 레이어
│   │   ├── main.py              # 앱 엔트리포인트 + lifespan
│   │   ├── deps.py              # Settings + DI 의존성
│   │   ├── schemas.py           # Pydantic 요청/응답 모델
│   │   ├── go_ontology.py       # OBO 파싱 + JSON 캐시
│   │   └── routes/              # predict / metrics / model 라우터
│   ├── configs/config.yaml   # 학습 하이퍼파라미터
│   ├── outputs/              # 체크포인트·학습이력·평가결과 (모델 산출물)
│   ├── data/                 # go-basic.obo, 시퀀스/주석 샘플
│   └── scripts/run_pipeline.sh  # 데이터→학습→평가→예측 일괄 실행
└── frontend/
    └── src/
        ├── App.tsx           # 탭 셸 (예측 / 메트릭 / 모델 정보)
        ├── api/              # client.ts (fetch 래퍼) + types.ts
        ├── hooks/queries.ts  # TanStack Query 훅
        ├── components/       # 패널·차트·테이블 UI
        └── lib/format.ts     # 표시용 포맷 유틸
```

## 3. 컴포넌트 아키텍처

### 3.1 계층 구조

```
┌──────────────────────────────────────────────────────────┐
│  Frontend SPA (React / Vite, :5173)                       │
│  App → PredictPanel · MetricsPanel · ModelInfoCard         │
│  TanStack Query 훅 → api/client.ts (fetch /api/*)          │
└───────────────────────────┬────────────────────────────────┘
                            │ HTTP/JSON (CORS 허용)
┌───────────────────────────▼────────────────────────────────┐
│  FastAPI 서빙 레이어 (api/, :8000)                          │
│  routes/predict · routes/metrics · routes/model · /health  │
│  deps.Settings (환경변수)  ·  go_ontology (OBO 캐시)         │
└───────────────────────────┬────────────────────────────────┘
                            │ in-process 호출
┌───────────────────────────▼────────────────────────────────┐
│  ML 코어 (src/)                                             │
│  ProteinFunctionPredictor → get_model() → ESM2 모델         │
│  Trainer · ProteinDataModule · metrics                      │
└───────────────────────────┬────────────────────────────────┘
                            │ 파일 I/O
┌───────────────────────────▼────────────────────────────────┐
│  산출물 / 데이터                                            │
│  outputs/best_model.pt · training_history.json             │
│  evaluation_results.json · data/go-basic.obo                │
└────────────────────────────────────────────────────────────┘
```

### 3.2 ML 코어 (`backend/src/`)

학습·추론 파이프라인의 핵심으로, CLI 스크립트로 직접 실행하거나 API 레이어에서 모듈로 임포트됩니다.

- **data_preparation.py** — `DataDownloader`(시퀀스/OBO 확보), `GOOntologyProcessor`(GO DAG 조상 전파), `DataProcessor`(주석 부착 후 train/val/test = 80/10/10 분할, `.pkl` 직렬화).
- **dataset.py** — `ProteinDataset`(pickle 로드 + ESM2 토크나이저로 지연 토큰화), `ProteinDataModule`(메타데이터 보관 및 train/val/test DataLoader 제공).
- **model.py** — 세 가지 모델 변형과 `get_model()` 팩토리:
  - `SimpleProteinClassifier` — ESM2 고정 + MLP (가장 가벼움, `simple`)
  - `ESM2LoRAForProteinFunction` — LoRA 어댑터 학습 (`lora`)
  - `ESM2ForProteinFunction` — 전체 fine-tuning (`full`)
  - 공통: mean pooling → 분류 헤드 → `BCEWithLogitsLoss` (다중 레이블)
- **train.py** — `Trainer`. AMP(FP16) mixed precision, gradient accumulation, gradient clipping, CosineAnnealingLR, early stopping, best/final 체크포인트 + `training_history.json` 저장.
- **evaluate.py** — 체크포인트 로드 → 테스트셋 추론 → `compute_metrics` + `compute_fmax` → `evaluation_results.json` 저장.
- **predict.py** — `ProteinFunctionPredictor`. 체크포인트로 모델 복원, 단일/배치/FASTA 시퀀스 추론.
- **metrics.py** — CAFA 표준 메트릭: micro/macro/sample F1, AUPR, F-max, S-min, per-label 리포트.

### 3.3 API 서빙 레이어 (`backend/api/`)

학습된 체크포인트를 REST API로 노출합니다. `api/deps.py`가 `backend/src`를 `sys.path`에 추가하므로 ML 코어를 그대로 임포트합니다.

- **main.py** — FastAPI 앱. `lifespan`에서 GO 설명(OBO)과 `ProteinFunctionPredictor`를 1회 로드해 `app.state`에 보관. CORS는 `localhost:5173` 허용. 라우터를 `/api` prefix로 등록.
- **deps.py** — `Settings`(체크포인트 경로·모델 타입·OBO 경로·임계값 등 환경변수 기반), `get_predictor`/`get_go_descriptions` DI 의존성.
- **schemas.py** — Pydantic 모델로 요청/응답 계약 정의 및 검증.
- **go_ontology.py** — `obonet`으로 `go-basic.obo`를 파싱, `outputs/go_descriptions.json`에 캐시(mtime 비교로 무효화).
- **routes/** — 엔드포인트:

| 메서드 | 경로 | 설명 |
|--------|------|------|
| GET | `/api/health` | 상태·GPU·디바이스·레이블 수 |
| POST | `/api/predict/sequence` | 시퀀스 정제·검증 후 GO term 예측 |
| GET | `/api/model/info` | 모델 메타데이터(타입·best F1·디바이스 등) |
| GET | `/api/model/labels` | 학습된 GO term 레이블 목록 |
| GET | `/api/metrics/training` | `training_history.json` 서빙 |
| GET | `/api/metrics/evaluation` | `evaluation_results.json` 서빙 |

### 3.4 프론트엔드 (`frontend/src/`)

탭 기반 SPA로, 백엔드 API를 소비합니다.

- **App.tsx** — 헤더 + 3개 탭(`예측`/`메트릭`/`모델 정보`) 셸.
- **api/client.ts** — `fetch` 래퍼. `/api` prefix, 에러 detail 파싱. `api/types.ts`는 백엔드 스키마와 대응하는 TS 인터페이스.
- **hooks/queries.ts** — TanStack Query 훅. `useModelInfo`/`useTrainingHistory`/`useEvaluation`(쿼리), `usePredict`(뮤테이션).
- **components/**
  - `PredictPanel` + `ThresholdSlider` + `PredictionTable` — 시퀀스 입력·예측 실행·결과 표시
  - `MetricsPanel` + `TrainingChart` — 평가 지표 카드 + 학습 곡선(Recharts)
  - `ModelInfoCard` — 모델 메타데이터 표시
- **lib/format.ts** — 네임스페이스 라벨·스타일, 숫자 포맷.

## 4. 핵심 데이터 흐름

### 4.1 학습 파이프라인 (오프라인, `run_pipeline.sh`)

```
data_preparation.py  →  data/processed/*.pkl + _metadata.pkl
        │  (DataDownloader → GOOntologyProcessor 조상 전파 → DataProcessor split)
        ▼
train.py  →  ProteinDataModule + get_model() → Trainer.train()
        │  (FP16 + grad accumulation, epoch마다 검증, best F1 추적)
        ▼
outputs/best_model.pt  +  training_history.json
        │
        ▼
evaluate.py  →  테스트셋 추론 → metrics → evaluation_results.json
```

체크포인트(`best_model.pt`)에는 `model_state_dict`와 함께 `config`(num_labels, `go_to_idx`, `idx_to_go`)가 저장되어, 추론 시 레이블 인덱스 ↔ GO ID 매핑을 복원합니다.

### 4.2 추론 흐름 (온라인, 웹 요청)

```
사용자 시퀀스 입력 (PredictPanel)
   │  usePredict 뮤테이션
   ▼
POST /api/predict/sequence
   │  sanitize_sequence() → validate_sequence() (길이·비표준 AA 비율 검사)
   ▼
ProteinFunctionPredictor.predict()
   │  ESM2 토크나이즈 → 모델 forward → sigmoid → threshold/top_k 필터
   ▼
go_descriptions 조회로 name·namespace 부착
   ▼
PredictResponse(JSON) → PredictionTable 렌더링
```

## 5. 아키텍처상의 결정과 특징

- **ML 코어와 API 분리** — `src/`는 API 없이 CLI만으로도 완결. API는 `sys.path` 주입으로 동일 코드를 재사용해 중복 없음.
- **모델 로드 1회** — FastAPI `lifespan`에서 예측기와 OBO 설명을 부팅 시 한 번만 로드하여 요청당 비용 제거.
- **메모리 최적화** — 8GB VRAM 타깃: FP16 mixed precision, gradient checkpointing/accumulation, 시퀀스 truncation(512), `simple` 모델 기본값.
- **모델 변형 전략** — 정확도/메모리 트레이드오프에 따라 `simple`/`lora`/`full`을 팩토리로 선택.
- **정적 산출물 서빙** — 학습 이력·평가 결과는 재계산 없이 JSON 파일로 서빙.
- **OBO 캐시** — 대용량 `go-basic.obo` 파싱을 JSON 캐시로 회피(mtime 기반 무효화).

## 6. 실행 방법

```bash
# 1. 전체 ML 파이프라인 (데이터 → 학습 → 평가 → 데모 예측)
cd backend && ./scripts/run_pipeline.sh

# 2. API 서버 (backend/ 디렉터리에서)
uvicorn api.main:app --reload --port 8000 --host 127.0.0.1

# 3. 프론트엔드 개발 서버
cd frontend && npm run dev   # http://localhost:5173
```
