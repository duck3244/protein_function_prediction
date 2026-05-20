# UML 다이어그램

단백질 기능 예측 프로젝트의 구조와 동작을 UML로 표현한 문서입니다. 모든 다이어그램은 Mermaid 문법으로 작성되어 있습니다.

## 1. 클래스 다이어그램 — ML 코어 (`backend/src/`)

```mermaid
classDiagram
    class ProteinDataset {
        +str data_file
        +int max_length
        +list data
        +AutoTokenizer tokenizer
        +__len__() int
        +__getitem__(idx) Dict
    }

    class ProteinDataModule {
        +Path data_dir
        +dict metadata
        +int batch_size
        +num_labels() int
        +go_to_idx() Dict
        +idx_to_go() Dict
        +get_train_dataloader() DataLoader
        +get_val_dataloader() DataLoader
        +get_test_dataloader() DataLoader
        +_collate_fn(batch) Dict
    }

    class ESM2ForProteinFunction {
        +AutoModel esm2
        +Sequential classifier
        +BCEWithLogitsLoss loss_fn
        +forward(input_ids, attention_mask, labels) Dict
        +predict(input_ids, attention_mask, threshold) Tuple
    }

    class ESM2LoRAForProteinFunction {
        +AutoModel esm2
        +Sequential classifier
        +bool use_lora
        +forward(input_ids, attention_mask, labels) Dict
        +print_trainable_parameters()
    }

    class SimpleProteinClassifier {
        +AutoModel esm2
        +Sequential classifier
        +forward(input_ids, attention_mask, labels) Dict
    }

    class Trainer {
        +Module model
        +ProteinDataModule data_module
        +AdamW optimizer
        +CosineAnnealingLR scheduler
        +GradScaler scaler
        +float best_f1
        +dict history
        +train() Dict
        +_train_epoch() float
        +_validate() Dict
        +_save_checkpoint(filename)
        +_save_history()
    }

    class ProteinFunctionPredictor {
        +device device
        +Module model
        +AutoTokenizer tokenizer
        +dict idx_to_go
        +int num_labels
        +predict(sequence, threshold, top_k) List
        +predict_batch(sequences) Dict
        +predict_fasta(fasta_file, output_file)
    }

    class nn_Module {
        <<abstract>>
        +forward()
    }

    nn_Module <|-- ESM2ForProteinFunction
    nn_Module <|-- ESM2LoRAForProteinFunction
    nn_Module <|-- SimpleProteinClassifier
    nn_Module <|-- ProteinDataset

    Trainer --> ProteinDataModule : uses
    Trainer --> nn_Module : trains
    ProteinDataModule --> ProteinDataset : creates
    ProteinFunctionPredictor --> nn_Module : loads via get_model()

    note for nn_Module "get_model(model_type) 팩토리가\nsimple/lora/full 인스턴스를 생성"
```

## 2. 클래스 다이어그램 — API 서빙 레이어 (`backend/api/`)

```mermaid
classDiagram
    class Settings {
        +Path model_checkpoint
        +str model_type
        +str model_name
        +Path obo_path
        +Path go_desc_cache
        +int max_seq_length
        +float threshold_recommended
    }

    class FastAPIApp {
        +state.predictor
        +state.go_descriptions
        +lifespan()
        +health() HealthResponse
    }

    class PredictRouter {
        +sanitize_sequence(raw) str
        +validate_sequence(cleaned)
        +predict_sequence(req) PredictResponse
    }

    class ModelRouter {
        +model_info() ModelInfo
        +model_labels() LabelsResponse
    }

    class MetricsRouter {
        +training_history() TrainingHistory
        +evaluation_results() EvaluationMetrics
    }

    class GoOntology {
        +parse_obo(obo_path) Dict
        +load_go_descriptions(obo_path, cache_path) Dict
        +lookup(go_descriptions, go_id) Dict
    }

    class PredictRequest {
        +str sequence
        +float threshold
        +int top_k
    }

    class PredictResponse {
        +int sequence_length
        +bool truncated
        +List~Prediction~ predictions
    }

    class ProteinFunctionPredictor {
        +predict(sequence, threshold, top_k) List
    }

    FastAPIApp --> Settings : reads
    FastAPIApp --> GoOntology : load_go_descriptions()
    FastAPIApp --> ProteinFunctionPredictor : instantiates
    FastAPIApp --> PredictRouter : includes
    FastAPIApp --> ModelRouter : includes
    FastAPIApp --> MetricsRouter : includes
    PredictRouter --> ProteinFunctionPredictor : Depends(get_predictor)
    PredictRouter --> PredictRequest : validates
    PredictRouter --> PredictResponse : returns
    ModelRouter --> ProteinFunctionPredictor : Depends
    MetricsRouter --> Settings : reads outputs_dir
```

## 3. 컴포넌트 다이어그램 — 프론트엔드 (`frontend/src/`)

```mermaid
classDiagram
    class App {
        +Tab tab
        +render()
    }
    class PredictPanel {
        +sequence state
        +usePredict()
    }
    class ThresholdSlider {
        +onThresholdChange()
        +onTopKChange()
    }
    class PredictionTable {
        +Prediction[] predictions
    }
    class MetricsPanel {
        +useEvaluation()
        +useTrainingHistory()
    }
    class TrainingChart {
        +TrainingHistory history
    }
    class ModelInfoCard {
        +useModelInfo()
    }
    class queries {
        <<hooks>>
        +useModelInfo()
        +useTrainingHistory()
        +useEvaluation()
        +usePredict()
    }
    class apiClient {
        <<module>>
        +health()
        +modelInfo()
        +predict(body)
        +trainingHistory()
        +evaluation()
    }

    App --> PredictPanel
    App --> MetricsPanel
    App --> ModelInfoCard
    PredictPanel --> ThresholdSlider
    PredictPanel --> PredictionTable
    PredictPanel --> queries : usePredict
    MetricsPanel --> TrainingChart
    MetricsPanel --> queries : useEvaluation, useTrainingHistory
    ModelInfoCard --> queries : useModelInfo
    queries --> apiClient : queryFn / mutationFn
    apiClient ..> FastAPI : fetch /api/*
```

## 4. 시퀀스 다이어그램 — 예측 요청 (온라인)

```mermaid
sequenceDiagram
    actor User
    participant UI as PredictPanel (React)
    participant Q as usePredict (TanStack Query)
    participant C as api/client.ts
    participant R as routes/predict.py
    participant P as ProteinFunctionPredictor
    participant M as ESM2 모델
    participant GO as go_descriptions

    User->>UI: 시퀀스 입력 + 예측 클릭
    UI->>Q: mutate(PredictRequest)
    Q->>C: api.predict(body)
    C->>R: POST /api/predict/sequence
    R->>R: sanitize_sequence()
    R->>R: validate_sequence() (길이·비표준 AA)
    alt 검증 실패
        R-->>C: 400 HTTPException
        C-->>UI: Error(detail)
    else 검증 통과
        R->>P: predict(cleaned, threshold, top_k)
        P->>P: tokenizer로 토큰화
        P->>M: forward(input_ids, attention_mask)
        M-->>P: logits
        P->>P: sigmoid → threshold/top_k 필터
        P-->>R: [{go_id, score, ...}]
        R->>GO: go_id별 name·namespace 조회
        GO-->>R: {name, namespace}
        R-->>C: PredictResponse (JSON)
        C-->>UI: predictions
        UI->>User: PredictionTable 렌더링
    end
```

## 5. 시퀀스 다이어그램 — 학습 파이프라인 (오프라인)

```mermaid
sequenceDiagram
    actor Dev as 개발자
    participant SH as run_pipeline.sh
    participant DP as data_preparation.py
    participant TR as train.py / Trainer
    participant DM as ProteinDataModule
    participant MD as 모델 (get_model)
    participant EV as evaluate.py
    participant FS as outputs/

    Dev->>SH: ./scripts/run_pipeline.sh
    SH->>DP: 데이터 준비
    DP->>DP: DataDownloader → 시퀀스/OBO 확보
    DP->>DP: GOOntologyProcessor → 조상 GO 전파
    DP->>DP: DataProcessor → train/val/test 분할
    DP-->>FS: data/processed/*.pkl

    SH->>TR: 학습 시작
    TR->>DM: DataLoader 생성
    TR->>MD: get_model(model_type)
    loop epoch마다
        TR->>TR: _train_epoch() (FP16 + grad accumulation)
        TR->>TR: _validate() → compute_metrics
        alt val F1 개선
            TR-->>FS: best_model.pt 저장
        end
    end
    TR-->>FS: final_model.pt + training_history.json

    SH->>EV: 평가 시작
    EV->>FS: best_model.pt 로드
    EV->>EV: 테스트셋 추론 → compute_metrics + compute_fmax
    EV-->>FS: evaluation_results.json
```

## 6. 배포 다이어그램

```mermaid
graph TB
    subgraph Browser["사용자 브라우저"]
        SPA["React SPA<br/>(Vite dev :5173)"]
    end

    subgraph Server["서버 호스트 (Ubuntu 22.04)"]
        API["FastAPI / Uvicorn<br/>:8000"]
        subgraph Runtime["Python 프로세스 (app.state)"]
            PRED["ProteinFunctionPredictor"]
            GODESC["go_descriptions (메모리)"]
        end
        GPU["RTX 4060 8GB<br/>(ESM2 추론)"]
    end

    subgraph Storage["파일 시스템 (backend/)"]
        CKPT["outputs/best_model.pt"]
        HIST["outputs/training_history.json"]
        EVAL["outputs/evaluation_results.json"]
        OBO["data/go-basic.obo"]
        CACHE["outputs/go_descriptions.json"]
    end

    SPA -->|HTTP/JSON /api/*| API
    API --> PRED
    API --> GODESC
    PRED -->|로드| CKPT
    PRED -->|텐서 연산| GPU
    GODESC -->|파싱/캐시| OBO
    GODESC -.->|캐시| CACHE
    API -->|정적 서빙| HIST
    API -->|정적 서빙| EVAL
```

## 7. 모델 상속 구조 요약

```mermaid
graph LR
    NM["torch.nn.Module"] --> SPC["SimpleProteinClassifier<br/>(simple — ESM2 고정 + MLP)"]
    NM --> LORA["ESM2LoRAForProteinFunction<br/>(lora — LoRA 어댑터)"]
    NM --> FULL["ESM2ForProteinFunction<br/>(full — 전체 fine-tuning)"]
    GM["get_model(model_type)"] -.선택.-> SPC
    GM -.선택.-> LORA
    GM -.선택.-> FULL
```

> Mermaid 다이어그램은 GitHub, VS Code(Markdown Preview Mermaid 확장), JetBrains IDE 등에서 렌더링됩니다.
