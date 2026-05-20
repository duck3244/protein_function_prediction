export type Namespace =
  | 'molecular_function'
  | 'biological_process'
  | 'cellular_component'
  | 'unknown'

export interface HealthResponse {
  status: string
  gpu: boolean
  device: string
  model_loaded: boolean
  num_labels: number
  threshold_recommended: number
}

export interface ModelInfo {
  num_labels: number
  model_type: string
  model_name: string
  checkpoint_path: string
  best_val_f1: number | null
  best_epoch: number | null
  threshold_recommended: number
  device: string
  obo_terms_loaded: number
}

export interface Prediction {
  go_id: string
  score: number
  name: string
  namespace: Namespace
}

export interface PredictRequest {
  sequence: string
  threshold: number
  top_k: number
}

export interface PredictResponse {
  sequence_length: number
  truncated: boolean
  threshold: number
  top_k: number | null
  predictions: Prediction[]
}

export interface TrainingHistory {
  train_loss: number[]
  val_loss: number[]
  val_f1: number[]
  val_precision: number[]
  val_recall: number[]
}

export interface EvaluationMetrics {
  metrics: Record<string, number>
  num_samples: number | null
  protein_ids: string[] | null
}
