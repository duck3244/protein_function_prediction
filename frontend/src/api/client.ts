import type {
  HealthResponse,
  ModelInfo,
  PredictRequest,
  PredictResponse,
  TrainingHistory,
  EvaluationMetrics,
} from './types'

const BASE = '/api'

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(BASE + path, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  })

  if (!res.ok) {
    let detail = `요청 실패 (HTTP ${res.status})`
    try {
      const body = await res.json()
      if (typeof body.detail === 'string') {
        detail = body.detail
      } else if (Array.isArray(body.detail)) {
        detail = body.detail.map((d: { msg?: string }) => d.msg ?? '').join(', ')
      }
    } catch {
      // response had no JSON body
    }
    throw new Error(detail)
  }

  return (await res.json()) as T
}

export const api = {
  health: () => request<HealthResponse>('/health'),
  modelInfo: () => request<ModelInfo>('/model/info'),
  predict: (body: PredictRequest) =>
    request<PredictResponse>('/predict/sequence', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  trainingHistory: () => request<TrainingHistory>('/metrics/training'),
  evaluation: () => request<EvaluationMetrics>('/metrics/evaluation'),
}
