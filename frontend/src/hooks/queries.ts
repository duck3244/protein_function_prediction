import { useQuery, useMutation } from '@tanstack/react-query'
import { api } from '../api/client'
import type { PredictRequest } from '../api/types'

export function useModelInfo() {
  return useQuery({ queryKey: ['modelInfo'], queryFn: api.modelInfo })
}

export function useTrainingHistory() {
  return useQuery({ queryKey: ['trainingHistory'], queryFn: api.trainingHistory })
}

export function useEvaluation() {
  return useQuery({ queryKey: ['evaluation'], queryFn: api.evaluation })
}

export function usePredict() {
  return useMutation({
    mutationFn: (body: PredictRequest) => api.predict(body),
  })
}
