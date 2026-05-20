import { useState } from 'react'
import { usePredict } from '../hooks/queries'
import { ThresholdSlider } from './ThresholdSlider'
import { PredictionTable } from './PredictionTable'

const DEMO_SEQUENCE =
  'MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN'

export function PredictPanel() {
  const [sequence, setSequence] = useState('')
  const [threshold, setThreshold] = useState(0.4555)
  const [topK, setTopK] = useState(10)
  const predict = usePredict()

  const trimmed = sequence.trim()
  const canPredict = trimmed.length >= 5 && !predict.isPending

  return (
    <div className="space-y-5">
      <div className="rounded-lg border border-slate-200 bg-white p-5">
        <div className="mb-2 flex items-center justify-between">
          <label htmlFor="seq" className="text-sm font-medium text-slate-700">
            단백질 아미노산 서열
          </label>
          <button
            type="button"
            onClick={() => setSequence(DEMO_SEQUENCE)}
            className="text-xs text-violet-600 hover:underline"
          >
            예시 채우기 (Insulin)
          </button>
        </div>
        <textarea
          id="seq"
          value={sequence}
          onChange={(e) => setSequence(e.target.value)}
          rows={5}
          placeholder="MALWMRLLPLL…"
          className="w-full resize-y rounded border border-slate-300 p-3 font-mono text-sm
                     focus:border-violet-500 focus:outline-none focus:ring-1 focus:ring-violet-500"
        />
        <p className="mt-1 text-xs text-slate-400">{trimmed.length} 문자</p>

        <div className="mt-4">
          <ThresholdSlider
            threshold={threshold}
            topK={topK}
            onThresholdChange={setThreshold}
            onTopKChange={setTopK}
          />
        </div>

        <button
          type="button"
          disabled={!canPredict}
          onClick={() => predict.mutate({ sequence: trimmed, threshold, top_k: topK })}
          className="mt-4 rounded bg-violet-600 px-4 py-2 text-sm font-medium text-white
                     hover:bg-violet-700 disabled:cursor-not-allowed disabled:bg-slate-300"
        >
          {predict.isPending ? '예측 중…' : '예측 실행'}
        </button>
      </div>

      {predict.isError && (
        <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700">
          {(predict.error as Error).message}
        </div>
      )}

      {predict.data && (
        <div className="rounded-lg border border-slate-200 bg-white p-5">
          <div className="mb-3 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-500">
            <span>서열 길이: {predict.data.sequence_length}</span>
            <span>임계값: {predict.data.threshold.toFixed(4)}</span>
            <span>top-k: {predict.data.top_k ?? '—'}</span>
            {predict.data.truncated && (
              <span className="font-medium text-amber-600">
                ⚠ 서열이 모델 최대 길이를 초과해 잘렸습니다
              </span>
            )}
          </div>
          <PredictionTable predictions={predict.data.predictions} />
        </div>
      )}
    </div>
  )
}
