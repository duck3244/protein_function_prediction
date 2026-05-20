import { useEvaluation, useTrainingHistory } from '../hooks/queries'
import { TrainingChart } from './TrainingChart'
import { fmt } from '../lib/format'

export function MetricsPanel() {
  const evalQuery = useEvaluation()
  const histQuery = useTrainingHistory()

  return (
    <div className="space-y-6">
      <section>
        <h2 className="mb-3 text-lg font-semibold text-slate-800">테스트 평가 결과</h2>
        {evalQuery.isLoading && <p className="text-slate-500">불러오는 중…</p>}
        {evalQuery.isError && (
          <p className="text-red-600">실패: {(evalQuery.error as Error).message}</p>
        )}
        {evalQuery.data && (
          <>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
              <MetricCard label="Micro F1" value={evalQuery.data.metrics.f1} />
              <MetricCard label="Macro F1" value={evalQuery.data.metrics.f1_macro} />
              <MetricCard label="Sample F1" value={evalQuery.data.metrics.f1_samples} />
              <MetricCard label="F-max" value={evalQuery.data.metrics.fmax} />
              <MetricCard label="AUPR Micro" value={evalQuery.data.metrics.aupr_micro} />
              <MetricCard label="AUPR Macro" value={evalQuery.data.metrics.aupr_macro} />
            </div>
            <p className="mt-2 text-xs text-slate-400">
              임계값 {fmt(evalQuery.data.metrics.threshold)} · 샘플 수{' '}
              {evalQuery.data.num_samples ?? '—'}
            </p>
          </>
        )}
      </section>

      <section>
        <h2 className="mb-3 text-lg font-semibold text-slate-800">학습 곡선</h2>
        {histQuery.isLoading && <p className="text-slate-500">불러오는 중…</p>}
        {histQuery.isError && (
          <p className="text-red-600">실패: {(histQuery.error as Error).message}</p>
        )}
        {histQuery.data && <TrainingChart history={histQuery.data} />}
      </section>
    </div>
  )
}

function MetricCard({ label, value }: { label: string; value: number }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-white p-3">
      <p className="text-xs text-slate-500">{label}</p>
      <p className="mt-1 font-mono text-lg font-semibold text-slate-800">{fmt(value)}</p>
    </div>
  )
}
