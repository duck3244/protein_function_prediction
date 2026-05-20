import { useModelInfo } from '../hooks/queries'
import { fmt } from '../lib/format'

export function ModelInfoCard() {
  const { data, isLoading, isError, error } = useModelInfo()

  if (isLoading) return <p className="text-slate-500">모델 정보를 불러오는 중…</p>
  if (isError) return <p className="text-red-600">불러오기 실패: {(error as Error).message}</p>
  if (!data) return null

  const rows: [string, string][] = [
    ['라벨 수 (GO terms)', String(data.num_labels)],
    ['모델 타입', data.model_type],
    ['백본', data.model_name],
    ['Best Val F1', fmt(data.best_val_f1)],
    ['Best Epoch', data.best_epoch != null ? String(data.best_epoch) : '—'],
    ['권장 임계값', fmt(data.threshold_recommended)],
    ['디바이스', data.device],
    ['OBO 용어 로드', data.obo_terms_loaded.toLocaleString()],
  ]

  return (
    <div className="rounded-lg border border-slate-200 bg-white p-5">
      <h2 className="mb-3 text-lg font-semibold text-slate-800">모델 정보</h2>
      <dl className="grid grid-cols-1 gap-x-8 gap-y-2 sm:grid-cols-2">
        {rows.map(([k, v]) => (
          <div key={k} className="flex justify-between border-b border-slate-100 py-1">
            <dt className="text-sm text-slate-500">{k}</dt>
            <dd className="text-sm font-medium text-slate-800">{v}</dd>
          </div>
        ))}
      </dl>
      <p className="mt-3 break-all text-xs text-slate-400">{data.checkpoint_path}</p>
    </div>
  )
}
