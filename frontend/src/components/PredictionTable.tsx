import type { Prediction } from '../api/types'
import { NAMESPACE_LABEL, NAMESPACE_STYLE } from '../lib/format'

export function PredictionTable({ predictions }: { predictions: Prediction[] }) {
  if (predictions.length === 0) {
    return <p className="text-sm text-slate-500">임계값 이상의 예측이 없습니다.</p>
  }

  return (
    <table className="w-full border-collapse text-sm">
      <thead>
        <tr className="border-b border-slate-200 text-left text-slate-500">
          <th className="py-2 pr-3 font-medium">GO ID</th>
          <th className="py-2 pr-3 font-medium">분류</th>
          <th className="py-2 pr-3 font-medium">이름</th>
          <th className="py-2 pr-3 text-right font-medium">점수</th>
        </tr>
      </thead>
      <tbody>
        {predictions.map((p) => (
          <tr key={p.go_id} className="border-b border-slate-100">
            <td className="py-2 pr-3 font-mono text-slate-700">{p.go_id}</td>
            <td className="py-2 pr-3">
              <span
                className={`rounded px-1.5 py-0.5 text-xs font-medium ${NAMESPACE_STYLE[p.namespace]}`}
              >
                {NAMESPACE_LABEL[p.namespace]}
              </span>
            </td>
            <td className="py-2 pr-3 text-slate-700">{p.name || '—'}</td>
            <td className="py-2 pr-3 text-right font-mono text-slate-800">
              {p.score.toFixed(3)}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}
