interface Props {
  threshold: number
  topK: number
  onThresholdChange: (v: number) => void
  onTopKChange: (v: number) => void
}

export function ThresholdSlider({ threshold, topK, onThresholdChange, onTopKChange }: Props) {
  return (
    <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
      <label className="block">
        <span className="mb-1 flex justify-between text-sm text-slate-600">
          <span>임계값 (threshold)</span>
          <span className="font-mono font-medium text-slate-800">{threshold.toFixed(4)}</span>
        </span>
        <input
          type="range"
          min={0.1}
          max={0.9}
          step={0.0005}
          value={threshold}
          onChange={(e) => onThresholdChange(Number(e.target.value))}
          className="w-full accent-violet-600"
        />
      </label>
      <label className="block">
        <span className="mb-1 flex justify-between text-sm text-slate-600">
          <span>top-k</span>
          <span className="font-mono font-medium text-slate-800">{topK}</span>
        </span>
        <input
          type="range"
          min={1}
          max={50}
          step={1}
          value={topK}
          onChange={(e) => onTopKChange(Number(e.target.value))}
          className="w-full accent-violet-600"
        />
      </label>
    </div>
  )
}
