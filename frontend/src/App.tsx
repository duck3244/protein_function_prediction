import { useState } from 'react'
import { PredictPanel } from './components/PredictPanel'
import { MetricsPanel } from './components/MetricsPanel'
import { ModelInfoCard } from './components/ModelInfoCard'

type Tab = 'predict' | 'metrics' | 'model'

const TABS: { id: Tab; label: string }[] = [
  { id: 'predict', label: '예측' },
  { id: 'metrics', label: '메트릭' },
  { id: 'model', label: '모델 정보' },
]

function App() {
  const [tab, setTab] = useState<Tab>('predict')

  return (
    <div className="min-h-full bg-slate-50 text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto max-w-4xl px-6 py-4">
          <h1 className="text-xl font-bold text-slate-800">Protein Function Prediction</h1>
          <p className="text-sm text-slate-500">ESM2 기반 GO term 예측 · MVP</p>
        </div>
      </header>

      <nav className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-4xl gap-1 px-6">
          {TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setTab(t.id)}
              className={`-mb-px border-b-2 px-4 py-2.5 text-sm font-medium transition-colors ${
                tab === t.id
                  ? 'border-violet-600 text-violet-700'
                  : 'border-transparent text-slate-500 hover:text-slate-700'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
      </nav>

      <main className="mx-auto max-w-4xl px-6 py-6">
        {tab === 'predict' && <PredictPanel />}
        {tab === 'metrics' && <MetricsPanel />}
        {tab === 'model' && <ModelInfoCard />}
      </main>
    </div>
  )
}

export default App
