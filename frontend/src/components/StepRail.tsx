export interface StepDef {
  label: string
  hint: string
}

export function StepRail({
  steps,
  current,
  maxReached,
  onSelect,
}: {
  steps: StepDef[]
  current: number
  maxReached: number
  onSelect: (i: number) => void
}) {
  return (
    <div className="stepper">
      {steps.map((s, i) => (
        <div key={s.label} style={{ display: 'contents' }}>
          <button
            className={`step${current === i ? ' active' : ''}${i < current ? ' done' : ''}`}
            onClick={() => i <= maxReached && onSelect(i)}
            disabled={i > maxReached}
            style={{ border: 0, background: 'transparent', padding: 0 }}
          >
            <span className="step-num">{i < current ? '✓' : i + 1}</span>
            <span className="step-text">
              <span className="t" style={{ display: 'block' }}>{s.label}</span>
              <span className="s" style={{ display: 'block' }}>{s.hint}</span>
            </span>
          </button>
          {i < steps.length - 1 && <div className="step-line" />}
        </div>
      ))}
    </div>
  )
}
