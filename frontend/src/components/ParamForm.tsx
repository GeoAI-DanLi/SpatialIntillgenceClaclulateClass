import { useEffect, useState } from 'react'
import type { Algorithm, ParamSpec } from '../types'

function NumberField({
  spec,
  value,
  onCommit,
}: {
  spec: ParamSpec
  value: number | null
  onCommit: (v: number | null) => void
}) {
  const [text, setText] = useState(value === null ? '' : String(value))

  useEffect(() => {
    setText(value === null ? '' : String(value))
  }, [value])

  const commit = () => {
    if (text.trim() === '') {
      onCommit(spec.nullable ? null : Number(spec.default))
      return
    }
    const n = Number(text)
    if (Number.isNaN(n)) {
      setText(value === null ? '' : String(value))
      return
    }
    let clamped = n
    if (spec.min !== null) clamped = Math.max(spec.min, clamped)
    if (spec.max !== null) clamped = Math.min(spec.max, clamped)
    if (spec.type === 'int') clamped = Math.round(clamped)
    onCommit(clamped)
  }

  return (
    <input
      className="input num-input mono"
      type="number"
      value={text}
      min={spec.min ?? undefined}
      max={spec.max ?? undefined}
      step={spec.step ?? (spec.type === 'int' ? 1 : 'any')}
      onChange={(e) => setText(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === 'Enter') (e.target as HTMLInputElement).blur()
      }}
      disabled={spec.nullable && value === null}
    />
  )
}

export function ParamForm({
  algorithm,
  values,
  onChange,
}: {
  algorithm: Algorithm
  values: Record<string, unknown>
  onChange: (next: Record<string, unknown>) => void
}) {
  const set = (key: string, v: unknown) => onChange({ ...values, [key]: v })

  return (
    <div className="param-list">
      {algorithm.params.map((p) => {
        const raw = values[p.key]
        const isNull = raw === null || raw === undefined
        return (
          <div className="param-item" key={p.key}>
            <div className="param-head">
              <span className="k">{p.label}</span>
              {p.type !== 'bool' && (
                <span className="param-value">{isNull ? '不限制' : String(raw)}</span>
              )}
            </div>

            {p.type === 'choice' && (
              <select
                className="select"
                style={{ marginTop: 6 }}
                value={isNull ? '__null__' : String(raw)}
                onChange={(e) => {
                  const v = e.target.value
                  if (v === '__null__') return set(p.key, null)
                  const match = p.choices.find((c) => String(c.value) === v)
                  set(p.key, match ? match.value : v)
                }}
              >
                {p.choices.map((c) => (
                  <option key={String(c.value)} value={String(c.value)}>
                    {c.label}
                  </option>
                ))}
              </select>
            )}

            {(p.type === 'int' || p.type === 'float') && (
              <>
                <div className="slider-row">
                  <input
                    type="range"
                    min={p.min ?? 0}
                    max={p.max ?? 1}
                    step={p.step ?? (p.type === 'int' ? 1 : 0.01)}
                    value={isNull ? Number(p.default) : Number(raw)}
                    onChange={(e) => set(p.key, p.type === 'int' ? parseInt(e.target.value, 10) : parseFloat(e.target.value))}
                    disabled={isNull}
                  />
                  <NumberField spec={p} value={isNull ? null : Number(raw)} onCommit={(v) => set(p.key, v)} />
                </div>
                {p.nullable && (
                  <label className="check" style={{ marginTop: 6 }}>
                    <input
                      type="checkbox"
                      checked={isNull}
                      onChange={(e) => set(p.key, e.target.checked ? null : Number(p.default))}
                    />
                    不限制（让模型自己决定）
                  </label>
                )}
              </>
            )}

            {p.type === 'bool' && (
              <label className="check" style={{ marginTop: 6 }}>
                <input type="checkbox" checked={Boolean(raw)} onChange={(e) => set(p.key, e.target.checked)} />
                {raw ? '开启' : '关闭'}
              </label>
            )}

            {p.help && <div className="help" style={{ marginTop: 6 }}>{p.help}</div>}
            {p.effect && <div className="hint-effect" style={{ marginTop: 4 }}>调参影响：{p.effect}</div>}
          </div>
        )
      })}
    </div>
  )
}
