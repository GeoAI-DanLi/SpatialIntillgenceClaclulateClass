import { useEffect, useMemo, useState } from 'react'
import { api } from '../api'
import { TeacherNotes } from '../components/TeacherNotes'
import { ChartCard } from '../components/Chart'
import type { ComparePayload, RunSummary } from '../types'
import { fmt } from '../types'

const PAIR_CHARTS = ['confusion', 'roc', 'boundary', 'pred_vs_true', 'residual_scatter', 'cluster_scatter', 'projection', 'learning_curve']

function label(value: unknown): string {
  if (value === null || value === undefined) return '—'
  if (typeof value === 'object') return JSON.stringify(value)
  return String(value)
}

export function ComparePage({ initialId, onOpenRun }: { initialId?: string | null; onOpenRun: (id: string) => void }) {
  const [runs, setRuns] = useState<RunSummary[]>([])
  const [aId, setAId] = useState(initialId || '')
  const [bId, setBId] = useState('')
  const [data, setData] = useState<ComparePayload | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  function chooseB(aId: string) {
    const a = runs.find((r) => r.id === aId)
    const same = runs.find((r) => r.id !== aId
      && (r.dataset_name === a?.dataset_name || r.algorithm_id === a?.algorithm_id))
    return (same || runs.find((r) => r.id !== aId))?.id || ''
  }

  useEffect(() => {
    if (initialId) setAId(initialId)
  }, [initialId])

  useEffect(() => {
    api.runs(80).then((r) => {
      setRuns(r.items)
      const first = initialId || r.items[0]?.id || ''
      setAId((cur) => cur || first)
      setBId((cur) => cur || (
        r.items.find((x) => x.id !== first
          && (x.dataset_name === r.items.find((y) => y.id === first)?.dataset_name
            || x.algorithm_id === r.items.find((y) => y.id === first)?.algorithm_id))?.id
        || r.items.find((x) => x.id !== first)?.id
        || ''
      ))
    }).catch((e) => setError(e.message))
  }, [initialId])

  useEffect(() => {
    if (aId && !bId) {
      const other = runs.find((x) => x.id !== aId)
      if (other) setBId(other.id)
    }
  }, [aId, bId, runs])

  async function compare() {
    if (!aId || !bId || aId === bId) {
      setError('请选择两次不同的实验。')
      return
    }
    setLoading(true)
    setError('')
    try {
      setData(await api.compare([aId, bId]))
    } catch (e: any) {
      setError(e.message)
      setData(null)
    } finally {
      setLoading(false)
    }
  }

  const pairs = useMemo(() => {
    if (!data) return []
    const [ra, rb] = data.runs
    return PAIR_CHARTS.map((id) => {
      const ca = ra.charts.find((c) => c.id === id)
      const cb = rb.charts.find((c) => c.id === id)
      return ca && cb ? { ca, cb } : null
    }).filter(Boolean) as { ca: any; cb: any }[]
  }, [data])

  return (
    <div>
      <div className="eyebrow">对照实验</div>
      <h1 className="page-title">把两次实验放在一起看</h1>
      <p className="page-sub">
        同一份数据、只改一个变量，差异才说明问题。对比指标、参数、错误样本与关键图表。
      </p>

      <TeacherNotes items={[
        '先问：这两次实验只差哪一个变量？如果差多个，结论就不干净。',
        '先看指标差，再看参数差；让学生判断哪一行是“噪声”，哪一行是“信号”。',
        '错误样本差异比总分更有讲头：同一批样本，为什么一个对一个错？',
        '最后追问：如果换一份数据，这个结论还成立吗？',
      ]} />

      <div className="card card-pad" style={{ marginTop: 20 }}>
        <div className="compare-picker">
          <label className="field">
            <span className="label">实验 A</span>
            <select className="select" value={aId}
                    onChange={(e) => { setAId(e.target.value); setBId(chooseB(e.target.value)); setData(null) }}>
              <option value="">选择…</option>
              {runs.map((r) => (
                <option key={r.id} value={r.id}>{r.algorithm_name} · {r.dataset_name} · {new Date(r.created_at).toLocaleString('zh-CN')}</option>
              ))}
            </select>
          </label>
          <label className="field">
            <span className="label">实验 B</span>
            <select className="select" value={bId} onChange={(e) => { setBId(e.target.value); setData(null) }}>
              <option value="">选择…</option>
              {runs.map((r) => (
                <option key={r.id} value={r.id}>{r.algorithm_name} · {r.dataset_name} · {new Date(r.created_at).toLocaleString('zh-CN')}</option>
              ))}
            </select>
          </label>
          <button className="btn btn-primary" onClick={compare} disabled={loading || !aId || !bId || aId === bId}>
            {loading ? '对比中…' : '开始对比'}
          </button>
        </div>
        {error && <div className="error-banner" style={{ marginTop: 10 }}>{error}</div>}
      </div>

      {data && (
        <>
          <div className="compare-heads">
            {data.runs.map((r, i) => (
              <div className="card card-pad compare-head" key={r.id}>
                <span className="chip chip-soft">{i === 0 ? 'A' : 'B'}</span>
                <h3>{r.algorithm.name}</h3>
                <div className="small muted">{r.dataset.name} · {r.config.n_train} 训练 / {r.config.n_test} 测试</div>
                <div className="compare-primary">
                  {fmt(r.metrics.primary.value, r.metrics.primary.format)}
                  <span>{r.metrics.primary.label}</span>
                </div>
                <button className="btn btn-quiet btn-sm" onClick={() => onOpenRun(r.id)}>打开完整结果 →</button>
              </div>
            ))}
          </div>

          {data.runs[0].algorithm.task !== data.runs[1].algorithm.task && (
            <div className="notice" style={{ marginTop: 12 }}>
              两次实验的任务不同（{data.runs[0].algorithm.task} vs {data.runs[1].algorithm.task}），
              指标口径不一致，不能直接判断谁更好；建议换成同任务的两次实验。
            </div>
          )}

          <div className="card card-pad" style={{ marginTop: 16 }}>
            <h3 className="section-title" style={{ fontSize: 16 }}>指标差异</h3>
            <div className="section-sub">B 相对 A 的变化；绿色表示更好，红色表示更差（仅对“越大越好”的指标标色）。</div>
            <div className="table-wrap">
              <table className="table">
                <thead><tr><th>指标</th><th style={{ textAlign: 'right' }}>A</th><th style={{ textAlign: 'right' }}>B</th><th style={{ textAlign: 'right' }}>变化</th></tr></thead>
                <tbody>
                  {data.metrics.map((m) => (
                    <tr key={m.key}>
                      <td>{m.label}</td>
                      <td className="num" style={{ textAlign: 'right' }}>{fmt(m.a, m.format)}</td>
                      <td className="num" style={{ textAlign: 'right' }}>{fmt(m.b, m.format)}</td>
                      <td className="num" style={{ textAlign: 'right', color: m.delta === null ? undefined : m.delta > 0 ? 'var(--green)' : m.delta < 0 ? 'var(--red)' : undefined }}>
                        {m.delta === null ? '—' : `${m.delta > 0 ? '+' : ''}${m.delta.toFixed(4)}`}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="card card-pad" style={{ marginTop: 16 }}>
            <h3 className="section-title" style={{ fontSize: 16 }}>参数差异</h3>
            <div className="table-wrap">
              <table className="table compact">
                <thead><tr><th>参数</th><th>A</th><th>B</th><th>是否变化</th></tr></thead>
                <tbody>
                  {data.params.map((p) => (
                    <tr key={p.key} style={p.changed ? { background: 'var(--amber-soft)' } : undefined}>
                      <td><span className="mono">{p.key}</span></td>
                      <td>{label(p.a)}</td>
                      <td>{label(p.b)}</td>
                      <td>{p.changed ? '✓ 变了' : '未变'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {data.errors.supported && (
            <div className="card card-pad" style={{ marginTop: 16 }}>
              <h3 className="section-title" style={{ fontSize: 16 }}>错误样本差异</h3>
              <div className="section-sub">同一批测试样本里，谁对谁错。</div>
              <div className="error-cols">
                <div><b>{data.errors.only_a.count}</b><span>只有 A 错</span></div>
                <div><b>{data.errors.only_b.count}</b><span>只有 B 错</span></div>
                <div><b>{data.errors.both_wrong.count}</b><span>两边都错</span></div>
                <div><b>{data.errors.both_right.count}</b><span>两边都对</span></div>
              </div>
              {data.errors.only_b.samples.length > 0 && (
                <div className="table-wrap" style={{ marginTop: 10 }}>
                  <table className="table compact">
                    <thead><tr><th>#</th><th>真实</th><th>B 预测</th><th>说明</th></tr></thead>
                    <tbody>
                      {data.errors.only_b.samples.map((s) => (
                        <tr key={String(s.index)}>
                          <td>{s.index}</td><td>{s.true}</td><td>{s.pred}</td><td>A 曾判对</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          {pairs.length > 0 && (
            <div style={{ marginTop: 16 }}>
              <h3 className="section-title" style={{ fontSize: 17, marginBottom: 10 }}>关键图表对照</h3>
              {pairs.map(({ ca, cb }) => (
                <div key={ca.id} className="compare-charts">
                  <div>
                    <div className="compare-tag">A · {data.runs[0].algorithm.name}</div>
                    <ChartCard chart={ca} />
                  </div>
                  <div>
                    <div className="compare-tag">B · {data.runs[1].algorithm.name}</div>
                    <ChartCard chart={cb} />
                  </div>
                </div>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  )
}
