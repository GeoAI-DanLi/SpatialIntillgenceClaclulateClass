import { useEffect, useState } from 'react'
import { api } from '../api'
import { TeacherNotes } from '../components/TeacherNotes'
import type { RunResult, RunSummary } from '../types'
import { TASK_LABEL, fmt } from '../types'
import { ResultView } from './ResultView'

export function HistoryPage({
  onOpenKnowledge,
  initialRunId,
  onAskAI,
  onCompare,
}: {
  onOpenKnowledge: (id: string) => void
  initialRunId?: string | null
  onAskAI?: (runId: string) => void
  onCompare?: (runId: string) => void
}) {
  const [runs, setRuns] = useState<RunSummary[]>([])
  const [detail, setDetail] = useState<RunResult | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)

  const refresh = () => {
    setLoading(true)
    api
      .runs()
      .then((r) => setRuns(r.items))
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }

  useEffect(refresh, [])

  useEffect(() => {
    if (initialRunId) open(initialRunId)
  }, [initialRunId])

  async function open(id: string) {
    setError('')
    if (window.location.hash !== `#/history/${id}`) {
      window.location.hash = `#/history/${id}`
    }
    try {
      setDetail(await api.runDetail(id))
    } catch (e: any) {
      setError(e.message)
    }
  }

  async function remove(id: string) {
    if (!window.confirm('删除这条实验记录？对应的报告也会一起删除。')) return
    try {
      await api.deleteRun(id)
      setRuns((r) => r.filter((x) => x.id !== id))
      if (detail?.id === id) setDetail(null)
    } catch (e: any) {
      setError(e.message)
    }
  }

  async function rerunWith(overrides: Record<string, unknown>) {
    if (!detail) return
    try {
      const next = await api.rerun(detail.id, overrides)
      setDetail(next)
      refresh()
    } catch (e: any) {
      setError(e.message)
    }
  }

  if (detail) {
    return (
      <div>
        <button className="btn btn-ghost btn-sm present-hide" onClick={() => {
          setDetail(null)
          window.location.hash = '#/history'
        }}>← 返回历史列表</button>
        <div style={{ marginTop: 18 }}>
          <ResultView result={detail} onOpenKnowledge={onOpenKnowledge} onAskAI={onAskAI}
                      onRerunWith={rerunWith} />
        </div>
      </div>
    )
  }

  return (
    <div>
      <div className="row" style={{ justifyContent: 'space-between', alignItems: 'flex-end' }}>
        <div>
          <div className="eyebrow">实验历史</div>
          <h1 className="page-title">回看每一次尝试</h1>
          <p className="page-sub">参数、指标、图表与解读都完整保存，可以随时复现或导出成报告。</p>
        </div>
        <button className="btn btn-ghost btn-sm" onClick={refresh}>刷新</button>
      </div>

      <TeacherNotes items={[
        '先让学生复述：这次实验想验证什么？只改了什么？',
        '点开一次记录，先读结论与诊断，再让学生解释训练/测试差距。',
        '用「对比」把两次只差一个参数的实验并排，问：差异能说明因果吗？',
        '最后让学生用「分享」把结果发给自己，课后复现。',
      ]} />

      {error && <div className="error-banner">{error}</div>}

      <div className="card" style={{ marginTop: 22, overflow: 'hidden' }}>
        {loading && <div className="empty">加载中…</div>}
        {!loading && !error && runs.length === 0 && (
          <div className="empty">
            <div className="icon">◇</div>
            <div>还没有实验记录。去工作台跑一次吧。</div>
          </div>
        )}
        {runs.map((r) => (
          <div className="run-row" key={r.id} onClick={() => open(r.id)}>
            <div>
              <div className="t">
                {r.algorithm_name} <span className="faint">·</span> {r.dataset_name}
              </div>
              <div className="s">
                {TASK_LABEL[r.task]} · {new Date(r.created_at).toLocaleString('zh-CN')} · {r.duration_ms} ms
              </div>
            </div>
            <div className="s" style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
              {r.summary.headline}
            </div>
            <div className="run-score">
              {fmt(r.summary.primary_value ?? null, r.summary.primary_format || 'number')}
              <div className="tiny faint" style={{ fontFamily: 'var(--sans)', fontWeight: 400 }}>
                {r.summary.primary_label}
              </div>
            </div>
            <div className="row" onClick={(e) => e.stopPropagation()}>
              {onCompare && (
                <button className="btn btn-quiet btn-sm" onClick={() => onCompare(r.id)}>对比</button>
              )}
              <a className="btn btn-quiet btn-sm" href={api.reportUrl(r.id, 'html')} target="_blank" rel="noreferrer">HTML</a>
              <a className="btn btn-quiet btn-sm" href={api.reportUrl(r.id, 'docx')}>Word</a>
              <button className="btn btn-quiet btn-sm" onClick={() => remove(r.id)}>删除</button>
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}
