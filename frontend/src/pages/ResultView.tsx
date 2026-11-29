import { useEffect, useMemo, useState } from 'react'
import type { ChartSpec, Diagnostic, RunResult, TableSpec } from '../types'
import { fmt } from '../types'
import { useMode } from '../mode'
import { TeacherNotes } from '../components/TeacherNotes'
import { ChartCard } from '../components/Chart'
import { CodeCard, PredictPanel, PredictionReviewCard, ShareButton, WorksheetCard } from '../components/ResultExtras'

function escapeHtml(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
}

function inline(s: string): string {
  return escapeHtml(s)
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/`(.+?)`/g, '<code>$1</code>')
}

function ProseBody({ body }: { body: string }) {
  const blocks = body.split('\n\n').filter((b) => b.trim())
  return (
    <>
      {blocks.map((b, i) => {
        const lines = b.split('\n').filter((l) => l.trim())
        if (lines.length > 0 && lines.every((l) => l.trim().startsWith('- '))) {
          return (
            <ul key={i}>
              {lines.map((l, j) => (
                <li key={j} dangerouslySetInnerHTML={{ __html: inline(l.trim().slice(2)) }} />
              ))}
            </ul>
          )
        }
        return <p key={i} dangerouslySetInnerHTML={{ __html: lines.map(inline).join('<br/>') }} />
      })}
    </>
  )
}

function levelLabel(level: string): string {
  return { error: '严重', warn: '注意', info: '提示', good: '良好' }[level] || '提示'
}

function DiagItem({ d, onAction }: { d: Diagnostic; onAction?: (overrides: Record<string, unknown>) => void }) {
  return (
    <div className={`diag ${d.level}`}>
      <div className="t">
        <span className="chip chip-soft tiny">{levelLabel(d.level)}</span>
        {d.title}
      </div>
      <div className="d">{d.detail}</div>
      {d.advice && (
        <div className="a">
          <strong>建议：</strong>
          {d.advice}
          {d.action && onAction && (
            <button className="btn btn-ghost btn-sm" style={{ marginTop: 8, width: '100%' }}
                    onClick={() => onAction({ [d.action!.param]: d.action!.value })}>
              {d.action.label}
            </button>
          )}
        </div>
      )}
    </div>
  )
}

function OutputTable({ t }: { t: TableSpec }) {
  if (t.kind === 'text') {
    return (
      <div className="output-block" style={{ gridColumn: '1 / -1' }}>
        <h4>{t.title}</h4>
        <pre className="rule-text">{t.rows.map((r) => String(r.line ?? '')).join('\n')}</pre>
        {t.note && <p className="tiny muted">{t.note}</p>}
      </div>
    )
  }
  return (
    <div className="output-block" style={{ gridColumn: t.columns.length > 4 ? '1 / -1' : undefined }}>
      <div className="row" style={{ justifyContent: 'space-between', alignItems: 'baseline' }}>
        <h4>{t.title}</h4>
        <span className="tiny faint">{t.rows.length} 行</span>
      </div>
      <div className="table-wrap">
        <table className="table compact">
          <thead>
            <tr>
              {t.columns.map((c) => (
                <th key={c.key} style={{ textAlign: c.align || 'left' }}>{c.label}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {t.rows.map((row, i) => (
              <tr key={i}>
                {t.columns.map((c) => (
                  <td key={c.key} style={{ textAlign: c.align || 'left' }}
                      className={c.align === 'right' ? 'num' : ''}>
                    {row[c.key] === null || row[c.key] === undefined ? '—' : String(row[c.key])}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {t.note && <p className="tiny muted" style={{ marginTop: 6 }}>{t.note}</p>}
    </div>
  )
}

type Tab = 'advanced' | 'model' | 'data'

export function ResultView({
  result,
  onRerun,
  onEditParams,
  onOpenKnowledge,
  onAskAI,
  onRerunWith,
  readOnly = false,
  reportBase,
  compact = false,
}: {
  result: RunResult
  onRerun?: () => void
  onEditParams?: () => void
  onOpenKnowledge?: (id: string) => void
  onAskAI?: (runId: string) => void
  onRerunWith?: (overrides: Record<string, unknown>) => void
  readOnly?: boolean
  reportBase?: string
  compact?: boolean
}) {
  const { explanation, metrics, config, timing } = result
  const level = explanation.diagnostics[0]?.level || 'info'
  const cards = metrics.cards.filter((c) => c.value !== null)
  const [tab, setTab] = useState<Tab>(() => {
    const t = new URLSearchParams(window.location.search).get('tab')
    return t === 'model' || t === 'data' || t === 'advanced' ? (t as Tab) : 'advanced'
  })
  const { teacher, presenting } = useMode()
  const [reveal, setReveal] = useState(teacher && !readOnly ? 0 : 9)
  const [showDiag, setShowDiag] = useState(true)

  useEffect(() => {
    setReveal(teacher && !readOnly ? 0 : 9)
  }, [teacher, readOnly, result.id])

  useEffect(() => {
    document.body.classList.toggle('show-diag', presenting && showDiag)
    return () => { document.body.classList.remove('show-diag') }
  }, [showDiag, presenting])

  useEffect(() => {
    const onReveal = (e: Event) => {
      const delta = Number((e as CustomEvent).detail) || 0
      setReveal((r) => Math.max(0, Math.min(3, r + delta)))
    }
    const onDiag = () => {
      setShowDiag((v) => {
        if (!v) setReveal((r) => Math.max(r, 2))
        return !v
      })
    }
    window.addEventListener('mlstudio:reveal', onReveal)
    window.addEventListener('mlstudio:diag', onDiag)
    return () => {
      window.removeEventListener('mlstudio:reveal', onReveal)
      window.removeEventListener('mlstudio:diag', onDiag)
    }
  }, [])

  const charts = useMemo(() => {
    const order = [
      'confusion', 'roc', 'pr', 'importance', 'class_distribution', 'learning_curve', 'boundary',
      'pred_vs_true', 'residual_hist', 'residual_scatter', 'cluster_scatter', 'elbow',
      'projection', 'pca_variance', 'pca_cumulative',
    ]
    return [...result.charts].sort((a, b) => {
      const ia = order.indexOf(a.id)
      const ib = order.indexOf(b.id)
      return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib)
    })
  }, [result.charts])

  const bySection = (s: string) => charts.filter((c: ChartSpec) => (c.section || 'core') === s)
  const tables = result.tables?.items || []
  const tablesOf = (g: string) => tables.filter((t) => t.group === g)

  const coreCharts = bySection('core')
  const advancedCharts = bySection('advanced')
  const modelCharts = bySection('model')
  const dataCharts = bySection('data')

  const tabs: { key: Tab; label: string; count: number }[] = [
    { key: 'advanced', label: '进阶评估', count: advancedCharts.length + tablesOf('evaluation').length },
    { key: 'model', label: '模型内部', count: modelCharts.length + tablesOf('model').length },
    { key: 'data', label: '数据与预测', count: dataCharts.length + tablesOf('data').length },
  ]

  const activeCharts = tab === 'advanced' ? advancedCharts : tab === 'model' ? modelCharts : dataCharts
  const activeTables =
    tab === 'advanced' ? tablesOf('evaluation') : tab === 'model' ? tablesOf('model') : tablesOf('data')

  return (
    <div>
      <div className="result-head">
        <div>
          <div className="eyebrow">实验结果</div>
          <h1 className="page-title" style={{ fontSize: 28 }}>
            {result.algorithm.name} · {result.dataset.name}
          </h1>
          <div className="muted small">
            训练 {config.n_train} 条 / 测试 {config.n_test} 条 · {config.cv_k} 折交叉验证 · 训练耗时{' '}
            {timing.fit_ms} ms · 总耗时 {timing.total_ms} ms
          </div>
        </div>
        {!compact && (
          <div className="row present-hide">
            {!readOnly && onAskAI && (
              <button className="btn btn-ghost btn-sm" onClick={() => onAskAI(result.id)}>
                AI 讲解
              </button>
            )}
            <a className="btn btn-ghost btn-sm"
               href={`${reportBase || `/api/experiments/${result.id}/report`}?format=html`}
               target="_blank" rel="noreferrer">
              导出 HTML
            </a>
            <a className="btn btn-ghost btn-sm"
               href={`${reportBase || `/api/experiments/${result.id}/report`}?format=docx`}>
              导出 Word
            </a>
            {!readOnly && <ShareButton result={result} />}
            {!readOnly && onEditParams && (
              <button className="btn btn-ghost btn-sm" onClick={onEditParams}>改参数</button>
            )}
            {!readOnly && onRerun && (
              <button className="btn btn-primary btn-sm" onClick={onRerun}>再跑一次</button>
            )}
          </div>
        )}
      </div>

      {teacher && !compact && !readOnly && (
        <div className="reveal-bar">
          <span className="chip chip-soft tiny">逐步展开 {Math.min(reveal, 3)} / 3</span>
          <button className="btn btn-ghost btn-sm" onClick={() => setReveal((r) => Math.min(3, r + 1))}>
            下一步 →
          </button>
          <button className="btn btn-quiet btn-sm" onClick={() => setReveal(3)}>显示全部</button>
          <button className="btn btn-quiet btn-sm" onClick={() => setReveal(0)}>回到指标</button>
          <span className="tiny faint">← / → 切换</span>
        </div>
      )}

      {!readOnly && <TeacherNotes items={[
        `先读结论：「${explanation.headline}」。问学生：这个判断的依据是什么？`,
        `训练集 ${fmt(metrics.details?.train_score, 'percent')} / 测试集 ${fmt(metrics.primary.value, metrics.primary.format)}：先让学生解释差距，再展开图。`,
        explanation.diagnostics[0]
          ? `第一条诊断「${explanation.diagnostics[0].title}」：先别给建议，问学生看到了什么证据。`
          : '这次没有触发风险诊断：追问“没有风险”是否等于“模型可靠”。',
        '按 → 逐张展开图表；让学生先描述图，再解释原因。',
        '最后点一次「建议重跑」或去对照实验，只改一个变量验证判断。',
      ]} />}

      <div className={`headline ${level}`} style={{ marginTop: 18 }}>
        <h2>{explanation.headline}</h2>
        <p>{explanation.summary}</p>
      </div>

      <div className="metric-grid" style={{ marginTop: 18 }}>
        {cards.map((c, i) => (
          <div className={`metric${i === 0 ? ' primary' : ''}`} key={c.key}>
            <div className="v">{fmt(c.value, c.format)}</div>
            <div className="l">{c.label}</div>
            {c.hint && <div className="h">{c.hint}</div>}
          </div>
        ))}
      </div>

      {result.prediction_review && (!teacher || reveal >= 1) && (
        <div style={{ marginTop: 16 }} className="student-only">
          <PredictionReviewCard review={result.prediction_review} />
        </div>
      )}

      <div className="result-layout" style={{ marginTop: 20 }}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          {(!teacher || reveal >= 1) && (
            <div className="chart-grid">
              {coreCharts.map((c) => (
                <ChartCard key={c.id} chart={c} />
              ))}
            </div>
          )}

          {(!teacher || reveal >= 2) && (
          <div className="card card-pad">
            <div className="output-head">
              <div>
                <h3 className="section-title" style={{ fontSize: 17 }}>更多输出</h3>
                <div className="section-sub" style={{ marginBottom: 0 }}>
                  {result.model?.estimator} 能提供的诊断图表、模型内部结构与数据明细，按类分组。
                </div>
              </div>
              <div className="seg">
                {tabs.map((t) => (
                  <button key={t.key} className={tab === t.key ? 'active' : ''} onClick={() => setTab(t.key)}
                          disabled={t.count === 0}>
                    {t.label} <span className="faint">{t.count}</span>
                  </button>
                ))}
              </div>
            </div>

            {activeCharts.length > 0 && (
              <div className="chart-grid" style={{ marginTop: 14 }}>
                {activeCharts.map((c) => (
                  <ChartCard key={c.id} chart={c} />
                ))}
              </div>
            )}

            {activeTables.length > 0 && (
              <div className="output-tables">
                {activeTables.map((t) => (
                  <OutputTable key={t.id} t={t} />
                ))}
              </div>
            )}

            {activeCharts.length === 0 && activeTables.length === 0 && (
              <p className="muted small" style={{ marginTop: 10 }}>这一类没有额外输出。</p>
            )}
          </div>
          )}

          {!readOnly && (!teacher || reveal >= 2) && <PredictPanel result={result} />}
          {!readOnly && (!teacher || reveal >= 2) && <CodeCard result={result} />}

          {(!teacher || reveal >= 3) && (
          <div className="card card-pad prose">
            <h3 className="section-title">解读</h3>
            <div className="section-sub">不是只给你一个分数，而是告诉你这个分数从哪来、能不能信。</div>
            {explanation.sections.map((s) => (
              <div key={s.title}>
                <h4>{s.title}</h4>
                <ProseBody body={s.body} />
              </div>
            ))}
          </div>
          )}

          {!readOnly && (!teacher || reveal >= 3) && (
            <div className="student-only"><WorksheetCard result={result} /></div>
          )}
        </div>

        {(!teacher || reveal >= 2) && (
        <aside className="result-side">
          {showDiag && (
          <div className="card card-pad">
            <h3 className="section-title" style={{ fontSize: 15 }}>诊断</h3>
            <div className="section-sub" style={{ marginBottom: 10 }}>按严重程度排序，每条都带证据。按 D 可隐藏。</div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              {explanation.diagnostics.length === 0 && (
                <p className="muted small">没有触发任何风险规则，结果在统计上可以接受。</p>
              )}
              {explanation.diagnostics.map((d) => (
                <DiagItem key={d.id} d={d} onAction={readOnly ? undefined : onRerunWith} />
              ))}
            </div>
          </div>
          )}

          <div className="card card-pad">
            <h3 className="section-title" style={{ fontSize: 15 }}>模型信息</h3>
            <div className="kv" style={{ marginTop: 8 }}>
              <span>估计器</span><b>{result.model?.estimator || '—'}</b>
              <span>输入特征</span><b>{result.model?.n_features_in ?? '—'}</b>
              {result.model?.hidden_layers && (
                <><span>网络结构</span><b>{result.model.hidden_layers.join(' → ')}</b></>
              )}
              {result.model?.n_iter !== undefined && (<><span>迭代次数</span><b>{result.model.n_iter}</b></>)}
              {result.model?.depth !== undefined && (<><span>树深度</span><b>{result.model.depth}</b></>)}
              {result.model?.leaves !== undefined && (<><span>叶子数</span><b>{result.model.leaves}</b></>)}
              {result.model?.n_support !== undefined && (<><span>支持向量</span><b>{result.model.n_support}</b></>)}
              {result.model?.inertia !== undefined && (<><span>簇内平方和</span><b>{Number(result.model.inertia).toFixed(2)}</b></>)}
              {result.model?.n_components !== undefined && (<><span>输出维度</span><b>{result.model.n_components}</b></>)}
            </div>
          </div>

          <div className="card card-pad">
            <h3 className="section-title" style={{ fontSize: 15 }}>下一步</h3>
            <ol style={{ margin: '10px 0 0', paddingLeft: 18 }}>
              {explanation.next_steps.map((s, i) => (
                <li key={i} className="small" style={{ margin: '4px 0', color: 'var(--ink-2)' }}>{s}</li>
              ))}
            </ol>
          </div>

          <div className="card card-pad">
            <h3 className="section-title" style={{ fontSize: 15 }}>本次配置</h3>
            <div className="small" style={{ display: 'flex', flexDirection: 'column', gap: 6, marginTop: 8 }}>
              {Object.entries(config.params).map(([k, v]) => (
                <div key={k} style={{ display: 'flex', justifyContent: 'space-between', gap: 10 }}>
                  <span className="muted mono">{k}</span>
                  <span className="mono">{v === null ? '不限制' : String(v)}</span>
                </div>
              ))}
              <div style={{ borderTop: '1px dashed var(--line)', marginTop: 4, paddingTop: 6 }} className="muted">
                标准化 {config.preprocessing.scaling} · 缺失 {config.preprocessing.missing} · 种子 {config.preprocessing.seed}
              </div>
            </div>
            {onOpenKnowledge && result.algorithm.knowledge_id && (
              <button className="btn btn-ghost btn-sm" style={{ marginTop: 12, width: '100%' }}
                      onClick={() => onOpenKnowledge(result.algorithm.knowledge_id)}>
                看 {result.algorithm.name} 的原理讲解
              </button>
            )}
          </div>

          {explanation.param_notes.length > 0 && (
            <div className="card card-pad">
              <h3 className="section-title" style={{ fontSize: 15 }}>参数在做什么</h3>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 10, marginTop: 8 }}>
                {explanation.param_notes.map((p) => (
                  <div key={p.key}>
                    <div className="small" style={{ fontWeight: 600 }}>
                      {p.label} = <span className="mono">{p.value}</span>
                    </div>
                    <div className="tiny muted" style={{ lineHeight: 1.6 }}>{p.text}</div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </aside>
        )}
      </div>
    </div>
  )
}
