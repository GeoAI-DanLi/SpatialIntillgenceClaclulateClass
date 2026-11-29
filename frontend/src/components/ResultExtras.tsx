import { useEffect, useMemo, useState } from 'react'
import { api } from '../api'
import type { PredictResult, PredictSchema, RunResult } from '../types'

export function PredictionReviewCard({ review }: { review: NonNullable<RunResult['prediction_review']> }) {
  const bucketText = review.bucket_hit ? '猜对了' : '猜偏了'
  const overfitText =
    review.overfit_hit === null ? '未猜' : review.overfit_hit ? '过拟合判断正确' : '过拟合判断错误'
  return (
    <div className="card card-pad">
      <h3 className="section-title" style={{ fontSize: 16 }}>先猜后验</h3>
      <div className="section-sub">运行前的预测和真实结果对比——差异越大，越值得回看解释。</div>
      <div className="predict-review">
        <div>
          <div className="tiny faint">你猜的测试得分区间</div>
          <div className={`pr-value ${review.bucket_hit ? 'ok' : 'miss'}`}>{review.given_bucket || '未填'}</div>
        </div>
        <div>
          <div className="tiny faint">实际得分区间</div>
          <div className="pr-value">{review.actual_bucket || '—'}</div>
        </div>
        <div>
          <div className="tiny faint">判断</div>
          <div className={`pr-value ${review.bucket_hit ? 'ok' : 'miss'}`}>{bucketText}</div>
        </div>
        <div>
          <div className="tiny faint">过拟合</div>
          <div className={`pr-value ${review.overfit_hit === false ? 'miss' : 'ok'}`}>{overfitText}</div>
        </div>
        <div>
          <div className="tiny faint">把握程度</div>
          <div className="pr-value">{review.confidence} / 5</div>
        </div>
      </div>
      {review.note && <p className="small muted" style={{ marginTop: 8 }}>你的理由：{review.note}</p>}
      <p className="small" style={{ marginTop: 8 }}>
        {review.bucket_hit
          ? '区间猜对了。再试着解释：为什么是这个水平？哪个指标最能支撑你的判断？'
          : '区间没猜中。先别急着看答案，回到混淆矩阵和诊断，找出你漏掉的信号。'}
        {review.gap !== null && review.gap !== undefined && (
          <> 训练/测试差距 {Math.abs(review.gap * 100).toFixed(1)} 个百分点。</>
        )}
      </p>
    </div>
  )
}

export function WorksheetCard({ result }: { result: RunResult }) {
  const [text, setText] = useState(result.worksheet || '')
  const [status, setStatus] = useState('')
  const [saving, setSaving] = useState(false)

  async function save() {
    setSaving(true)
    setStatus('')
    try {
      await api.saveWorksheet(result.id, text)
      setStatus('已保存，会写进导出报告')
    } catch (e: any) {
      setStatus(`保存失败：${e.message}`)
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="card card-pad">
      <h3 className="section-title" style={{ fontSize: 16 }}>实验任务单</h3>
      <div className="section-sub">按顺序写下观察与追问，再点保存；导出报告时会带上。</div>
      <div className="worksheet-prompts">
        <div>① 训练集和测试集差多少？这个差距说明什么？</div>
        <div>② 最容易被认错的是哪一类？为什么？</div>
        <div>③ 如果改一个参数，你预测会发生什么？</div>
      </div>
      <textarea
        className="textarea"
        rows={5}
        value={text}
        placeholder="例如：训练 0.98、测试 0.92，差 6 个百分点，还不算过拟合；versicolor 最常被认成 virginica……"
        onChange={(e) => setText(e.target.value)}
      />
      <div className="row" style={{ marginTop: 10 }}>
        <button className="btn btn-primary btn-sm" onClick={save} disabled={saving}>
          {saving ? '保存中…' : '保存任务单'}
        </button>
        {status && <span className="small muted">{status}</span>}
      </div>
    </div>
  )
}

export function PredictPanel({ result }: { result: RunResult }) {
  const [schema, setSchema] = useState<PredictSchema | null>(null)
  const [values, setValues] = useState<Record<string, string>>({})
  const [single, setSingle] = useState<PredictResult | null>(null)
  const [batch, setBatch] = useState<PredictResult | null>(null)
  const [csv, setCsv] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    api.predictSchema(result.id).then((s) => {
      setSchema(s)
      const init: Record<string, string> = {}
      s.features.forEach((f) => {
        init[f.name] = f.kind === 'numeric' ? String(f.mean ?? f.min ?? 0) : (f.options[0] || '')
      })
      setValues(init)
    }).catch((e) => setError(e.message))
  }, [result.id])

  const header = useMemo(() => (schema ? schema.features.map((f) => f.name).join(',') : ''), [schema])

  async function predictOne() {
    setLoading(true)
    setError('')
    try {
      setSingle(await api.predict(result.id, { rows: [values] }))
    } catch (e: any) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  async function predictBatch() {
    setLoading(true)
    setError('')
    try {
      setBatch(await api.predict(result.id, { csv_text: csv }))
    } catch (e: any) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  if (!schema) return null
  if (!schema.has_model) {
    return (
      <div className="card card-pad">
        <h3 className="section-title" style={{ fontSize: 16 }}>用这个模型预测</h3>
        <p className="small muted" style={{ marginTop: 8 }}>
          这条记录生成于旧版本，没有保存模型文件。重新跑一次实验即可启用预测。
        </p>
      </div>
    )
  }

  return (
    <div className="card card-pad">
      <h3 className="section-title" style={{ fontSize: 16 }}>用这个模型预测</h3>
      <div className="section-sub">改一改特征值，看看模型会怎么判；也可以粘贴一批 CSV 批量预测。</div>

      <div className="predict-grid">
        {schema.features.map((f) => (
          <label className="field" key={f.name}>
            <span className="label">{f.name}</span>
            {f.kind === 'numeric' ? (
              <input
                className="input"
                type="number"
                value={values[f.name] ?? ''}
                step="any"
                onChange={(e) => setValues({ ...values, [f.name]: e.target.value })}
              />
            ) : (
              <>
                <input
                  className="input"
                  list={`opts-${f.name}`}
                  value={values[f.name] ?? ''}
                  onChange={(e) => setValues({ ...values, [f.name]: e.target.value })}
                />
                <datalist id={`opts-${f.name}`}>
                  {f.options.map((o) => <option key={o} value={o} />)}
                </datalist>
              </>
            )}
          </label>
        ))}
      </div>
      <div className="row" style={{ marginTop: 12 }}>
        <button className="btn btn-primary btn-sm" onClick={predictOne} disabled={loading}>
          {loading ? '预测中…' : '预测这一条'}
        </button>
        {single && (
          <span className="predict-answer">
            预测：<b>{String(single.predictions[0]?.prediction)}</b>
            {single.predictions[0]?.probability !== undefined && (
              <span className="muted"> · 置信度 {(single.predictions[0].probability! * 100).toFixed(1)}%</span>
            )}
          </span>
        )}
      </div>

      <details style={{ marginTop: 16 }}>
        <summary className="small" style={{ cursor: 'pointer' }}>批量预测（粘贴 CSV）</summary>
        <p className="help" style={{ marginTop: 8 }}>第一行是表头，必须包含这些列：{header}</p>
        <textarea className="textarea" rows={4} value={csv} onChange={(e) => setCsv(e.target.value)}
                  placeholder={`${header}\n...`} />
        <button className="btn btn-ghost btn-sm" style={{ marginTop: 8 }} onClick={predictBatch} disabled={loading || !csv.trim()}>
          批量预测
        </button>
        {batch && (
          <div className="table-wrap" style={{ marginTop: 10 }}>
            <table className="table compact">
              <thead><tr><th>#</th><th>预测</th><th>置信度</th></tr></thead>
              <tbody>
                {batch.predictions.map((p, i) => (
                  <tr key={i}>
                    <td>{i + 1}</td>
                    <td>{String(p.prediction)}</td>
                    <td className="num">{p.probability !== undefined ? `${(p.probability * 100).toFixed(1)}%` : '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </details>

      {error && <div className="error-banner" style={{ marginTop: 10 }}>{error}</div>}
    </div>
  )
}

export function CodeCard({ result }: { result: RunResult }) {
  const [code, setCode] = useState('')
  const [open, setOpen] = useState(false)
  const [copied, setCopied] = useState(false)

  async function load() {
    setOpen((v) => !v)
    if (!code) {
      try {
        const r = await api.code(result.id)
        setCode(r.code)
      } catch (e: any) {
        setCode(`# 生成失败：${e.message}`)
      }
    }
  }

  return (
    <div className="card card-pad">
      <div className="row" style={{ justifyContent: 'space-between' }}>
        <div>
          <h3 className="section-title" style={{ fontSize: 16 }}>等价的 sklearn 代码</h3>
          <div className="section-sub" style={{ marginBottom: 0 }}>把页面上的操作翻译成代码，方便迁移到自己的项目。</div>
        </div>
        <button className="btn btn-ghost btn-sm" onClick={load}>{open ? '收起' : '查看代码'}</button>
      </div>
      {open && (
        <>
          <div className="row" style={{ marginTop: 10 }}>
            <button className="btn btn-quiet btn-sm" onClick={async () => {
              try {
                await navigator.clipboard.writeText(code)
                setCopied(true)
                setTimeout(() => setCopied(false), 1500)
              } catch { /* ignore */ }
            }}>
              {copied ? '已复制' : '复制代码'}
            </button>
            <span className="tiny faint">需要把 your_data.csv 换成本地路径</span>
          </div>
          <pre className="code-block">{code}</pre>
        </>
      )}
    </div>
  )
}

export function ShareButton({ result }: { result: RunResult }) {
  const [link, setLink] = useState('')
  const [error, setError] = useState('')
  const [open, setOpen] = useState(false)

  async function create() {
    setOpen(true)
    setError('')
    if (link) return
    try {
      const r = await api.share(result.id)
      setLink(`${window.location.origin}/#/share/${r.token}`)
    } catch (e: any) {
      setError(e.message)
    }
  }

  return (
    <>
      <button className="btn btn-ghost btn-sm" onClick={create}>分享</button>
      {open && (
        <div className="modal-mask" onClick={() => setOpen(false)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <h3 className="section-title" style={{ fontSize: 17 }}>分享这次实验</h3>
            <p className="small muted" style={{ marginTop: 6 }}>
              生成只读链接，学生不需要登录、也不受浏览器会话限制；链接里只有结果，不包含原始数据文件。
            </p>
            {error && <div className="error-banner">{error}</div>}
            {link ? (
              <>
                <input className="input" readOnly value={link} onFocus={(e) => e.target.select()} />
                <div className="row" style={{ marginTop: 10 }}>
                  <button className="btn btn-primary btn-sm" onClick={async () => {
                    try { await navigator.clipboard.writeText(link) } catch { /* ignore */ }
                  }}>复制链接</button>
                  <a className="btn btn-ghost btn-sm" href={link} target="_blank" rel="noreferrer">打开预览</a>
                </div>
              </>
            ) : (
              <p className="small muted" style={{ marginTop: 10 }}>生成中…</p>
            )}
            <button className="btn btn-quiet btn-sm" style={{ marginTop: 12 }} onClick={() => setOpen(false)}>关闭</button>
          </div>
        </div>
      )}
    </>
  )
}
