import { useEffect, useMemo, useState } from 'react'
import { api } from '../api'
import { TeacherNotes } from '../components/TeacherNotes'
import { DataTableEditor } from '../components/DataTableEditor'
import { ParamForm } from '../components/ParamForm'
import { StepRail } from '../components/StepRail'
import { ResultView } from './ResultView'
import type {
  Algorithm,
  DatasetMeta,
  PreprocessConfig,
  RunResult,
  SampleInfo,
  SyntheticPreset,
  Task,
} from '../types'
import { TASK_LABEL, fmt } from '../types'

const STEPS = [
  { label: '数据', hint: '选数据、认列' },
  { label: '算法', hint: '选算法、调参' },
  { label: '结果', hint: '看指标、读解释' },
]

const TASK_HINT: Record<Task, string> = {
  classification: '标签是离散类别，例如“是/否”“品种”。',
  regression: '标签是连续数值，例如价格、分数。',
  clustering: '没有标签，按相似度把样本分成几团。',
  reduction: '没有标签，把高维数据压到二维便于观察。',
}

function inferTask(ds: DatasetMeta, target: string): Task {
  const col = ds.profile.columns.find((c) => c.name === target)
  if (!col) return 'classification'
  if (col.kind === 'numeric' && col.unique > 12) return 'regression'
  return 'classification'
}

function ColTypeTag({ kind }: { kind: string }) {
  return <span className="chip chip-slate tiny">{kind === 'numeric' ? '数值' : '类别'}</span>
}

export function Workbench({
  active = true,
  pendingAlgorithm,
  onConsumePending,
  onOpenKnowledge,
  onRunComplete,
  onAskAI,
}: {
  active?: boolean
  pendingAlgorithm: string | null
  onConsumePending: () => void
  onOpenKnowledge: (id: string) => void
  onRunComplete?: (runId: string) => void
  onAskAI?: (runId: string) => void
}) {
  const [algorithms, setAlgorithms] = useState<Algorithm[]>([])
  const [samples, setSamples] = useState<SampleInfo[]>([])
  const [presets, setPresets] = useState<SyntheticPreset[]>([])

  const [step, setStep] = useState(0)
  const [maxStep, setMaxStep] = useState(0)

  const [dataset, setDataset] = useState<DatasetMeta | null>(null)
  const [task, setTask] = useState<Task>('classification')
  const [target, setTarget] = useState<string>('')
  const [features, setFeatures] = useState<string[]>([])

  const [pre, setPre] = useState<PreprocessConfig>({
    missing: 'median',
    scaling: 'standard',
    test_size: 0.25,
    cv: 5,
    seed: 42,
  })

  const [algo, setAlgo] = useState<Algorithm | null>(null)
  const [params, setParams] = useState<Record<string, unknown>>({})

  const [result, setResult] = useState<RunResult | null>(null)

  useEffect(() => {
    if (!active) return
    const onStep = (e: Event) => {
      const delta = Number((e as CustomEvent).detail) || 0
      setStep((s) => {
        if (delta > 0) {
          if (s >= 2) return s
          if (s === 1 && !result) return s
          return s + 1
        }
        return Math.max(0, s - 1)
      })
    }
    window.addEventListener('mlstudio:step', onStep)
    return () => window.removeEventListener('mlstudio:step', onStep)
  }, [active, result])
  const [loadingDataset, setLoadingDataset] = useState(false)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState('')
  const [sourceTab, setSourceTab] = useState<'sample' | 'synthetic' | 'upload' | 'paste' | 'table' | 'library'>('sample')
  const [library, setLibrary] = useState<{ id: string; name: string; n_rows: number; n_cols: number; created_at: string }[]>([])
  const [prediction, setPrediction] = useState<{ bucket: string; overfit: string; confidence: number; note: string }>({
    bucket: '', overfit: '', confidence: 3, note: '',
  })

  // 合成数据参数
  const [synPreset, setSynPreset] = useState('blobs')
  const [synN, setSynN] = useState(300)
  const [synFeatures, setSynFeatures] = useState(2)
  const [synClasses, setSynClasses] = useState(3)
  const [synNoise, setSynNoise] = useState(0.6)
  const [pasteText, setPasteText] = useState('')
  const [pasteName, setPasteName] = useState('粘贴数据')
  const [tableCols, setTableCols] = useState<string[]>(['x', 'y', 'label'])
  const [tableRows, setTableRows] = useState<string[][]>([
    ['1.2', '3.4', 'A'],
    ['2.1', '2.9', 'A'],
    ['6.4', '5.1', 'B'],
    ['7.0', '4.6', 'B'],
  ])

  useEffect(() => {
    api.algorithms().then((r) => setAlgorithms(r.items)).catch((e) => setError(String(e.message)))
    api.samples().then((r) => setSamples(r.items)).catch(() => undefined)
    api.presets().then((r) => setPresets(r.items)).catch(() => undefined)
  }, [])

  useEffect(() => {
    if (sourceTab === 'library') {
      api.datasets().then((r) => setLibrary(r.items)).catch(() => undefined)
    }
  }, [sourceTab])

  function applyDataset(ds: DatasetMeta) {
    setDataset(ds)
    const cols = ds.profile.columns.map((c) => c.name)
    const guessed = ds.suggested_target && cols.includes(ds.suggested_target) ? ds.suggested_target : cols[0]
    setTarget(guessed || '')
    const t = ds.suggested_task || (guessed ? inferTask(ds, guessed) : 'classification')
    setTask(t)
    setFeatures(t === 'clustering' || t === 'reduction' ? cols : cols.filter((c) => c !== guessed))
    setResult(null)
    setStep(0)
    setMaxStep(0)
  }

  async function loadSample(key: string) {
    setError('')
    setLoadingDataset(true)
    try {
      applyDataset(await api.fromSample(key))
    } catch (e: any) {
      setError(e.message)
    } finally {
      setLoadingDataset(false)
    }
  }

  async function loadSynthetic() {
    setError('')
    setLoadingDataset(true)
    try {
      applyDataset(
        await api.fromSynthetic({
          preset: synPreset,
          n_samples: synN,
          n_features: synFeatures,
          n_classes: synClasses,
          noise: synNoise,
          seed: 42,
        }),
      )
    } catch (e: any) {
      setError(e.message)
    } finally {
      setLoadingDataset(false)
    }
  }

  async function loadText() {
    if (!pasteText.trim()) {
      setError('先把数据粘贴进来。')
      return
    }
    setError('')
    setLoadingDataset(true)
    try {
      applyDataset(await api.fromText(pasteName, pasteText))
    } catch (e: any) {
      setError(e.message)
    } finally {
      setLoadingDataset(false)
    }
  }

  async function loadTable() {
    setError('')
    setLoadingDataset(true)
    try {
      const rows = tableRows.map((r) => r.map((v) => (v.trim() === '' ? null : v)))
      applyDataset(await api.fromTable('手工数据', tableCols, rows))
    } catch (e: any) {
      setError(e.message)
    } finally {
      setLoadingDataset(false)
    }
  }

  async function loadLibraryDataset(id: string) {
    setError('')
    setLoadingDataset(true)
    try {
      applyDataset(await api.dataset(id))
    } catch (e: any) {
      setError(e.message)
    } finally {
      setLoadingDataset(false)
    }
  }

  function uploadFile(file: File) {
    setError('')
    const reader = new FileReader()
    reader.onload = async () => {
      setLoadingDataset(true)
      try {
        applyDataset(await api.fromUpload(file.name, String(reader.result)))
      } catch (e: any) {
        setError(e.message)
      } finally {
        setLoadingDataset(false)
      }
    }
    reader.readAsDataURL(file)
  }

  const columnNames = dataset?.profile.columns.map((c) => c.name) || []

  function changeTarget(t: string) {
    setTarget(t)
    const nextTask = dataset ? inferTask(dataset, t) : task
    if (task === 'classification' || task === 'regression') {
      setTask(nextTask)
    }
    setFeatures(columnNames.filter((c) => c !== t))
  }

  function changeTask(t: Task) {
    setTask(t)
    if (t === 'clustering' || t === 'reduction') {
      setFeatures(columnNames)
      if (!algo || algo.task !== t) selectAlgorithmForTask(t)
    } else {
      const cols = target ? columnNames.filter((c) => c !== target) : columnNames
      setFeatures(cols)
      if (!algo || algo.task !== t) selectAlgorithmForTask(t)
    }
  }

  function selectAlgorithmForTask(t: Task) {
    const first = algorithms.find((a) => a.task === t)
    if (first) selectAlgorithm(first)
  }

  function selectAlgorithm(a: Algorithm) {
    setAlgo(a)
    setParams({ ...a.defaults })
  }

  useEffect(() => {
    if (!pendingAlgorithm || algorithms.length === 0) return
    const a = algorithms.find((x) => x.id === pendingAlgorithm)
    if (a) {
      selectAlgorithm(a)
      setStep((s) => (dataset ? Math.max(s, 1) : s))
      setMaxStep((m) => Math.max(m, dataset ? 1 : 0))
    }
    onConsumePending()
  }, [pendingAlgorithm, algorithms])

  const taskAlgorithms = useMemo(() => algorithms.filter((a) => a.task === task), [algorithms, task])

  const targetIssue = useMemo(() => {
    if (!dataset || !target) return null
    const col = dataset.profile.columns.find((c) => c.name === target)
    if (!col) return null
    const n = Math.max(dataset.profile.n_rows || 1, 1)
    if (task === 'classification' && col.kind === 'numeric'
        && (col.unique > 50 || (col.unique > 20 && col.unique / n > 0.2))) {
      return {
        fixTask: 'regression' as Task,
        fixLabel: '改用回归',
        message: `目标列「${col.name}」是连续数值（${col.unique} 个不同取值），不能直接做分类。`
          + '分类要求 0/1、是/否、品种名这类离散标签；如果这是回归问题，请改用回归算法。',
      }
    }
    if (task === 'regression' && col.kind !== 'numeric') {
      return {
        fixTask: 'classification' as Task,
        fixLabel: '改用分类',
        message: `目标列「${col.name}」是类别型（${col.unique} 个类别），不能做回归。`
          + '回归要求连续数值；如果这是分类问题，请改用分类算法。',
      }
    }
    return null
  }, [dataset, target, task])

  useEffect(() => {
    if (!algo && taskAlgorithms.length) selectAlgorithm(taskAlgorithms[0])
  }, [taskAlgorithms, algo])

  function goNext() {
    if (!dataset) {
      setError('先选择或导入一份数据。')
      return
    }
    if (task === 'classification' || task === 'regression') {
      if (!target) { setError('请选择目标列。'); return }
      if (features.length === 0) { setError('至少保留一个特征列。'); return }
    }
    setError('')
    setStep(1)
    setMaxStep((m) => Math.max(m, 1))
  }

  async function train() {
    if (!dataset || !algo) return
    setError('')
    setRunning(true)
    try {
      const res = await api.run({
        dataset_id: dataset.id,
        algorithm_id: algo.id,
        target: task === 'classification' || task === 'regression' ? target : null,
        features: task === 'classification' ? features : features.length ? features : null,
        params,
        preprocessing: pre,
        ...(prediction.bucket || prediction.overfit
          ? { prediction: { ...prediction, bucket: prediction.bucket || null, overfit: prediction.overfit || null } }
          : {}),
      })
      setResult(res)
      onRunComplete?.(res.id)
      setStep(2)
      setMaxStep((m) => Math.max(m, 2))
    } catch (e: any) {
      setError(e.message)
    } finally {
      setRunning(false)
    }
  }

  async function rerunWith(overrides: Record<string, unknown>) {
    if (!result) return
    setError('')
    setRunning(true)
    try {
      const next = await api.rerun(result.id, overrides)
      setResult(next)
      onRunComplete?.(next.id)
    } catch (e: any) {
      setError(e.message)
    } finally {
      setRunning(false)
    }
  }

  return (
    <div>
      <div className="eyebrow">实验工作台</div>
      <h1 className="page-title">从一份数据，到一次看得懂的训练</h1>
      <p className="page-sub">
        三步完成一次实验。每一步都告诉你「要做什么」和「该观察什么」——重点不是把模型跑起来，而是读懂结果。
      </p>

      <TeacherNotes items={[
        target
          ? `先问：这份数据要预测什么？目标列是「${target}」，属于${TASK_LABEL[task]}。`
          : '先选一份数据，再确认目标列——目标列决定这是分类还是回归。',
        '让学生先判断目标列是连续还是离散，再决定分类/回归——这是最常见的错误来源。',
        '运行前先让学生猜：测试分数大概多少？会不会过拟合？猜错的地方就是讲解重点。',
        '结果页按 → 逐步展开：先只读结论，再放图表，最后看诊断；不要一次全放出来。',
      ]} />

      <StepRail steps={STEPS} current={step} maxReached={maxStep} onSelect={setStep} />

      {error && (
        <div className="error-banner">
          <span>⚠</span>
          <span>{error}</span>
          <button className="btn btn-quiet btn-sm" style={{ marginLeft: 'auto' }} onClick={() => setError('')}>
            关闭
          </button>
        </div>
      )}

      {/* ---------------- step 1 ---------------- */}
      {step === 0 && (
        <div className="workbench-grid">
          <div className="card card-pad">
            <div className="panel-head">
              <div>
                <h2 className="section-title">第一步 · 准备数据</h2>
                <div className="section-sub">选一份数据，确认“谁是特征、谁是答案”。</div>
              </div>
            </div>

            <div className="tabs">
              {([
                ['sample', '内置示例'],
                ['synthetic', '模拟数据'],
                ['upload', '上传文件'],
                ['paste', '粘贴数据'],
                ['table', '手工表格'],
                ['library', '我的数据'],
              ] as const).map(([k, label]) => (
                <button key={k} className={sourceTab === k ? 'active' : ''} onClick={() => setSourceTab(k)}>
                  {label}
                </button>
              ))}
            </div>

            {sourceTab === 'sample' && (
              <div className="source-grid">
                {samples.map((s) => (
                  <button key={s.key} className="source-card" onClick={() => loadSample(s.key)} disabled={loadingDataset}>
                    <div className="n">
                      {s.name}{' '}
                      <span className="chip tiny" style={{ marginLeft: 6 }}>{TASK_LABEL[s.task]}</span>
                    </div>
                    <div className="d">{s.description}</div>
                  </button>
                ))}
              </div>
            )}

            {sourceTab === 'synthetic' && (
              <div>
                <div className="source-grid">
                  {presets.map((p) => (
                    <button
                      key={p.key}
                      className={`source-card${synPreset === p.key ? ' on' : ''}`}
                      onClick={() => setSynPreset(p.key)}
                      style={synPreset === p.key ? { borderColor: 'var(--primary)', background: 'var(--primary-soft)' } : undefined}
                    >
                      <div className="n">{p.name}</div>
                      <div className="d">{p.description}</div>
                    </button>
                  ))}
                </div>
                <div className="grid-3" style={{ marginTop: 16 }}>
                  <label className="field">
                    <span className="label">样本数</span>
                    <input className="input mono" type="number" value={synN} min={30} max={20000}
                           onChange={(e) => setSynN(Number(e.target.value))} />
                  </label>
                  <label className="field">
                    <span className="label">特征数</span>
                    <input className="input mono" type="number" value={synFeatures} min={2} max={30}
                           onChange={(e) => setSynFeatures(Number(e.target.value))} />
                  </label>
                  <label className="field">
                    <span className="label">类别数</span>
                    <input className="input mono" type="number" value={synClasses} min={2} max={10}
                           onChange={(e) => setSynClasses(Number(e.target.value))} />
                  </label>
                </div>
                <div className="field" style={{ marginTop: 12 }}>
                  <span className="label">噪声 / 重叠度：<span className="mono">{synNoise.toFixed(2)}</span></span>
                  <input type="range" min={0} max={2} step={0.05} value={synNoise}
                         onChange={(e) => setSynNoise(Number(e.target.value))} />
                  <span className="help">噪声越大，两类越难分开——同一模型的表现会明显变差，这正是用来讲“数据决定上限”的素材。</span>
                </div>
                <button className="btn btn-primary" style={{ marginTop: 14 }} onClick={loadSynthetic} disabled={loadingDataset}>
                  {loadingDataset ? '生成中…' : '生成这份数据'}
                </button>
              </div>
            )}

            {sourceTab === 'upload' && (
              <div>
                <label
                  className="source-card"
                  style={{ display: 'block', textAlign: 'center', padding: '34px 20px', cursor: 'pointer' }}
                >
                  <input
                    type="file"
                    accept=".csv,.tsv,.txt,.xlsx"
                    style={{ display: 'none' }}
                    onChange={(e) => e.target.files?.[0] && uploadFile(e.target.files[0])}
                  />
                  <div className="n">点击选择 CSV / Excel 文件</div>
                  <div className="d">支持中文列名；会自动处理缺失值与类别列。单文件 ≤ 2 万行。</div>
                </label>
                <p className="help" style={{ marginTop: 10 }}>
                  提示：Excel 里如果有多个工作表，只读取第一个。
                </p>
              </div>
            )}

            {sourceTab === 'paste' && (
              <div>
                <div className="field" style={{ marginBottom: 10 }}>
                  <span className="label">数据名称</span>
                  <input className="input" value={pasteName} onChange={(e) => setPasteName(e.target.value)} />
                </div>
                <textarea
                  className="textarea"
                  rows={10}
                  placeholder={'直接粘贴 Excel 里复制的内容，或 CSV 文本：\nsepal_length,sepal_width,species\n5.1,3.5,setosa\n4.9,3.0,setosa'}
                  value={pasteText}
                  onChange={(e) => setPasteText(e.target.value)}
                />
                <button className="btn btn-primary" style={{ marginTop: 12 }} onClick={loadText} disabled={loadingDataset}>
                  {loadingDataset ? '解析中…' : '解析为数据集'}
                </button>
              </div>
            )}

            {sourceTab === 'table' && (
              <div>
                <DataTableEditor
                  columns={tableCols}
                  rows={tableRows}
                  onChange={(c, r) => { setTableCols(c); setTableRows(r) }}
                />
                <button className="btn btn-primary" style={{ marginTop: 12 }} onClick={loadTable} disabled={loadingDataset}>
                  {loadingDataset ? '导入中…' : '用这张表做实验'}
                </button>
              </div>
            )}

            {sourceTab === 'library' && (
              <div>
                {library.length === 0 && (
                  <p className="small muted">这个浏览器里还没有保存过数据集。导入一次后会自动出现在这里。</p>
                )}
                <div className="source-grid">
                  {library.map((d) => (
                    <button key={d.id} className="source-card" onClick={() => loadLibraryDataset(d.id)} disabled={loadingDataset}>
                      <div className="n">{d.name}</div>
                      <div className="d">{d.n_rows} 行 × {d.n_cols} 列 · {new Date(d.created_at).toLocaleString('zh-CN')}</div>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>

          {dataset && (
            <div className="card card-pad">
              <div className="dataset-bar">
                <div>
                  <div className="name">{dataset.name}</div>
                  <div className="meta">
                    {dataset.profile.n_rows} 行 × {dataset.profile.n_cols} 列 · 来源{' '}
                    {dataset.source.startsWith('sample:')
                      ? '内置示例'
                      : dataset.source.startsWith('synthetic:')
                        ? '模拟数据'
                        : dataset.source === 'upload'
                          ? '上传文件'
                          : dataset.source === 'paste'
                            ? '粘贴数据'
                            : '手工表格'}
                  </div>
                </div>
                <div className="spacer" />
                <span className="chip chip-green">已载入</span>
              </div>

              <div className="profile-strip">
                <span className="chip">缺失值 {dataset.profile.columns.reduce((s, c) => s + c.missing, 0)}</span>
                <span className="chip">重复行 {dataset.profile.duplicates}</span>
                <span className="chip">
                  数值列 {dataset.profile.columns.filter((c) => c.kind === 'numeric').length}
                </span>
                <span className="chip">
                  类别列 {dataset.profile.columns.filter((c) => c.kind === 'categorical').length}
                </span>
              </div>

              <div className="preview-wrap">
                <table className="table">
                  <thead>
                    <tr>{dataset.profile.preview.columns.map((c) => <th key={c}>{c}</th>)}</tr>
                  </thead>
                  <tbody>
                    {dataset.profile.preview.rows.slice(0, 8).map((row, i) => (
                      <tr key={i}>
                        {row.map((v, j) => (
                          <td key={j} className={v === null ? 'missing' : typeof v === 'number' ? 'num' : ''}>
                            {v === null ? '缺失' : String(v)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div style={{ height: 22 }} />

              <div className="grid-2">
                <div className="field">
                  <span className="label">任务类型</span>
                  <div className="seg">
                    {(['classification', 'regression', 'clustering', 'reduction'] as Task[]).map((t) => (
                      <button key={t} className={task === t ? 'active' : ''} onClick={() => changeTask(t)}>
                        {TASK_LABEL[t]}
                      </button>
                    ))}
                  </div>
                  <span className="help">{TASK_HINT[task]}</span>
                </div>

                {task === 'classification' || task === 'regression' ? (
                  <div className="field">
                    <span className="label">目标列（答案）</span>
                    <select className="select" value={target} onChange={(e) => changeTarget(e.target.value)}>
                      {columnNames.map((c) => (
                        <option key={c} value={c}>{c}</option>
                      ))}
                    </select>
                    <span className="help">模型要预测的那一列。其余列作为特征。</span>
                    {targetIssue && (
                      <div className="notice" style={{ marginTop: 8 }}>
                        <div className="small">{targetIssue.message}</div>
                        <button className="btn btn-ghost btn-sm" style={{ marginTop: 6 }}
                                onClick={() => changeTask(targetIssue.fixTask)}>
                          {targetIssue.fixLabel}
                        </button>
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="field">
                    <span className="label">目标列</span>
                    <div className="chip chip-slate">无监督任务：不需要目标列</div>
                    <span className="help">聚类/降维只使用特征，不提供答案。</span>
                  </div>
                )}
              </div>

              <div style={{ marginTop: 18 }}>
                <div className="label" style={{ marginBottom: 8 }}>
                  参与建模的特征
                  <span className="chip tiny">{features.length} / {columnNames.length}</span>
                  <button className="btn btn-quiet btn-sm" style={{ marginLeft: 'auto' }}
                          onClick={() => setFeatures(columnNames.filter((c) => c !== target))}>
                    全选
                  </button>
                </div>
                <div className="feature-grid">
                  {dataset.profile.columns.map((c) => {
                    const on = features.includes(c.name)
                    const disabled = (task === 'classification' || task === 'regression') && c.name === target
                    return (
                      <label
                        key={c.name}
                        className={`feature-item${on && !disabled ? ' on' : ''}`}
                        style={disabled ? { opacity: 0.4, cursor: 'not-allowed' } : undefined}
                      >
                        <input
                          type="checkbox"
                          checked={on && !disabled}
                          disabled={disabled}
                          onChange={() => {
                            if (disabled) return
                            setFeatures((f) => (f.includes(c.name) ? f.filter((x) => x !== c.name) : [...f, c.name]))
                          }}
                        />
                        <span className="fname" title={c.name}>{c.name}</span>
                        <span className="kind">{c.kind === 'numeric' ? '数值' : '类别'}</span>
                      </label>
                    )
                  })}
                </div>
              </div>

              <div style={{ marginTop: 18 }}>
                <div className="label" style={{ marginBottom: 8 }}>预处理与评估设置</div>
                <div className="grid-3">
                  <label className="field">
                    <span className="label">标准化</span>
                    <select className="select" value={pre.scaling}
                            onChange={(e) => setPre({ ...pre, scaling: e.target.value as PreprocessConfig['scaling'] })}>
                      <option value="standard">标准化（z-score）</option>
                      <option value="minmax">归一化（0–1）</option>
                      <option value="none">不处理</option>
                    </select>
                    <span className="help">距离类与正则化模型必须标准化。</span>
                  </label>
                  <label className="field">
                    <span className="label">缺失值</span>
                    <select className="select" value={pre.missing}
                            onChange={(e) => setPre({ ...pre, missing: e.target.value as PreprocessConfig['missing'] })}>
                      <option value="median">中位数 / 众数填充</option>
                      <option value="drop">删除含缺失的行</option>
                    </select>
                  </label>
                  <label className="field">
                    <span className="label">测试集比例</span>
                    <input className="input mono" type="number" step={0.05} min={0.1} max={0.5}
                           value={pre.test_size}
                           onChange={(e) => setPre({ ...pre, test_size: Number(e.target.value) })} />
                    <span className="help">留出多少数据做“没见过的考卷”。</span>
                  </label>
                  <label className="field">
                    <span className="label">交叉验证折数</span>
                    <input className="input mono" type="number" min={2} max={10} value={pre.cv}
                           onChange={(e) => setPre({ ...pre, cv: Number(e.target.value) })} />
                  </label>
                  <label className="field">
                    <span className="label">随机种子</span>
                    <input className="input mono" type="number" value={pre.seed}
                           onChange={(e) => setPre({ ...pre, seed: Number(e.target.value) })} />
                    <span className="help">固定种子，别人能复现你的结果。</span>
                  </label>
                </div>
              </div>

              <div className="row" style={{ marginTop: 20, justifyContent: 'flex-end' }}>
                <button className="btn btn-primary btn-lg" onClick={goNext}>下一步：选择算法 →</button>
              </div>
            </div>
          )}
        </div>
      )}

      {/* ---------------- step 2 ---------------- */}
      {step === 1 && (
        <div className="algo-layout">
          <div className="card card-pad">
            <div className="panel-head">
              <div>
                <h2 className="section-title">第二步 · 选择算法</h2>
                <div className="section-sub">先选一个“讲得通”的模型，再调它最关键的 1–2 个参数。</div>
              </div>
              <span className="chip chip-soft">{TASK_LABEL[task]}任务</span>
            </div>

            <div className="seg" style={{ marginBottom: 16 }}>
              {(['classification', 'regression', 'clustering', 'reduction'] as Task[]).map((t) => (
                <button key={t} className={task === t ? 'active' : ''} onClick={() => changeTask(t)}>
                  {TASK_LABEL[t]}
                </button>
              ))}
            </div>

            {targetIssue && (
              <div className="notice" style={{ marginBottom: 16 }}>
                <div className="small">{targetIssue.message}</div>
                <button className="btn btn-ghost btn-sm" style={{ marginTop: 8 }}
                        onClick={() => changeTask(targetIssue.fixTask)}>
                  {targetIssue.fixLabel}
                </button>
              </div>
            )}

            <div className="algo-grid">
              {taskAlgorithms.map((a) => (
                <button
                  key={a.id}
                  className={`algo-card${algo?.id === a.id ? ' on' : ''}`}
                  onClick={() => selectAlgorithm(a)}
                >
                  <div className="n">
                    {a.name}
                    <span className="g">{a.group !== '神经网络' ? a.group : ''}</span>
                  </div>
                  <div className="s">{a.summary}</div>
                  <div className="badges">
                    {a.needs_scaling && <span className="chip chip-amber tiny">需标准化</span>}
                    {a.boundary && <span className="chip tiny">可画边界</span>}
                  </div>
                </button>
              ))}
            </div>
          </div>

          <aside className="param-panel card card-pad">
            {algo ? (
              <>
                <div className="eyebrow">参数</div>
                <h2 className="section-title" style={{ fontSize: 20, marginTop: 4 }}>{algo.name}</h2>
                <p className="small muted" style={{ marginBottom: 4 }}>{algo.summary}</p>
                <ParamForm algorithm={algo} values={params} onChange={setParams} />

                <div style={{ borderTop: '1px solid var(--line)', marginTop: 18, paddingTop: 14 }}>
                  <div className="label" style={{ marginBottom: 8 }}>训练设置</div>
                  <div className="small muted" style={{ display: 'grid', gap: 4 }}>
                    <div>数据：{dataset?.name}（{dataset?.profile.n_rows} 行）</div>
                    <div>特征：{features.length} 列 · 目标：{target || '无'}</div>
                    <div>标准化：{pre.scaling} · 测试集 {Math.round(pre.test_size * 100)}% · {pre.cv} 折</div>
                  </div>
                  <div className="grid-2" style={{ marginTop: 10 }}>
                    <label className="field">
                      <span className="label">测试集比例</span>
                      <input className="input mono" type="number" step={0.05} value={pre.test_size}
                             onChange={(e) => setPre({ ...pre, test_size: Number(e.target.value) })} />
                    </label>
                    <label className="field">
                      <span className="label">交叉验证折数</span>
                      <input className="input mono" type="number" value={pre.cv}
                             onChange={(e) => setPre({ ...pre, cv: Number(e.target.value) })} />
                    </label>
                  </div>

                  <details className="prediction-box student-only" open>
                    <summary>先猜一猜（运行前）</summary>
                    <p className="help" style={{ margin: '6px 0 10px' }}>
                      先做预测再看结果，比直接看答案更容易记住。跑完会自动对照。
                    </p>
                    <div className="grid-2">
                      <label className="field">
                        <span className="label">测试得分大概落在</span>
                        <select className="select" value={prediction.bucket}
                                onChange={(e) => setPrediction({ ...prediction, bucket: e.target.value })}>
                          <option value="">不猜</option>
                          <option value="<50">&lt; 50%</option>
                          <option value="50-60">50–60%</option>
                          <option value="60-70">60–70%</option>
                          <option value="70-80">70–80%</option>
                          <option value="80-90">80–90%</option>
                          <option value="90-100">90–100%</option>
                        </select>
                      </label>
                      <label className="field">
                        <span className="label">会出现过拟合吗</span>
                        <select className="select" value={prediction.overfit}
                                onChange={(e) => setPrediction({ ...prediction, overfit: e.target.value })}>
                          <option value="">不猜</option>
                          <option value="yes">会（训练明显高于测试）</option>
                          <option value="no">不会（两者接近）</option>
                        </select>
                      </label>
                    </div>
                    <label className="field" style={{ marginTop: 8 }}>
                      <span className="label">把握程度：<span className="mono">{prediction.confidence} / 5</span></span>
                      <input type="range" min={1} max={5} step={1} value={prediction.confidence}
                             onChange={(e) => setPrediction({ ...prediction, confidence: Number(e.target.value) })} />
                    </label>
                    <input className="input" style={{ marginTop: 8 }} placeholder="一句话理由（可选）"
                           value={prediction.note}
                           onChange={(e) => setPrediction({ ...prediction, note: e.target.value })} />
                  </details>

                  {dataset && dataset.profile.n_rows > 20000 && (
                    <div className="notice" style={{ marginTop: 12 }}>
                      <div className="small">
                        数据较大（{dataset.profile.n_rows.toLocaleString()} 行）：交叉验证会在每一折上重复训练，
                        随机森林 / SVM 可能需要几十秒到几分钟。训练期间不要重复点击；建议先用线性回归或决策树建立基线。
                      </div>
                    </div>
                  )}

                  <button className="btn btn-primary btn-lg" style={{ width: '100%', marginTop: 14 }}
                          onClick={train} disabled={running || !!targetIssue}>
                    {running ? <><span className="spinner" /> 正在训练…</> : '开始训练'}
                  </button>
                  {targetIssue && (
                    <div className="notice" style={{ marginTop: 10 }}>
                      <div className="small">{targetIssue.message}</div>
                      <button className="btn btn-ghost btn-sm" style={{ marginTop: 8 }}
                              onClick={() => changeTask(targetIssue.fixTask)}>
                        {targetIssue.fixLabel}
                      </button>
                    </div>
                  )}
                  <button className="btn btn-quiet btn-sm" style={{ width: '100%', marginTop: 6 }} onClick={() => setStep(0)}>
                    ← 返回修改数据
                  </button>
                </div>
              </>
            ) : (
              <div className="empty">先选择一个算法</div>
            )}
          </aside>
        </div>
      )}

      {/* ---------------- step 3 ---------------- */}
      {step === 2 && result && (
        <>
          {running && <LoadingPanel />}
          <ResultView
            result={result}
            onRerun={train}
            onEditParams={() => setStep(1)}
            onOpenKnowledge={onOpenKnowledge}
            onAskAI={onAskAI}
            onRerunWith={rerunWith}
          />
          <div className="row" style={{ marginTop: 20 }}>
            <button className="btn btn-ghost" onClick={() => setStep(0)}>← 换一份数据</button>
            <button className="btn btn-ghost" onClick={() => setStep(1)}>换个算法 / 调参</button>
            <span className="muted small" style={{ marginLeft: 'auto' }}>
              历史记录已自动保存，可在「实验历史」里回看或导出。
            </span>
          </div>
        </>
      )}

      {step === 2 && !result && <LoadingPanel />}
    </div>
  )
}

function LoadingPanel() {
  const stages = ['校验数据与列类型…', '构建预处理管线…', '拟合模型…', '计算指标与图表…', '生成解读…']
  const [idx, setIdx] = useState(0)
  useEffect(() => {
    const t = setInterval(() => setIdx((i) => Math.min(i + 1, stages.length - 1)), 900)
    return () => clearInterval(t)
  }, [])
  return (
    <div className="card card-pad">
      <div className="loading-panel">
        <span className="spinner dark" style={{ width: 26, height: 26 }} />
        <div style={{ fontWeight: 600 }}>{stages[idx]}</div>
        <div className="small muted">通常 1–3 秒；随机森林与 SVM 会稍慢一些。</div>
      </div>
    </div>
  )
}
