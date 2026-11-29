import { useEffect, useMemo, useState } from 'react'
import { api } from '../api'
import { TeacherNotes } from '../components/TeacherNotes'
import type { ACOCity, ACOConfig, ACOContext, ACOResult } from '../types'

const DEFAULTS: ACOConfig = {
  n_cities: 25, ants: 24, iterations: 120,
  alpha: 1, beta: 3, rho: 0.1, seed: 42, layout: 'random',
  source: 'synthetic',
}

const LAYOUT_LABEL: Record<ACOConfig['layout'], string> = {
  random: '随机散点',
  circle: '环形分布',
  clusters: '三簇分布',
}

const EXAMPLE_CUSTOM = `name,x,y
北京,116.40,39.90
上海,121.47,31.23
广州,113.26,23.13
成都,104.06,30.67
西安,108.94,34.34
武汉,114.30,30.59`

function parseCityText(text: string): ACOCity[] {
  const rows: ACOCity[] = []
  const lines = text.split(/\r?\n/).map((line) => line.trim()).filter(Boolean)
  lines.forEach((line, index) => {
    const parts = line.split(/[,\t;]+/).flatMap((p) => p.trim().split(/\s+/)).filter(Boolean)
    if (parts.length === 0) return
    let name: string | undefined
    let x: number
    let y: number
    if (parts.length >= 3) {
      name = parts[0]
      x = Number(parts[1])
      y = Number(parts[2])
    } else if (parts.length === 2) {
      x = Number(parts[0])
      y = Number(parts[1])
    } else {
      throw new Error(`第 ${index + 1} 行至少需要 x,y 两列`)
    }
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      if (index === 0 && /name|city|x|y|lon|lat/i.test(line)) return
      throw new Error(`第 ${index + 1} 行不是有效的数字坐标`)
    }
    rows.push({ name, x, y })
  })
  if (rows.length < 4) throw new Error('至少需要 4 个城市（当前有效行不足）')
  if (rows.length > 60) throw new Error('最多 60 个城市；请先抽样')
  return rows
}

function TourMap({ result, frame, showPheromone }: { result: ACOResult; frame: number; showPheromone: boolean }) {
  const tour = result.best_tours[Math.min(frame, result.best_tours.length - 1)] || result.best_tour
  const X = (x: number) => 6 + 88 * x
  const Y = (y: number) => 6 + 88 * (1 - y)

  const pheromoneEdges = useMemo(() => {
    if (!showPheromone) return []
    const p = result.pheromone
    const flat = p.flat()
    const max = Math.max(...flat, 1e-9)
    const edges: { i: number; j: number; v: number }[] = []
    for (let i = 0; i < p.length; i += 1) {
      for (let j = i + 1; j < p.length; j += 1) {
        if (p[i][j] > max * 0.18) edges.push({ i, j, v: p[i][j] })
      }
    }
    return edges.sort((a, b) => b.v - a.v).slice(0, 140)
  }, [result, showPheromone])

  const maxPheromone = useMemo(() => Math.max(...result.pheromone.flat(), 1e-9), [result])
  const line = [...tour, tour[0]].map((idx) => `${X(result.cities[idx].x)},${Y(result.cities[idx].y)}`).join(' ')
  const start = tour[0]

  return (
    <svg className="route-svg" viewBox="0 0 100 100" role="img" aria-label="蚁群算法当前最优路线">
      <defs>
        <pattern id="grid" width="10" height="10" patternUnits="userSpaceOnUse">
          <path d="M 10 0 L 0 0 0 10" fill="none" stroke="rgba(23,27,38,.06)" strokeWidth="0.2" />
        </pattern>
      </defs>
      <rect x="0" y="0" width="100" height="100" fill="url(#grid)" />
      {pheromoneEdges.map(({ i, j, v }) => (
        <line
          key={`${i}-${j}`}
          x1={X(result.cities[i].x)} y1={Y(result.cities[i].y)}
          x2={X(result.cities[j].x)} y2={Y(result.cities[j].y)}
          stroke="#b9762a"
          strokeWidth={0.25 + 1.2 * (v / maxPheromone)}
          opacity={0.04 + 0.3 * (v / maxPheromone)}
        />
      ))}
      <polyline points={line} fill="none" stroke="#2b46c4" strokeWidth="0.9" strokeLinejoin="round" strokeLinecap="round" />
      {result.cities.map((c, i) => (
        <g key={c.id}>
          <circle
            cx={X(c.x)} cy={Y(c.y)} r={i === start ? 1.9 : 1.35}
            fill={i === start ? '#b9762a' : '#fffdf8'}
            stroke={i === start ? '#b9762a' : '#2b46c4'}
            strokeWidth="0.5"
          />
          <text
            x={X(c.x)} y={Y(c.y) + 0.55} textAnchor="middle"
            fontSize="2.1" fill={i === start ? '#fff' : '#171b26'}
            fontFamily="Consolas, monospace"
          >
            {c.name.slice(0, 7)}
          </text>
        </g>
      ))}
    </svg>
  )
}

function Convergence({ result, frame }: { result: ACOResult; frame: number }) {
  const W = 420
  const H = 170
  const pad = { l: 34, r: 12, t: 14, b: 24 }
  const hist = result.history
  const values = hist.flatMap((h) => [h.best, h.mean])
  const min = Math.min(...values)
  const max = Math.max(...values)
  const span = Math.max(max - min, 1e-6)
  const sx = (i: number) => pad.l + (i / Math.max(hist.length - 1, 1)) * (W - pad.l - pad.r)
  const sy = (v: number) => pad.t + (1 - (v - min) / span) * (H - pad.t - pad.b)
  const path = (key: 'best' | 'mean') => hist.map((h, i) => `${i === 0 ? 'M' : 'L'} ${sx(i)} ${sy(h[key])}`).join(' ')
  const current = hist[Math.min(frame, hist.length - 1)]

  return (
    <svg className="conv-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="蚁群算法收敛曲线">
      <line x1={pad.l} y1={H - pad.b} x2={W - pad.r} y2={H - pad.b} stroke="rgba(23,27,38,.18)" strokeWidth="1" />
      <line x1={pad.l} y1={pad.t} x2={pad.l} y2={H - pad.b} stroke="rgba(23,27,38,.18)" strokeWidth="1" />
      <text x={pad.l - 6} y={pad.t + 4} textAnchor="end" fontSize="8" fill="#6d7285">{max.toFixed(2)}</text>
      <text x={pad.l - 6} y={H - pad.b} textAnchor="end" fontSize="8" fill="#6d7285">{min.toFixed(2)}</text>
      <path d={path('mean')} fill="none" stroke="#b9762a" strokeWidth="1.6" opacity=".65" />
      <path d={path('best')} fill="none" stroke="#2b46c4" strokeWidth="2.1" />
      <line x1={sx(frame)} y1={pad.t} x2={sx(frame)} y2={H - pad.b} stroke="rgba(43,70,196,.35)" strokeWidth="1" strokeDasharray="3 3" />
      <circle cx={sx(frame)} cy={sy(current.best)} r="2.6" fill="#2b46c4" />
      <text x={sx(frame)} y={pad.t + 8} textAnchor={frame > hist.length * 0.7 ? 'end' : 'start'} fontSize="8" fill="#2b46c4">
        第 {frame + 1} 代 · {current.best.toFixed(3)}
      </text>
      <text x={W - pad.r} y={H - 6} textAnchor="end" fontSize="8" fill="#6d7285">迭代代数 →</text>
      <g fontSize="8">
        <rect x={pad.l} y={H - 14} width="8" height="2" fill="#2b46c4" />
        <text x={pad.l + 12} y={H - 11} fill="#3b4152">最优</text>
        <rect x={pad.l + 44} y={H - 14} width="8" height="2" fill="#b9762a" opacity=".7" />
        <text x={pad.l + 56} y={H - 11} fill="#3b4152">平均</text>
      </g>
    </svg>
  )
}

export function OptimizationPage({ onAskAI }: { onAskAI?: (ctx: ACOContext, prompt: string) => void }) {
  const [cfg, setCfg] = useState<ACOConfig>({ ...DEFAULTS })
  const [result, setResult] = useState<ACOResult | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [frame, setFrame] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [showPheromone, setShowPheromone] = useState(true)
  const [customText, setCustomText] = useState(EXAMPLE_CUSTOM)
  const [customError, setCustomError] = useState('')
  const customCount = useMemo(() => {
    try {
      return parseCityText(customText).length
    } catch {
      return null
    }
  }, [customText])

  useEffect(() => {
    if (!result) return
    setFrame(result.best_tours.length - 1)
    setPlaying(false)
  }, [result])

  useEffect(() => {
    if (!playing || !result) return
    const id = setInterval(() => {
      setFrame((f) => {
        if (f >= result.best_tours.length - 1) {
          setPlaying(false)
          return f
        }
        return f + 1
      })
    }, 110)
    return () => clearInterval(id)
  }, [playing, result])

  function set<K extends keyof ACOConfig>(key: K, value: ACOConfig[K]) {
    setCfg((c) => ({ ...c, [key]: value }))
  }

  async function run() {
    setLoading(true)
    setError('')
    setCustomError('')
    try {
      let payload: ACOConfig & { cities?: ACOCity[] } = { ...cfg }
      if (cfg.source === 'custom') {
        try {
          payload = { ...payload, cities: parseCityText(customText) }
        } catch (e: any) {
          setCustomError(e.message)
          throw e
        }
      }
      const r = await api.acoSolve(payload)
      setResult(r)
    } catch (e: any) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  async function loadCustomFile(file: File) {
    const text = await file.text()
    setCustomText(text)
    setCfg((c) => ({ ...c, source: 'custom' }))
    setCustomError('')
  }

  const current = result ? result.history[Math.min(frame, result.history.length - 1)] : null
  const tourText = result
    ? [...result.best_tour, result.best_tour[0]]
        .map((i) => result.cities[i]?.name ?? String(i + 1))
        .join(' → ')
    : ''

  function ask(prompt: string) {
    if (!result || !onAskAI) return
    onAskAI({
      ...result.config,
      best_length: result.best_length,
      baseline_length: result.baseline_length,
      improvement: result.improvement,
      runtime_ms: result.runtime_ms,
      source: result.source,
      dataset_name: result.dataset_name,
      optimal_length: result.optimal_length,
      optimal_gap: result.optimal_gap,
      frame: frame + 1,
      current_best: current?.best ?? result.best_length,
      tour: result.best_tour,
    }, prompt)
  }

  return (
    <div>
      <div className="eyebrow">优化实验室</div>
      <h1 className="page-title">蚁群算法：让信息素替你找路</h1>
      <p className="page-sub">
        蚁群算法不是分类/回归模型，而是搜索算法。这里用旅行商问题（TSP）看它如何从随机路线收敛到近优解：
        每只蚂蚁留信息素，短路径留下更多，下一轮被更多蚂蚁选择。
      </p>

      <TeacherNotes items={[
        '先问：如果只能看局部信息，蚂蚁怎么找到全局较短的路线？',
        '强调 ACO 不保证最优；它用正反馈把“好边”概率放大，容易早熟。',
        '让学生先猜 alpha/beta 谁更影响探索，再改参数对比收敛曲线。',
        '用逐代回放讲“信息素如何从均匀变成少数几条粗边”。',
        '最后对比最近邻基线：启发式很强，ACO 的价值在可扩展的搜索框架。',
      ]} />

      <div className="opt-layout">
        <div className="card card-pad opt-panel">
          <h3 className="section-title" style={{ fontSize: 16 }}>实验参数</h3>
          <div className="section-sub">先保持默认跑一次，再只改一个参数。</div>

          <label className="field">
            <span className="label">数据来源</span>
            <select className="select" value={cfg.source}
                    onChange={(e) => {
                      set('source', e.target.value as ACOConfig['source'])
                      setError('')
                      setCustomError('')
                    }}>
              <option value="synthetic">模拟城市</option>
              <option value="berlin52">TSPLIB · Berlin 52（全球基准）</option>
              <option value="custom">自定义坐标（上传/粘贴）</option>
            </select>
          </label>

          {cfg.source === 'synthetic' && (
            <label className="field">
              <span className="label">城市数量：<span className="mono">{cfg.n_cities}</span></span>
              <input type="range" min={5} max={60} step={1} value={cfg.n_cities}
                     onChange={(e) => set('n_cities', Number(e.target.value))} />
            </label>
          )}

          {cfg.source === 'berlin52' && (
            <div className="callout info" style={{ margin: '4px 0 12px' }}>
              <b>全球公认的 TSP 基准：</b>Berlin 52 来自{" "}
              <a href="http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/" target="_blank" rel="noreferrer">TSPLIB</a>：
              52 个坐标点，已知最优路径长度 <b>7542</b>。
              ACO 通常高于最优，页面会给出与 7542 的差距。
            </div>
          )}

          {cfg.source === 'custom' && (
            <div className="field">
              <span className="label">
                城市坐标：<span className="mono">{customCount ?? '—'}</span> 个
              </span>
              <textarea
                className="textarea"
                rows={7}
                value={customText}
                placeholder={'name,x,y\n北京,116.40,39.90\n上海,121.47,31.23'}
                onChange={(e) => { setCustomText(e.target.value); setCustomError('') }}
              />
              <div className="row" style={{ marginTop: 6 }}>
                <label className="btn btn-ghost btn-sm" style={{ cursor: 'pointer' }}>
                  上传 CSV / TXT
                  <input
                    type="file" accept=".csv,.txt" style={{ display: 'none' }}
                    onChange={(e) => {
                      const file = e.target.files?.[0]
                      if (file) void loadCustomFile(file)
                      e.target.value = ''
                    }}
                  />
                </label>
                <button className="btn btn-quiet btn-sm" onClick={() => setCustomText(EXAMPLE_CUSTOM)}>
                  填入示例
                </button>
              </div>
              <span className="help">
                每行 <code>name,x,y</code> 或 <code>x,y</code>；4–60 个城市。坐标要使用同一单位；
                经纬度直接算欧氏距离只适合课堂演示。
              </span>
              {customError && <div className="error-banner" style={{ marginTop: 6 }}>{customError}</div>}
            </div>
          )}

          <label className="field">
            <span className="label">蚂蚁数量：<span className="mono">{cfg.ants}</span></span>
            <input type="range" min={4} max={80} step={1} value={cfg.ants}
                   onChange={(e) => set('ants', Number(e.target.value))} />
          </label>
          <label className="field">
            <span className="label">迭代代数：<span className="mono">{cfg.iterations}</span></span>
            <input type="range" min={5} max={250} step={5} value={cfg.iterations}
                   onChange={(e) => set('iterations', Number(e.target.value))} />
          </label>
          <label className="field">
            <span className="label">alpha（信息素权重）：<span className="mono">{cfg.alpha.toFixed(1)}</span></span>
            <input type="range" min={0} max={5} step={0.1} value={cfg.alpha}
                   onChange={(e) => set('alpha', Number(e.target.value))} />
            <span className="help">越大越依赖历史经验，容易早熟。</span>
          </label>
          <label className="field">
            <span className="label">beta（距离启发权重）：<span className="mono">{cfg.beta.toFixed(1)}</span></span>
            <input type="range" min={0} max={10} step={0.5} value={cfg.beta}
                   onChange={(e) => set('beta', Number(e.target.value))} />
            <span className="help">越大越贪心，倾向选近的城市。</span>
          </label>
          <label className="field">
            <span className="label">rho（挥发率）：<span className="mono">{cfg.rho.toFixed(2)}</span></span>
            <input type="range" min={0.01} max={0.9} step={0.01} value={cfg.rho}
                   onChange={(e) => set('rho', Number(e.target.value))} />
            <span className="help">挥发太快忘记经验，太慢容易锁死。</span>
          </label>
          <div className="grid-2">
            {cfg.source === 'synthetic' && (
              <label className="field">
                <span className="label">城市布局</span>
                <select className="select" value={cfg.layout}
                        onChange={(e) => set('layout', e.target.value as ACOConfig['layout'])}>
                  {Object.entries(LAYOUT_LABEL).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
                </select>
              </label>
            )}
            <label className="field">
              <span className="label">随机种子</span>
              <input className="input" type="number" value={cfg.seed}
                     onChange={(e) => set('seed', Number(e.target.value))} />
            </label>
          </div>
          <button className="btn btn-primary btn-lg" style={{ width: '100%', marginTop: 10 }}
                  onClick={run} disabled={loading}>
            {loading ? <><span className="spinner" /> 正在搜索…</> : '开始搜索'}
          </button>
          {error && <div className="error-banner" style={{ marginTop: 10 }}>{error}</div>}
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          {!result && (
            <div className="card card-pad opt-empty">
              <h3 className="section-title" style={{ fontSize: 17 }}>它怎么工作</h3>
              <div className="steps" style={{ marginTop: 12 }}>
                <div className="step"><b>初始化</b><p>每对城市之间放同样多的信息素，距离启发式 η=1/d。</p></div>
                <div className="step"><b>构造路线</b><p>每只蚂蚁按 τ^α × η^β 的概率选下一座城市，不重复访问。</p></div>
                <div className="step"><b>沉积与挥发</b><p>路径越短，留下的信息素越多；每轮所有边按 ρ 挥发。</p></div>
                <div className="step"><b>重复</b><p>好边被更多蚂蚁选中，逐渐形成一条短回路。</p></div>
              </div>
              <div className="callout info" style={{ marginTop: 14 }}>
                <b>先猜再跑</b>城市从 25 增加到 50，最优路径长度大约会变成几倍？alpha 调大，收敛会更快还是更早锁死？
              </div>
            </div>
          )}

          {result && (
            <>
              <div className="aco-stats">
                <div className="aco-stat primary">
                  <span>ACO 最优长度</span><b>{result.best_length.toFixed(3)}</b>
                </div>
                <div className="aco-stat">
                  <span>最近邻基线</span><b>{result.baseline_length.toFixed(3)}</b>
                </div>
                <div className="aco-stat">
                  <span>相对基线改进</span><b className={result.improvement >= 0 ? 'ok' : 'bad'}>
                    {result.improvement >= 0 ? '+' : ''}{result.improvement.toFixed(1)}%
                  </b>
                </div>
                <div className="aco-stat">
                  {result.optimal_length ? (
                    <>
                      <span>与已知最优差距</span>
                      <b className={(result.optimal_gap ?? 0) <= 0 ? 'ok' : 'bad'}>
                        {(result.optimal_gap ?? 0) >= 0 ? '+' : ''}{(result.optimal_gap ?? 0).toFixed(1)}%
                      </b>
                    </>
                  ) : (
                    <><span>耗时</span><b>{result.runtime_ms} ms</b></>
                  )}
                </div>
              </div>

              {onAskAI && (
                <div className="card card-pad">
                  <div className="row" style={{ justifyContent: 'space-between', alignItems: 'flex-start' }}>
                    <div>
                      <h3 className="section-title" style={{ fontSize: 16 }}>AI 助教</h3>
                      <div className="section-sub" style={{ marginBottom: 0 }}>
                        带上这次搜索的数字去问；没有 API Key 也会走离线知识库。
                      </div>
                    </div>
                    <span className="chip chip-soft tiny">蚁群上下文</span>
                  </div>
                  <div className="row" style={{ marginTop: 10, flexWrap: 'wrap' }}>
                    <button className="btn btn-ghost btn-sm"
                            onClick={() => ask('请解释这次蚁群搜索的结果：说明什么、参数如何影响、下一步怎么调。')}>
                      讲解这次搜索
                    </button>
                    <button className="btn btn-ghost btn-sm"
                            onClick={() => ask('请用教学口吻系统讲解蚁群算法的原理，结合这次搜索的数字举例。')}>
                      系统讲原理
                    </button>
                    <button className="btn btn-ghost btn-sm"
                            onClick={() => ask('这次 alpha、beta、rho 应该怎么调？先解释方向，再给一个建议值。')}>
                      参数怎么调
                    </button>
                  </div>
                </div>
              )}

              <div className="card card-pad">
                <div className="row" style={{ justifyContent: 'space-between' }}>
                  <div>
                    <h3 className="section-title" style={{ fontSize: 16 }}>当前最优路线</h3>
                    <div className="section-sub" style={{ marginBottom: 0 }}>
                      {result.dataset_name} · 第 {frame + 1} 代 · 长度 {current?.best.toFixed(4)}
                      {' · '}起点 {result.cities[result.best_tour[0]]?.name || result.best_tour[0] + 1}
                      {result.optimal_length ? ` · 已知最优 ${result.optimal_length}` : ` · 耗时 ${result.runtime_ms} ms`}
                    </div>
                  </div>
                  <label className="row small" style={{ gap: 6, whiteSpace: 'nowrap' }}>
                    <input type="checkbox" checked={showPheromone}
                           onChange={(e) => setShowPheromone(e.target.checked)} />
                    显示最终信息素
                  </label>
                </div>
                <TourMap result={result} frame={frame} showPheromone={showPheromone} />
                <div className="row" style={{ gap: 10, marginTop: 10, flexWrap: 'wrap' }}>
                  <button className="btn btn-ghost btn-sm" onClick={() => { setFrame(0); setPlaying(true) }}>
                    ▶ 从头回放
                  </button>
                  <button className="btn btn-quiet btn-sm" onClick={() => setPlaying((v) => !v)}>
                    {playing ? '暂停' : '播放'}
                  </button>
                  <button className="btn btn-quiet btn-sm" onClick={() => setFrame(result.best_tours.length - 1)}>
                    跳到最终
                  </button>
                  <input type="range" min={0} max={result.best_tours.length - 1} value={frame}
                         style={{ flex: '1 1 160px' }}
                         onChange={(e) => { setPlaying(false); setFrame(Number(e.target.value)) }} />
                </div>
              </div>

              <div className="card card-pad">
                <h3 className="section-title" style={{ fontSize: 16 }}>收敛曲线</h3>
                <div className="section-sub">蓝线是最优路径，橙线是本代平均。看它是否还在下降、是否过早变平。</div>
                <Convergence result={result} frame={frame} />
              </div>

              <div className="card card-pad">
                <div className="row" style={{ justifyContent: 'space-between' }}>
                  <h3 className="section-title" style={{ fontSize: 16 }}>最终访问顺序</h3>
                  <button className="btn btn-quiet btn-sm" onClick={async () => {
                    try { await navigator.clipboard.writeText(tourText) } catch { /* ignore */ }
                  }}>复制路线</button>
                </div>
                <p className="mono small" style={{ marginTop: 8, lineHeight: 1.8 }}>{tourText}</p>
                <div className="callout tip" style={{ marginTop: 10 }}>
                  <b>看什么</b>改变 alpha / beta / rho 各跑一次：收敛更快不代表更好。ACO 是随机搜索，不保证全局最优；
                  用固定种子复现，用多次运行看稳定性。
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  )
}
