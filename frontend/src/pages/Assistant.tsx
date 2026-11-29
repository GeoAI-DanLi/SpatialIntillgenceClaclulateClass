import { useEffect, useRef, useState } from 'react'
import { api, streamChat, type StreamEvent } from '../api'
import { TeacherNotes } from '../components/TeacherNotes'
import type { ACOContext, AgentMode, AgentSource, Algorithm, LLMSettings, RunSummary } from '../types'
import { fmt } from '../types'

interface AgentAction {
  params: Record<string, unknown>
  reason: string
  applied?: boolean
  newRunId?: string
  summary?: string
}

interface Msg {
  role: 'user' | 'assistant'
  content: string
  sources?: AgentSource[]
  action?: AgentAction
}

const STORAGE_KEY = 'mlstudio.chat.v1'
const GREETING =
  '我是你的机器学习助教。可以问原理、参数、误区，也可以结合一次实验结果提问。\n\n' +
  '想要更具体的讲解：选一次实验，再用上面的「系统讲解 / 出题自测 / 对比算法」。'

function inline(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/`(.+?)`/g, '<code>$1</code>')
}

function RichText({ text }: { text: string }) {
  const blocks = text.split('\n\n')
  return (
    <div style={{ whiteSpace: 'pre-wrap' }}>
      {blocks.map((b, i) => {
        const lines = b.split('\n')
        if (lines.every((l) => l.trim().startsWith('- '))) {
          return (
            <ul key={i} style={{ margin: '6px 0', paddingLeft: 18 }}>
              {lines.map((l, j) => (
                <li key={j} dangerouslySetInnerHTML={{ __html: inline(l.trim().slice(2)) }} />
              ))}
            </ul>
          )
        }
        if (lines.length > 0 && lines.every((l) => /^\d+\.\s/.test(l.trim()))) {
          return (
            <ol key={i} style={{ margin: '6px 0', paddingLeft: 18 }}>
              {lines.map((l, j) => (
                <li key={j} dangerouslySetInnerHTML={{ __html: inline(l.trim().replace(/^\d+\.\s/, '')) }} />
              ))}
            </ol>
          )
        }
        if (b.trim().startsWith('> ')) {
          return (
            <div key={i} className="notice" style={{ margin: '8px 0' }}>
              <span dangerouslySetInnerHTML={{ __html: inline(b.trim().slice(2)) }} />
            </div>
          )
        }
        return <p key={i} style={{ margin: '6px 0' }} dangerouslySetInnerHTML={{ __html: inline(b) }} />
      })}
    </div>
  )
}

const GENERAL_SUGGESTIONS = [
  '过拟合和欠拟合怎么区分？',
  '准确率和 F1 有什么区别？我该看哪个？',
  '为什么要先标准化？哪些模型不需要？',
  '用一句话解释 KNN 的 k 值。',
]

const RUN_SUGGESTIONS = [
  '用教学口吻讲一下这次实验的结论。',
  '这次结果最需要担心的问题是什么？',
  '下一步我该改哪个参数？为什么？',
  '把这次实验解释给完全没学过机器学习的同学听。',
]

function extractAction(text: string): { text: string; action?: AgentAction } {
  const raw = (text || '').trim()
  const idx = raw.lastIndexOf('{"action"')
  if (idx < 0) return { text: raw }
  let candidate = raw.slice(idx).trim()
  candidate = candidate.replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '').trim()
  try {
    const obj = JSON.parse(candidate)
    if (obj.action === 'rerun' && obj.params && typeof obj.params === 'object') {
      return {
        text: raw.slice(0, idx).trimEnd(),
        action: { params: obj.params, reason: String(obj.reason || '') },
      }
    }
  } catch {
    /* 不是合法动作 JSON，保留原文 */
  }
  return { text: raw }
}

function loadSaved(): { messages?: Msg[]; runId?: string | null; level?: 'beginner' | 'advanced' } {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (!raw) return {}
    const data = JSON.parse(raw)
    return {
      messages: Array.isArray(data.messages)
        ? data.messages.filter((m: Msg) => m && m.role && m.content !== undefined)
        : undefined,
      runId: data.runId ?? null,
      level: data.level === 'advanced' ? 'advanced' : 'beginner',
    }
  } catch {
    return {}
  }
}

export function AssistantPage({
  lastRunId,
  prompt,
  onConsumePrompt,
  onOpenKnowledge,
  onOpenRun,
  acoContext,
  onClearAco,
}: {
  lastRunId: string | null
  prompt: { runId: string; text: string } | null
  onConsumePrompt: () => void
  onOpenKnowledge?: (id: string) => void
  onOpenRun?: (id: string) => void
  acoContext?: ACOContext | null
  onClearAco?: () => void
}) {
  const saved = useRef(loadSaved())

  const [settings, setSettings] = useState<LLMSettings | null>(null)
  const [settingsOpen, setSettingsOpen] = useState(
    () => new URLSearchParams(window.location.search).get('settings') === '1',
  )
  const [form, setForm] = useState({ base_url: '', model: '', apiKey: '', temperature: 0.3 })
  const [testing, setTesting] = useState(false)
  const [testMsg, setTestMsg] = useState('')
  const [saving, setSaving] = useState(false)

  const [runs, setRuns] = useState<RunSummary[]>([])
  const [algorithms, setAlgorithms] = useState<Algorithm[]>([])
  const [runId, setRunId] = useState<string | null>(saved.current.runId ?? lastRunId)
  const [level, setLevel] = useState<'beginner' | 'advanced'>(saved.current.level ?? 'beginner')
  const [mode, setMode] = useState<AgentMode>('chat')
  const [algoA, setAlgoA] = useState('')
  const [algoB, setAlgoB] = useState('')

  const [messages, setMessages] = useState<Msg[]>(
    saved.current.messages && saved.current.messages.length
      ? saved.current.messages
      : [{ role: 'assistant', content: GREETING }],
  )
  const [input, setInput] = useState('')
  const [streaming, setStreaming] = useState(false)
  const [notice, setNotice] = useState('')
  const [lastMode, setLastMode] = useState<'offline' | 'llm' | ''>('')
  const logRef = useRef<HTMLDivElement>(null)

  const applySettings = (s: LLMSettings) => {
    setSettings(s)
    setForm({ base_url: s.base_url, model: s.model, apiKey: '', temperature: s.temperature })
  }

  useEffect(() => {
    api.llmSettings().then(applySettings).catch(() => undefined)
    api.runs(12).then((r) => setRuns(r.items)).catch(() => undefined)
    api.algorithms().then((r) => {
      setAlgorithms(r.items)
      setAlgoA((cur) => cur || r.items[0]?.id || '')
      setAlgoB((cur) => cur || r.items[1]?.id || r.items[0]?.id || '')
    }).catch(() => undefined)
  }, [])

  useEffect(() => {
    if (lastRunId) setRunId((cur) => cur || lastRunId)
  }, [lastRunId])

  useEffect(() => {
    const run = runs.find((r) => r.id === runId)
    if (run?.algorithm_id) setAlgoA(run.algorithm_id)
  }, [runId, runs])

  useEffect(() => {
    logRef.current?.scrollTo({ top: logRef.current.scrollHeight, behavior: 'smooth' })
  }, [messages, streaming])

  useEffect(() => {
    try {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({ messages: messages.slice(-30), runId, level }),
      )
    } catch {
      /* ignore quota */
    }
  }, [messages, runId, level])

  const nameOf = (id: string) => algorithms.find((a) => a.id === id)?.name || id

  async function saveSettings(close = true): Promise<boolean> {
    setSaving(true)
    setTestMsg('')
    try {
      const next = await api.saveLLM({
        base_url: form.base_url,
        model: form.model,
        temperature: form.temperature,
        ...(form.apiKey.trim() ? { api_key: form.apiKey.trim() } : {}),
      })
      applySettings(next)
      setTestMsg('保存成功：已写入 data/settings.json，刷新或重启后会自动读取。')
      return true
    } catch (e: any) {
      setTestMsg(`保存失败：${e.message}`)
      return false
    } finally {
      setSaving(false)
    }
  }

  async function testConnection() {
    setTesting(true)
    setTestMsg('')
    try {
      const ok = await saveSettings(false)
      if (!ok) return
      const r = await api.testLLM()
      setTestMsg(r.ok ? `连接成功（${r.latency_ms ?? '—'} ms）` : `连接失败：${r.message}`)
    } catch (e: any) {
      setTestMsg(`连接失败：${e.message}`)
    } finally {
      setTesting(false)
    }
  }

  async function reloadSettings() {
    setTestMsg('')
    try {
      applySettings(await api.llmSettings())
      setTestMsg('已从本机重新载入配置')
    } catch (e: any) {
      setTestMsg(`载入失败：${e.message}`)
    }
  }

  async function send(
    text?: string,
    opts?: { runId?: string | null; mode?: AgentMode; compareWith?: string | null },
  ) {
    const message = (text ?? input).trim()
    if (!message || streaming) return
    const rid = opts?.runId !== undefined ? opts.runId : runId
    const useMode = opts?.mode ?? mode
    const history = messages.filter((m) => m.content).map((m) => ({ role: m.role, content: m.content }))
    setInput('')
    setNotice('')
    setMode(useMode)
    setMessages((prev) => [...prev, { role: 'user', content: message }, { role: 'assistant', content: '' }])
    setStreaming(true)
    try {
      await streamChat(
        {
          message,
          run_id: rid,
          history,
          mode: useMode,
          level,
          compare_with: opts?.compareWith ?? null,
          aco_context: acoContext ?? null,
        },
        (ev: StreamEvent) => {
          if (ev.type === 'meta') {
            setLastMode((ev.mode as 'offline' | 'llm') || 'offline')
            setNotice(ev.notice || '')
            if (ev.sources) {
              setMessages((prev) => {
                const next = [...prev]
                const last = next[next.length - 1]
                next[next.length - 1] = { ...last, sources: ev.sources }
                return next
              })
            }
          } else if (ev.type === 'delta') {
            setMessages((prev) => {
              const next = [...prev]
              const last = next[next.length - 1]
              next[next.length - 1] = { ...last, content: last.content + (ev.text || '') }
              return next
            })
          } else if (ev.type === 'sources' && ev.sources) {
            setMessages((prev) => {
              const next = [...prev]
              const last = next[next.length - 1]
              next[next.length - 1] = { ...last, sources: ev.sources }
              return next
            })
          } else if (ev.type === 'error') {
            setNotice(`在线模型出错：${ev.message || '未知错误'}`)
          }
        },
      )
    } catch (e: any) {
      setNotice(e.message)
      setMessages((prev) => {
        const next = [...prev]
        const last = next[next.length - 1]
        if (!last.content) next[next.length - 1] = { ...last, content: `出错了：${e.message}` }
        return next
      })
    } finally {
      setStreaming(false)
      setMessages((prev) => {
        const next = [...prev]
        const last = next[next.length - 1]
        if (last?.role === 'assistant') {
          const parsed = extractAction(last.content)
          next[next.length - 1] = { ...last, content: parsed.text, action: parsed.action || last.action }
        }
        return next
      })
    }
  }

  async function applyAction(index: number) {
    const msg = messages[index]
    const action = msg?.action
    if (!action || !runId) return
    setStreaming(true)
    setNotice('')
    try {
      const next = await api.rerun(runId, action.params)
      const summary = `${next.metrics.primary.label} ${fmt(next.metrics.primary.value, next.metrics.primary.format)}`
      setMessages((prev) => {
        const copy = [...prev]
        copy[index] = {
          ...copy[index],
          action: { ...action, applied: true, newRunId: next.id, summary },
        }
        return copy
      })
    } catch (e: any) {
      setNotice(`重跑失败：${e.message}`)
    } finally {
      setStreaming(false)
    }
  }

  useEffect(() => {
    if (!prompt) return
    setRunId(prompt.runId)
    send(prompt.text, { runId: prompt.runId, mode: 'chat' })
    onConsumePrompt()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [prompt])

  const configured = !!settings?.configured
  const statusMode = lastMode || (configured ? 'llm' : 'offline')
  const suggestions = acoContext
    ? [
        '这次蚁群搜索的结果说明什么？',
        'alpha 调大会不会更容易早熟？',
        'ACO 和最近邻基线比，谁更好？为什么？',
        '收敛曲线变平了，是收敛还是锁死了？',
      ]
    : runId
      ? RUN_SUGGESTIONS
      : GENERAL_SUGGESTIONS
  const canCompare = !!algoA && !!algoB && algoA !== algoB

  return (
    <div>
      <div className="eyebrow">智能助手</div>
      <h1 className="page-title">卡住的时候，直接问</h1>
      <p className="page-sub">
        它会结合你选中的实验数字回答，也能系统讲解算法、出题自测、做算法对比。没配置模型时自动使用离线知识库。
      </p>

      <TeacherNotes items={[
        '先让学生自己提问，不要替他们问；问题暴露理解缺口。',
        '选一次实验再问“为什么”，让回答绑定真实数字。',
        '用「苏格拉底提问」一次一问，逼学生先给出自己的判断。',
        '回答下方的引用卡可以点开，回到原理核对，不要只信模型。',
      ]} />

      <div className="assistant-toolbar">
        <span className={`chip ${statusMode === 'llm' ? 'chip-green' : 'chip-amber'}`}>
          {statusMode === 'llm' ? `在线模型 · ${settings?.model || '已配置'}` : '离线知识库'}
        </span>
        <select className="select run-select" value={runId || ''}
                onChange={(e) => {
                  setRunId(e.target.value || null)
                  if (acoContext && onClearAco) onClearAco()
                }}>
          <option value="">不关联实验（只问概念）</option>
          {runs.map((r) => (
            <option key={r.id} value={r.id}>
              {r.algorithm_name} · {r.dataset_name} · {new Date(r.created_at).toLocaleDateString('zh-CN')}
            </option>
          ))}
        </select>
        {acoContext && (
          <>
            <span className="chip chip-amber tiny">
              蚁群优化 · {acoContext.n_cities} 城市 / {acoContext.iterations} 代
            </span>
            <button className="btn btn-quiet btn-sm" onClick={onClearAco}>移除上下文</button>
          </>
        )}
        <div className="seg">
          <button className={level === 'beginner' ? 'active' : ''} onClick={() => setLevel('beginner')}>入门</button>
          <button className={level === 'advanced' ? 'active' : ''} onClick={() => setLevel('advanced')}>进阶</button>
        </div>
        <button className="btn btn-ghost btn-sm" onClick={() => setSettingsOpen((v) => !v)}>
          {settingsOpen ? '收起设置' : '模型设置'}
        </button>
        <button
          className="btn btn-quiet btn-sm"
          onClick={() => {
            setMessages([{ role: 'assistant', content: '对话已清空。可以继续问，或者换一种教学方式。' }])
            setNotice('')
            try { localStorage.removeItem(STORAGE_KEY) } catch { /* ignore */ }
          }}
        >
          清空对话
        </button>
      </div>

      <div className="assistant-modes">
        <button className="btn btn-ghost btn-sm" onClick={() => send(`请系统讲解「${nameOf(algoA)}」`, { mode: 'lesson' })}
                disabled={streaming || !algoA}>
          系统讲解
        </button>
        <button className="btn btn-ghost btn-sm" onClick={() => send('出 3 道由浅入深的自测题考我', { mode: 'quiz' })}
                disabled={streaming}>
          出题自测
        </button>
        <select className="select mode-select" value={algoA} onChange={(e) => setAlgoA(e.target.value)}>
          {algorithms.map((a) => <option key={a.id} value={a.id}>{a.name}</option>)}
        </select>
        <span className="tiny faint">对比</span>
        <select className="select mode-select" value={algoB} onChange={(e) => setAlgoB(e.target.value)}>
          {algorithms.map((a) => <option key={a.id} value={a.id}>{a.name}</option>)}
        </select>
        <button className="btn btn-ghost btn-sm"
                onClick={() => send(`对比「${nameOf(algoA)}」和「${nameOf(algoB)}」`, { mode: 'compare', compareWith: algoB })}
                disabled={streaming || !canCompare}>
          开始对比
        </button>
        <button className="btn btn-ghost btn-sm"
                onClick={() => send('请解释这次实验的结果：结论、最需要注意的问题、下一步怎么改。', { mode: 'chat' })}
                disabled={streaming || !runId}>
          解释这次结果
        </button>
        <button className="btn btn-ghost btn-sm"
                onClick={() => send(`请用苏格拉底式提问引导我理解「${nameOf(algoA)}」，一次只问一个问题，等我想一想。`, { mode: 'socratic' })}
                disabled={streaming || !algoA}>
          苏格拉底提问
        </button>
      </div>

      {settingsOpen && (
        <div className="card card-pad settings-panel">
          <div className="row" style={{ justifyContent: 'space-between' }}>
            <div>
              <h3 className="section-title" style={{ fontSize: 16 }}>模型设置</h3>
              <div className="section-sub" style={{ marginBottom: 0 }}>
                兼容 OpenAI 协议的接口都可以用：DeepSeek、通义千问、Kimi、vLLM、Ollama…
              </div>
            </div>
            <span className="chip chip-slate tiny">Key 只保存在本机</span>
          </div>

          <div className={`settings-status ${settings?.has_key ? 'ok' : 'missing'}`}>
            <span className="dot" />
            {settings?.has_key ? (
              <span>
                已保存到本机：<code>{settings.key_hint}</code>
                <span className="muted"> · 刷新页面或重启服务后自动读取</span>
              </span>
            ) : (
              <span>还没有保存 Key。填好后点「保存并应用」，之后刷新不会丢失。</span>
            )}
            <button className="btn btn-quiet btn-sm" onClick={reloadSettings}>从本机重新载入</button>
          </div>

          <div className="grid-2" style={{ marginTop: 14 }}>
            <label className="field">
              <span className="label">接口地址 Base URL</span>
              <input className="input" value={form.base_url} placeholder="https://api.deepseek.com/v1"
                     onChange={(e) => setForm({ ...form, base_url: e.target.value })} />
              <span className="help">填到 /v1 即可，不要带 /chat/completions。</span>
            </label>
            <label className="field">
              <span className="label">模型名</span>
              <input className="input" value={form.model} placeholder="deepseek-chat"
                     onChange={(e) => setForm({ ...form, model: e.target.value })} />
              <span className="help">例如 deepseek-chat、qwen-plus、gpt-4o-mini。</span>
            </label>
            <label className="field">
              <span className="label">API Key</span>
              <input className="input" type="password" value={form.apiKey}
                     placeholder={settings?.has_key ? `已保存 ${settings.key_hint}（留空则不修改）` : 'sk-...'}
                     onChange={(e) => setForm({ ...form, apiKey: e.target.value })}
                     onKeyDown={(e) => { if (e.key === 'Enter') void saveSettings(false) }} />
              <span className="help">
                {settings?.source === 'env'
                  ? '当前读取的是环境变量里的 Key；在界面保存会覆盖它。'
                  : '保存在 data/settings.json，不会上传到任何地方。'}
              </span>
            </label>
            <label className="field">
              <span className="label">温度 temperature：<span className="mono">{form.temperature.toFixed(1)}</span></span>
              <input type="range" min={0} max={1.2} step={0.1} value={form.temperature}
                     onChange={(e) => setForm({ ...form, temperature: Number(e.target.value) })} />
              <span className="help">讲解类建议 0.2–0.4；太高容易跑题。</span>
            </label>
          </div>
          <div className="row" style={{ marginTop: 14 }}>
            <button className="btn btn-primary btn-sm" onClick={() => saveSettings(false)} disabled={saving}>
              {saving ? '保存中…' : '保存并应用'}
            </button>
            <button className="btn btn-ghost btn-sm" onClick={testConnection} disabled={testing || saving}>
              {testing ? '测试中…' : '保存并测试连接'}
            </button>
            {settings?.has_key && (
              <button className="btn btn-quiet btn-sm"
                      onClick={async () => {
                        const s = await api.saveLLM({ clear_key: true })
                        applySettings(s)
                        setTestMsg('已清除 Key，回到离线模式。')
                      }}>
                清除 Key
              </button>
            )}
            {testMsg && (
              <span className="small" style={{ color: testMsg.includes('成功') || testMsg.includes('已保存') ? 'var(--green)' : 'var(--red)' }}>
                {testMsg}
              </span>
            )}
          </div>
          <p className="help" style={{ marginTop: 10 }}>
            没有 Key 也能用：助手会基于 31 张知识卡（18 算法 + 13 概念）与当前实验结果回答。
          </p>
        </div>
      )}

      {notice && <div className="notice" style={{ marginBottom: 12 }}>{notice}</div>}

      <div className="card card-pad">
        <div className="chat-log" ref={logRef}>
          {messages.map((m, i) => (
            <div className={`msg ${m.role === 'user' ? 'me' : ''}`} key={i}>
              <div className="avatar">{m.role === 'user' ? '我' : '助'}</div>
              <div className="bubble">
                {m.role === 'assistant' ? (
                  m.content
                    ? <RichText text={m.content} />
                    : (streaming && i === messages.length - 1 ? <span className="spinner dark" /> : null)
                ) : (
                  m.content
                )}
                {m.role === 'assistant' && m.sources && m.sources.length > 0 && (
                  <div className="msg-sources">
                    <span className="tiny faint">参考</span>
                    {m.sources.map((s) => (
                      <button key={s.id} onClick={() => onOpenKnowledge?.(s.id)} title="打开知识卡">
                        {s.name}
                      </button>
                    ))}
                  </div>
                )}
                {m.role === 'assistant' && m.action && (
                  <div className="agent-action">
                    <div className="small">
                      <b>建议操作</b>：
                      {Object.entries(m.action.params).map(([k, v]) => `${k}=${v}`).join('，')}
                      {m.action.reason && <span className="muted">（{m.action.reason}）</span>}
                    </div>
                    {m.action.applied ? (
                      <div className="row" style={{ marginTop: 6 }}>
                        <span className="tiny" style={{ color: 'var(--green)' }}>
                          已重跑：{m.action.summary}
                        </span>
                        {m.action.newRunId && onOpenRun && (
                          <button className="btn btn-ghost btn-sm" onClick={() => onOpenRun(m.action!.newRunId!)}>
                            打开新结果
                          </button>
                        )}
                      </div>
                    ) : (
                      <button className="btn btn-primary btn-sm" style={{ marginTop: 6 }}
                              onClick={() => applyAction(i)} disabled={streaming}>
                        按建议重跑
                      </button>
                    )}
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>

        <div className="suggest" style={{ margin: '14px 0' }}>
          {suggestions.map((s) => (
            <button key={s} onClick={() => send(s, { mode: 'chat' })} disabled={streaming}>{s}</button>
          ))}
        </div>

        <div className="row chat-input">
          <input
            className="input"
            placeholder={runId ? '问这次实验的具体问题，例如：为什么测试集比训练集低这么多？' : '问一个概念，例如：为什么 k 大了边界会变平滑？'}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && send()}
            disabled={streaming}
          />
          <button className="btn btn-primary" onClick={() => send()} disabled={streaming || !input.trim()}>
            {streaming ? '回答中…' : '发送'}
          </button>
        </div>
      </div>

      <div className="card card-pad" style={{ marginTop: 16 }}>
        <h3 className="section-title" style={{ fontSize: 15 }}>它是怎么回答的</h3>
        <div className="small muted" style={{ lineHeight: 1.8, marginTop: 6 }}>
          上下文 = 实验摘要（算法、参数、指标、诊断、重要特征）+ 检索到的知识卡。实验数字只能来自上下文；
          算法原理允许模型补充，但超出卡片会标注“拓展”。回答下方会列出引用来源，点开就是知识卡。
          接口：<code>POST /api/agent/stream</code>（SSE）与 <code>POST /api/agent/chat</code>（一次性）。
        </div>
      </div>
    </div>
  )
}
