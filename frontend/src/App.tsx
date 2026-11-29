import { useEffect, useState } from 'react'
import { api } from './api'
import { ModeContext } from './mode'
import { Workbench } from './pages/Workbench'
import { KnowledgeDrawer, KnowledgePage } from './pages/Knowledge'
import { HistoryPage } from './pages/History'
import { AssistantPage } from './pages/Assistant'
import { ComparePage } from './pages/ComparePage'
import { PracticePage } from './pages/PracticePage'
import { OptimizationPage } from './pages/OptimizationPage'
import { SharePage } from './pages/SharePage'
import type { ACOContext } from './types'

type View = 'workbench' | 'history' | 'knowledge' | 'assistant' | 'compare' | 'practice' | 'optimize' | 'share'

const NAV: { key: View; label: string }[] = [
  { key: 'workbench', label: '实验工作台' },
  { key: 'knowledge', label: '算法图谱' },
  { key: 'history', label: '实验历史' },
  { key: 'compare', label: '对照实验' },
  { key: 'practice', label: '练习' },
  { key: 'optimize', label: '优化实验室' },
  { key: 'assistant', label: '智能助手' },
]

function parseHash(): { view: View; runId: string | null; token: string | null } {
  const h = window.location.hash.replace(/^#\/?/, '')
  if (h.startsWith('share/')) return { view: 'share', runId: null, token: decodeURIComponent(h.slice(6)) }
  if (h.startsWith('history/')) return { view: 'history', runId: decodeURIComponent(h.slice(8)), token: null }
  const view = (NAV.some((n) => n.key === h) ? h : 'workbench') as View
  return { view, runId: null, token: null }
}

export default function App() {
  const initial = parseHash()
  const [view, setView] = useState<View>(initial.view)
  const [historyRunId, setHistoryRunId] = useState<string | null>(initial.runId)
  const [shareToken, setShareToken] = useState<string | null>(initial.token)
  const [compareSeed, setCompareSeed] = useState<string | null>(null)
  const [visited, setVisited] = useState<View[]>(['workbench'])
  const [teacher, setTeacher] = useState(() => localStorage.getItem('mlstudio.teacher') === '1')
  const [appMode, setAppMode] = useState<'both' | 'teacher' | 'student'>('both')
  const [presenting, setPresenting] = useState(false)
  const [scaffold, setScaffold] = useState(false)
  const [notes, setNotes] = useState(true)
  const [knowledgeId, setKnowledgeId] = useState<string | null>(null)
  const [pendingAlgorithm, setPendingAlgorithm] = useState<string | null>(null)
  const [lastRunId, setLastRunId] = useState<string | null>(null)
  const [assistantPrompt, setAssistantPrompt] = useState<{ runId: string; text: string } | null>(null)
  const [assistantAco, setAssistantAco] = useState<ACOContext | null>(null)

  useEffect(() => {
    api.appConfig().then((c) => {
      setAppMode(c.mode)
      if (c.mode === 'student') setTeacher(false)
      if (c.mode === 'teacher') setTeacher(true)
    }).catch(() => undefined)
  }, [])

  useEffect(() => {
    const onHash = () => {
      const p = parseHash()
      setView(p.view)
      setHistoryRunId(p.runId)
      setShareToken(p.token)
      setKnowledgeId(null)
    }
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  useEffect(() => {
    setVisited((v) => (v.includes(view) ? v : [...v, view]))
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }, [view])

  useEffect(() => {
    document.body.classList.toggle('teacher', teacher)
    document.body.classList.toggle('presenting', presenting && teacher)
    document.body.classList.toggle('hide-scaffold', teacher && !scaffold)
    localStorage.setItem('mlstudio.teacher', teacher ? '1' : '0')
  }, [teacher, presenting, scaffold])

  async function togglePresent(next: boolean) {
    setPresenting(next)
    try {
      if (next && !document.fullscreenElement) await document.documentElement.requestFullscreen()
      if (!next && document.fullscreenElement) await document.exitFullscreen()
    } catch {
      /* 浏览器可能拒绝全屏，仍保留演示布局 */
    }
  }

  const go = (v: View) => {
    setKnowledgeId(null)
    window.location.hash = `#/${v}`
    setView(v)
  }

  const useAlgorithm = (id: string) => {
    setPendingAlgorithm(id)
    go('workbench')
  }

  const askAI = (runId: string) => {
    setAssistantAco(null)
    setLastRunId(runId)
    setAssistantPrompt({
      runId,
      text: '请结合这次实验的结果，用教学口吻讲解：结论是什么、最需要注意的问题、下一步该怎么改。',
    })
    go('assistant')
  }

  const askAIWith = (text: string) => {
    setAssistantAco(null)
    setAssistantPrompt({ runId: '', text })
    go('assistant')
  }

  const askACO = (ctx: ACOContext, text: string) => {
    setAssistantAco(ctx)
    setAssistantPrompt({ runId: '', text })
    go('assistant')
  }

  const openRun = (runId: string) => {
    setHistoryRunId(runId)
    window.location.hash = `#/history/${runId}`
    setView('history')
  }

  useEffect(() => {
    if (!teacher) setPresenting(false)
  }, [teacher])

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      const el = e.target as HTMLElement | null
      const typing = !!el && (['INPUT', 'TEXTAREA', 'SELECT'].includes(el.tagName) || el.isContentEditable)
      if (typing) return
      if (e.key === 'f' || e.key === 'F') {
        if (!teacher) return
        e.preventDefault()
        togglePresent(!presenting)
      } else if (e.key === 'Escape') {
        if (presenting) togglePresent(false)
      } else if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
        const delta = e.key === 'ArrowRight' ? 1 : -1
        window.dispatchEvent(new CustomEvent('mlstudio:step', { detail: delta }))
        window.dispatchEvent(new CustomEvent('mlstudio:reveal', { detail: delta }))
      } else if (e.key === 'd' || e.key === 'D') {
        window.dispatchEvent(new CustomEvent('mlstudio:diag'))
      } else if (e.key === 'c' || e.key === 'C') {
        if (teacher) go('compare')
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [teacher, presenting])

  return (
    <ModeContext.Provider
      value={{
        teacher, presenting, scaffold, notes,
        setPresenting: (v) => { void togglePresent(v) },
        setScaffold, setNotes,
      }}
    >
      <div className="app-shell">
      <header className="topbar">
        <div className="brand" onClick={() => go('workbench')}>
          <div className="brand-mark">ML</div>
          <div className="brand-text">
            <div className="n">ML Studio</div>
            <div className="s">机器学习教学实验平台</div>
          </div>
        </div>
        <nav className="nav">
          {NAV.map((n) => (
            <button key={n.key} className={view === n.key ? 'active' : ''} onClick={() => go(n.key)}>
              {n.label}
            </button>
          ))}
        </nav>
        <div className="topbar-right">
          {appMode === 'both' && (
            <button className={`teacher-toggle${teacher ? ' on' : ''}`} onClick={() => setTeacher((t) => !t)}>
              <span className="dot" />
              教师模式
            </button>
          )}
          {appMode !== 'both' && (
            <span className="chip chip-soft tiny">{appMode === 'teacher' ? '教师版' : '学生版'}</span>
          )}
        </div>
      </header>

      <main className="main">
        <div style={{ display: view === 'workbench' ? 'block' : 'none' }}>
          <Workbench
            active={view === 'workbench'}
            pendingAlgorithm={pendingAlgorithm}
            onConsumePending={() => setPendingAlgorithm(null)}
            onOpenKnowledge={(id) => setKnowledgeId(id)}
            onRunComplete={(id) => setLastRunId(id)}
            onAskAI={askAI}
          />
        </div>

        {visited.includes('knowledge') && (
          <div style={{ display: view === 'knowledge' ? 'block' : 'none' }}>
            <KnowledgePage onOpen={(id) => setKnowledgeId(id)} />
          </div>
        )}

        {visited.includes('history') && (
          <div style={{ display: view === 'history' ? 'block' : 'none' }}>
            <HistoryPage
              onOpenKnowledge={(id) => setKnowledgeId(id)}
              initialRunId={historyRunId}
              onAskAI={askAI}
              onCompare={(id) => { setCompareSeed(id); go('compare') }}
            />
          </div>
        )}

        {visited.includes('compare') && (
          <div style={{ display: view === 'compare' ? 'block' : 'none' }}>
            <ComparePage initialId={compareSeed} onOpenRun={openRun} />
          </div>
        )}

        {visited.includes('practice') && (
          <div style={{ display: view === 'practice' ? 'block' : 'none' }}>
            <PracticePage onAsk={askAIWith} />
          </div>
        )}

        {visited.includes('optimize') && (
          <div style={{ display: view === 'optimize' ? 'block' : 'none' }}>
            <OptimizationPage onAskAI={askACO} />
          </div>
        )}

        {view === 'share' && shareToken && (
          <SharePage token={shareToken} onOpenKnowledge={(id) => setKnowledgeId(id)} />
        )}

        {visited.includes('assistant') && (
          <div style={{ display: view === 'assistant' ? 'block' : 'none' }}>
            <AssistantPage
              lastRunId={lastRunId}
              prompt={assistantPrompt}
              onConsumePrompt={() => setAssistantPrompt(null)}
              onOpenKnowledge={(id) => setKnowledgeId(id)}
              onOpenRun={openRun}
              acoContext={assistantAco}
              onClearAco={() => setAssistantAco(null)}
            />
          </div>
        )}
      </main>

      <footer className="footer">
        ML Studio · 用于课堂演示与初学者实验 · 指标与解读由本地规则生成，不依赖联网
        <a href="/api/manual" target="_blank" rel="noreferrer" style={{ marginLeft: 12 }}>使用说明书</a>
      </footer>

      <KnowledgeDrawer id={knowledgeId} onClose={() => setKnowledgeId(null)} onUse={useAlgorithm} />

      {teacher && !presenting && (
        <div className="teacher-dock">
          <button onClick={() => togglePresent(true)}>演示 <kbd>F</kbd></button>
          <button onClick={() => setScaffold((v) => !v)}>
            {scaffold ? '隐藏学生提示' : '显示学生提示'}
          </button>
          <button onClick={() => setNotes((v) => !v)}>{notes ? '隐藏提纲' : '显示提纲'}</button>
        </div>
      )}

      {presenting && (
        <button className="present-exit" onClick={() => togglePresent(false)}>
          退出演示 <kbd>Esc</kbd>
        </button>
      )}
      </div>
    </ModeContext.Provider>
  )
}
