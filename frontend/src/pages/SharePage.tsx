import { useEffect, useState } from 'react'
import { api } from '../api'
import type { RunResult } from '../types'
import { ResultView } from './ResultView'

export function SharePage({ token, onOpenKnowledge }: { token: string; onOpenKnowledge: (id: string) => void }) {
  const [result, setResult] = useState<RunResult | null>(null)
  const [error, setError] = useState('')

  useEffect(() => {
    setResult(null)
    setError('')
    api.publicShare(token).then(setResult).catch((e) => setError(e.message))
  }, [token])

  if (error) {
    return (
      <div className="empty" style={{ paddingTop: 80 }}>
        <div className="icon">◇</div>
        <div>分享链接不存在或已失效。</div>
        <div className="small muted">{error}</div>
      </div>
    )
  }

  if (!result) return <div className="empty">加载中…</div>

  return (
    <div>
      <div className="share-banner">
        <span className="chip chip-soft">只读分享</span>
        <span className="small muted">这是一次实验的公开快照；原始数据文件不会被分享。</span>
        <a className="btn btn-ghost btn-sm" href={`/api/public/shares/${token}/report?format=html`} target="_blank" rel="noreferrer">
          打开报告
        </a>
      </div>
      <ResultView
        result={result}
        readOnly
        reportBase={`/api/public/shares/${token}/report`}
        onOpenKnowledge={onOpenKnowledge}
      />
    </div>
  )
}
