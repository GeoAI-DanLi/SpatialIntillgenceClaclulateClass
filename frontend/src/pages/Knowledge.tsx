import { useEffect, useState } from 'react'
import { api } from '../api'
import { TeacherNotes } from '../components/TeacherNotes'
import type { KnowledgeCard, Task } from '../types'
import { TASK_LABEL } from '../types'

const TASKS: Task[] = ['classification', 'regression', 'clustering', 'reduction']

const GROUPS: { key: Task | 'concept'; label: string }[] = [
  { key: 'classification', label: '分类' },
  { key: 'regression', label: '回归' },
  { key: 'clustering', label: '聚类' },
  { key: 'reduction', label: '降维' },
  { key: 'concept', label: '概念' },
]

const labelOf = (task: string) => (task === 'concept' ? '概念' : TASK_LABEL[task as Task] || task)

const KNOWLEDGE_TO_ALGO: Record<string, string> = {
  linear_regression: 'linear',
  tree_regression: 'tree_reg',
  forest_regression: 'forest_reg',
}

export function KnowledgePage({ onOpen }: { onOpen: (id: string) => void }) {
  const [items, setItems] = useState<{ id: string; name: string; task: string; tagline: string }[]>([])
  const [filter, setFilter] = useState<Task | 'concept' | 'all'>('all')

  useEffect(() => {
    api.knowledgeList().then((r) => setItems(r.items)).catch(() => undefined)
  }, [])

  const visible = filter === 'all' ? items : items.filter((i) => i.task === filter)

  return (
    <div>
      <div className="eyebrow">算法图谱</div>
      <h1 className="page-title">每个算法，都值得被讲清楚</h1>
      <p className="page-sub">
        18 个算法 + 12 个概念：直觉、步骤、公式、参数、常见误区、适用场景，还有两个自测问题。
        看懂一张卡，再去跑一次实验，效果最好。
      </p>

      <TeacherNotes items={[
        '先问学生“如果让你一句话解释它，你会怎么说”，再展开直觉。',
        '步骤不要念，挑一步问：为什么这里要这样做？',
        '用「常见误区」做反例提问，比直接讲正确做法更有效。',
        '最后让学生回到工作台跑一次，用结果验证刚才的解释。',
      ]} />

      <div className="seg" style={{ margin: '22px 0 18px' }}>
        <button className={filter === 'all' ? 'active' : ''} onClick={() => setFilter('all')}>全部</button>
        {GROUPS.map((g) => (
          <button key={g.key} className={filter === g.key ? 'active' : ''} onClick={() => setFilter(g.key)}>
            {g.label}
          </button>
        ))}
      </div>

      {GROUPS.filter((g) => filter === 'all' || filter === g.key).map((g) => {
        const group = visible.filter((i) => i.task === g.key)
        if (!group.length) return null
        return (
          <section key={g.key} style={{ marginBottom: 30 }}>
            <h2 className="section-title" style={{ marginBottom: 10 }}>
              {g.label} <span className="faint small">· {group.length}</span>
            </h2>
            <div className="k-grid">
              {group.map((k) => (
                <div className="k-card" key={k.id} onClick={() => onOpen(k.id)}>
                  <div className="n">
                    {k.name}
                    <span className="tag">{labelOf(k.task)}</span>
                  </div>
                  <div className="t">{k.tagline}</div>
                </div>
              ))}
            </div>
          </section>
        )
      })}
    </div>
  )
}

export function KnowledgeDrawer({
  id,
  onClose,
  onUse,
}: {
  id: string | null
  onClose: () => void
  onUse: (algorithmId: string) => void
}) {
  const [card, setCard] = useState<KnowledgeCard | null>(null)
  const [current, setCurrent] = useState<string | null>(id)

  useEffect(() => setCurrent(id), [id])

  useEffect(() => {
    if (!current) {
      setCard(null)
      return
    }
    api.knowledge(current).then(setCard).catch(() => setCard(null))
  }, [current])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  if (!id) return null

  return (
    <div className="drawer-mask" onClick={onClose}>
      <div className="drawer" onClick={(e) => e.stopPropagation()}>
        {card ? (
          <>
            <div className="row" style={{ justifyContent: 'space-between', marginBottom: 6 }}>
              <span className="chip chip-soft">{labelOf(card.task)}</span>
              <button className="btn btn-quiet btn-sm" onClick={onClose}>关闭 ✕</button>
            </div>
            <h2>{card.name}</h2>
            <p className="muted" style={{ marginTop: 6 }}>{card.tagline}</p>

            <div className="k-section">
              <h3>一句话直觉</h3>
              <p style={{ fontSize: 13.5, color: 'var(--ink-2)', lineHeight: 1.8 }}>{card.intuition}</p>
            </div>

            <div className="k-section">
              <h3>它是怎么做的</h3>
              <ol className="k-list">
                {card.steps.map((s, i) => <li key={i}>{s}</li>)}
              </ol>
            </div>

            <div className="k-section">
              <h3>核心式子</h3>
              <div className="formula">{card.formula}</div>
            </div>

            <div className="k-section">
              <h3>参数在做什么</h3>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                {card.params.map((p) => (
                  <div key={p.name}>
                    <span className="mono small" style={{ color: 'var(--primary)' }}>{p.name}</span>
                    <span className="small" style={{ color: 'var(--ink-2)' }}>　{p.meaning}</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="k-section">
              <h3>容易踩的坑</h3>
              <ul className="k-list">
                {card.pitfalls.map((p, i) => <li key={i}>{p}</li>)}
              </ul>
            </div>

            <div className="k-section">
              <h3>什么时候用它</h3>
              <div className="row">
                {card.when_to_use.map((w) => <span className="chip" key={w}>{w}</span>)}
              </div>
            </div>

            <div className="k-section">
              <h3>自测</h3>
              {card.quiz.map((q, i) => (
                <details className="quiz" key={i}>
                  <summary>{q.q}</summary>
                  <p>{q.a}</p>
                </details>
              ))}
            </div>

            {card.related.length > 0 && (
              <div className="k-section">
                <h3>相关算法</h3>
                <div className="row">
                  {card.related.map((r) => (
                    <button key={r} className="btn btn-ghost btn-sm" onClick={() => setCurrent(r)}>
                      {r}
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div className="row" style={{ marginTop: 26 }}>
              {card.task !== 'concept' && (
                <button
                  className="btn btn-primary"
                  onClick={() => {
                    onUse(KNOWLEDGE_TO_ALGO[card.id] || card.id)
                    onClose()
                  }}
                >
                  用这个算法做一次实验 →
                </button>
              )}
              <button className="btn btn-ghost" onClick={onClose}>关闭</button>
            </div>
          </>
        ) : (
          <div className="empty">加载中…</div>
        )}
      </div>
    </div>
  )
}
