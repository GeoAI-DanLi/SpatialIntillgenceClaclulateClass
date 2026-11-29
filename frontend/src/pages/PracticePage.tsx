import { useEffect, useMemo, useState } from 'react'
import { api } from '../api'
import { TeacherNotes } from '../components/TeacherNotes'
import type { Algorithm, QuizPayload } from '../types'

const MASTERY_KEY = 'mlstudio.mastery.v1'
const WRONG_KEY = 'mlstudio.wrong.v1'

interface Mastery {
  attempts: number
  correct: number
}

interface WrongItem {
  id: string
  algorithm: string
  stem: string
  chosen: string
  answer: string
  explanation: string
  at: string
}

function load<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key)
    return raw ? { ...fallback, ...JSON.parse(raw) } : fallback
  } catch {
    return fallback
  }
}

export function PracticePage({ onAsk }: { onAsk: (text: string) => void }) {
  const [algorithms, setAlgorithms] = useState<Algorithm[]>([])
  const [algo, setAlgo] = useState('knn')
  const [quiz, setQuiz] = useState<QuizPayload | null>(null)
  const [answers, setAnswers] = useState<Record<number, number>>({})
  const [revealed, setRevealed] = useState<Record<number, boolean>>({})
  const [selfGraded, setSelfGraded] = useState<Record<number, boolean>>({})
  const [submitted, setSubmitted] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [mastery, setMastery] = useState<Record<string, Mastery>>(() => load(MASTERY_KEY, {}))
  const [wrong, setWrong] = useState<WrongItem[]>(() => {
    try {
      const raw = localStorage.getItem(WRONG_KEY)
      return raw ? JSON.parse(raw) : []
    } catch {
      return []
    }
  })

  useEffect(() => {
    api.algorithms().then((r) => setAlgorithms(r.items)).catch(() => undefined)
  }, [])

  useEffect(() => {
    localStorage.setItem(MASTERY_KEY, JSON.stringify(mastery))
  }, [mastery])
  useEffect(() => {
    localStorage.setItem(WRONG_KEY, JSON.stringify(wrong.slice(0, 100)))
  }, [wrong])

  const nameOf = useMemo(
    () => (id: string) => algorithms.find((a) => a.id === id)?.name || id,
    [algorithms],
  )

  async function generate() {
    setLoading(true)
    setError('')
    setQuiz(null)
    setAnswers({})
    setRevealed({})
    setSelfGraded({})
    setSubmitted(false)
    try {
      setQuiz(await api.quiz(algo, 3))
    } catch (e: any) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  function bump(correct: number, total: number) {
    setMastery((m) => {
      const cur = m[algo] || { attempts: 0, correct: 0 }
      return { ...m, [algo]: { attempts: cur.attempts + total, correct: cur.correct + correct } }
    })
  }

  function submit() {
    if (!quiz) return
    let correct = 0
    let total = 0
    const newWrong: WrongItem[] = []
    quiz.questions.forEach((q, i) => {
      if (q.open) return
      total += 1
      const chosen = answers[i]
      if (chosen === q.answer) correct += 1
      else {
        newWrong.push({
          id: `${Date.now()}-${i}`,
          algorithm: quiz.algorithm.name,
          stem: q.stem,
          chosen: chosen !== undefined ? q.options[chosen] : '未作答',
          answer: q.answer !== null ? q.options[q.answer] : '',
          explanation: q.explanation,
          at: new Date().toISOString(),
        })
      }
    })
    if (total > 0) bump(correct, total)
    if (newWrong.length) setWrong((w) => [...newWrong, ...w])
    setSubmitted(true)
  }

  function selfGrade(i: number, correct: boolean, q: any) {
    setSelfGraded({ ...selfGraded, [i]: correct })
    bump(correct ? 1 : 0, 1)
    if (!correct) {
      setWrong((w) => [{
        id: `${Date.now()}-${i}`,
        algorithm: quiz?.algorithm.name || '',
        stem: q.stem,
        chosen: '（开放题）',
        answer: q.explanation,
        explanation: q.explanation,
        at: new Date().toISOString(),
      }, ...w])
    }
  }

  const score = quiz
    ? quiz.questions.filter((q, i) => !q.open && answers[i] === q.answer).length
    : 0
  const mcqCount = quiz ? quiz.questions.filter((q) => !q.open).length : 0

  return (
    <div>
      <div className="eyebrow">练习</div>
      <h1 className="page-title">做题，是检验“学会”的最短路径</h1>
      <p className="page-sub">
        按算法生成单选题；答错自动进入错题本，掌握度按算法累计。离线时使用知识卡里的开放题。
      </p>

      <TeacherNotes items={[
        '先让学生独立作答，不要一上来讨论；提交后再揭示答案。',
        '错题先问“你当时怎么想的”，再讲正确思路，避免只报答案。',
        '看掌握度条：哪个算法普遍低，就回到知识卡或重跑一次实验。',
        '最后让学生用「问助手讲这道题」追问一步，确认真的理解。',
      ]} />

      <div className="card card-pad" style={{ marginTop: 20 }}>
        <div className="row" style={{ justifyContent: 'space-between' }}>
          <div className="row">
            <select className="select" style={{ width: 220 }} value={algo} onChange={(e) => setAlgo(e.target.value)}>
              {algorithms.map((a) => <option key={a.id} value={a.id}>{a.name}</option>)}
            </select>
            <button className="btn btn-primary" onClick={generate} disabled={loading}>
              {loading ? '出题中…' : '生成 3 道题'}
            </button>
          </div>
          <div className="small muted">
            掌握度：{mastery[algo] ? `${Math.round((mastery[algo].correct / Math.max(1, mastery[algo].attempts)) * 100)}%（${mastery[algo].correct}/${mastery[algo].attempts}）` : '还没有记录'}
          </div>
        </div>
        {error && <div className="error-banner" style={{ marginTop: 10 }}>{error}</div>}
        {quiz?.notice && <div className="notice" style={{ marginTop: 10 }}>{quiz.notice}</div>}
      </div>

      {quiz && (
        <div className="card card-pad" style={{ marginTop: 16 }}>
          <div className="row" style={{ justifyContent: 'space-between' }}>
            <h3 className="section-title" style={{ fontSize: 17 }}>{quiz.algorithm.name} · 小测</h3>
            {submitted && mcqCount > 0 && <span className="chip chip-green">{score} / {mcqCount} 正确</span>}
          </div>
          {quiz.questions.map((q, i) => (
            <div className="quiz-block" key={i}>
              <div className="quiz-stem"><span className="quiz-index">{i + 1}</span>{q.stem}</div>
              {q.open ? (
                <div style={{ marginTop: 8 }}>
                  {!revealed[i] ? (
                    <button className="btn btn-ghost btn-sm" onClick={() => setRevealed({ ...revealed, [i]: true })}>
                      查看参考答案
                    </button>
                  ) : (
                    <>
                      <p className="small" style={{ color: 'var(--ink-2)' }}>{q.explanation}</p>
                      <div className="row" style={{ marginTop: 6 }}>
                        <button className={`btn btn-sm ${selfGraded[i] === true ? 'btn-primary' : 'btn-ghost'}`}
                                onClick={() => selfGrade(i, true, q)}>我答对了</button>
                        <button className={`btn btn-sm ${selfGraded[i] === false ? 'btn-primary' : 'btn-ghost'}`}
                                onClick={() => selfGrade(i, false, q)}>没答对</button>
                      </div>
                    </>
                  )}
                </div>
              ) : (
                <div className="quiz-options">
                  {q.options.map((opt, j) => {
                    let cls = 'quiz-option'
                    if (submitted && q.answer === j) cls += ' correct'
                    if (submitted && answers[i] === j && q.answer !== j) cls += ' wrong'
                    if (answers[i] === j) cls += ' chosen'
                    return (
                      <button key={j} className={cls} disabled={submitted}
                              onClick={() => setAnswers((prev) => ({ ...prev, [i]: j }))}>
                        <span className="opt-key">{String.fromCharCode(65 + j)}</span>{opt}
                      </button>
                    )
                  })}
                  {submitted && (
                    <p className="small muted" style={{ marginTop: 6 }}>解析：{q.explanation}</p>
                  )}
                </div>
              )}
              <button className="btn btn-quiet btn-sm" style={{ marginTop: 6 }}
                      onClick={() => onAsk(`我不太理解这道题：「${q.stem}」，请一步一步讲。`)}>
                问助手讲这道题
              </button>
            </div>
          ))}
          {!submitted && mcqCount > 0 && (
            <button className="btn btn-primary" style={{ marginTop: 12 }} onClick={submit}
                    disabled={Object.keys(answers).length === 0}>
              提交答案
            </button>
          )}
        </div>
      )}

      <div className="result-layout" style={{ marginTop: 16, gridTemplateColumns: '1fr 1fr' }}>
        <div className="card card-pad">
          <h3 className="section-title" style={{ fontSize: 16 }}>掌握度</h3>
          <div className="section-sub">按算法累计的正确率，只存在本浏览器。</div>
          {Object.keys(mastery).length === 0 && <p className="small muted">还没有练习记录。</p>}
          {Object.entries(mastery).map(([id, m]) => (
            <div key={id} className="mastery-row">
              <span>{nameOf(id)}</span>
              <div className="mastery-bar"><div style={{ width: `${Math.round((m.correct / Math.max(1, m.attempts)) * 100)}%` }} /></div>
              <b>{Math.round((m.correct / Math.max(1, m.attempts)) * 100)}%</b>
            </div>
          ))}
        </div>

        <div className="card card-pad">
          <div className="row" style={{ justifyContent: 'space-between' }}>
            <h3 className="section-title" style={{ fontSize: 16 }}>错题本</h3>
            {wrong.length > 0 && (
              <button className="btn btn-quiet btn-sm" onClick={() => setWrong([])}>清空</button>
            )}
          </div>
          {wrong.length === 0 && <p className="small muted">还没有错题。答错的选择题会出现在这里。</p>}
          <div className="wrong-list">
            {wrong.slice(0, 20).map((w) => (
              <div className="wrong-item" key={w.id}>
                <div className="small"><b>{w.algorithm}</b> · {w.stem}</div>
                <div className="tiny muted">你选：{w.chosen} ｜ 正确：{w.answer}</div>
                <div className="tiny" style={{ color: 'var(--ink-2)' }}>{w.explanation}</div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}
