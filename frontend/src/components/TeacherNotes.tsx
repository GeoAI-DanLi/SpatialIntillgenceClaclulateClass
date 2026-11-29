import { useMode } from '../mode'

export function TeacherNotes({ items }: { items: string[] }) {
  const { teacher, notes, presenting } = useMode()
  if (!teacher || !notes || presenting || items.length === 0) return null
  return (
    <div className="card card-pad teacher-notes">
      <div className="row" style={{ justifyContent: 'space-between' }}>
        <h3 className="section-title" style={{ fontSize: 15 }}>讲解提纲</h3>
        <span className="tiny faint">仅在教师模式显示，演示时自动隐藏</span>
      </div>
      <ol>
        {items.map((text, i) => <li key={i}>{text}</li>)}
      </ol>
    </div>
  )
}
