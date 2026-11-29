import { useState } from 'react'

export function DataTableEditor({
  columns,
  rows,
  onChange,
}: {
  columns: string[]
  rows: string[][]
  onChange: (columns: string[], rows: string[][]) => void
}) {
  const [hover, setHover] = useState<number | null>(null)

  const setCell = (r: number, c: number, v: string) => {
    const next = rows.map((row) => [...row])
    next[r][c] = v
    onChange(columns, next)
  }

  const setColName = (c: number, v: string) => {
    const next = [...columns]
    next[c] = v
    onChange(next, rows)
  }

  const addRow = () => onChange(columns, [...rows, columns.map(() => '')])
  const addCol = () =>
    onChange([...columns, `列${columns.length + 1}`], rows.map((row) => [...row, '']))

  const delRow = (r: number) => onChange(columns, rows.filter((_, i) => i !== r))
  const delCol = (c: number) => {
    if (columns.length <= 1) return
    onChange(
      columns.filter((_, i) => i !== c),
      rows.map((row) => row.filter((_, i) => i !== c)),
    )
  }

  return (
    <div>
      <div className="editor-wrap">
        <table className="editor">
          <thead>
            <tr>
              {columns.map((c, i) => (
                <th key={i} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}>
                  <input value={c} onChange={(e) => setColName(i, e.target.value)} />
                  {hover === i && columns.length > 1 && (
                    <button className="icon-btn" title="删除这一列" onClick={() => delCol(i)}>×</button>
                  )}
                </th>
              ))}
              <th className="row-actions" />
            </tr>
          </thead>
          <tbody>
            {rows.map((row, r) => (
              <tr key={r}>
                {row.map((v, c) => (
                  <td key={c}>
                    <input value={v} onChange={(e) => setCell(r, c, e.target.value)} placeholder="—" />
                  </td>
                ))}
                <td className="row-actions">
                  <button className="icon-btn" title="删除这一行" onClick={() => delRow(r)}>×</button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="row" style={{ marginTop: 10 }}>
        <button className="btn btn-ghost btn-sm" onClick={addRow}>+ 增加一行</button>
        <button className="btn btn-ghost btn-sm" onClick={addCol}>+ 增加一列</button>
        <span className="tiny faint">第一行是列名；留空表示缺失值。</span>
      </div>
    </div>
  )
}
