import { useEffect, useRef } from 'react'
import * as echarts from 'echarts/core'
import { BarChart, HeatmapChart, LineChart, ScatterChart } from 'echarts/charts'
import {
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  TooltipComponent,
  VisualMapComponent,
} from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'
import type { ChartSpec } from '../types'

echarts.use([
  BarChart,
  LineChart,
  ScatterChart,
  HeatmapChart,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  VisualMapComponent,
  MarkLineComponent,
  CanvasRenderer,
])

const PALETTE = ['#2b46c4', '#b9762a', '#2b7355', '#a83f36', '#6b5bd2', '#3f7f9e', '#8a6a3a', '#7d5a8c']
const AXIS_COLOR = '#e6e0d2'
const TEXT_COLOR = '#6d7285'

const baseAxis = {
  axisLine: { lineStyle: { color: AXIS_COLOR } },
  axisTick: { show: false },
  axisLabel: { color: TEXT_COLOR, fontSize: 11 },
  splitLine: { lineStyle: { color: '#efeade' } },
  nameTextStyle: { color: TEXT_COLOR, fontSize: 11 },
}

const baseTooltip = {
  backgroundColor: 'rgba(29,34,51,0.94)',
  borderWidth: 0,
  padding: [8, 12],
  textStyle: { color: '#f2f3f8', fontSize: 12 },
}

function confusionOption(data: any): any {
  const labels: string[] = data.labels || []
  const matrix: number[][] = data.matrix || []
  const norm: number[][] = data.normalized || []
  const cells: [number, number, number][] = []
  let max = 1
  matrix.forEach((row, y) => row.forEach((v, x) => { cells.push([x, y, v]); if (v > max) max = v }))
  return {
    tooltip: {
      ...baseTooltip,
      formatter: (p: any) => {
        const [x, y] = [p.data[0], p.data[1]]
        return `真实：${labels[y]}<br/>预测：${labels[x]}<br/>样本：${matrix[y][x]} 个（占该真实类 ${(norm[y]?.[x] * 100).toFixed(1)}%）`
      },
    },
    grid: { left: 8, right: 24, top: 20, bottom: 30, containLabel: true },
    xAxis: {
      type: 'category', data: labels, name: '预测类别', nameLocation: 'middle', nameGap: 28,
      ...baseAxis, splitArea: { show: false },
    },
    yAxis: { type: 'category', data: labels, name: '真实类别', inverse: true, ...baseAxis, splitArea: { show: false } },
    visualMap: {
      min: 0, max, show: false,
      inRange: { color: ['#f5f6fe', '#dfe3fb', '#c2caf7', '#a3aff2', '#8494eb'] },
    },
    series: [{
      type: 'heatmap', data: cells,
      label: {
        show: true,
        formatter: (p: any) => {
          const [x, y] = [p.data[0], p.data[1]]
          return `{c|${p.data[2]}}\n{p|${(norm[y]?.[x] * 100).toFixed(0)}%}`
        },
        rich: {
          c: { fontSize: 11, fontWeight: 600, color: '#1d2233', lineHeight: 14 },
          p: { fontSize: 9, color: '#5a6172', lineHeight: 12 },
        },
      },
      itemStyle: { borderColor: '#fffdf8', borderWidth: 2, borderRadius: 4 },
      emphasis: { itemStyle: { shadowBlur: 10, shadowColor: 'rgba(43,70,196,0.3)' } },
    }],
  }
}

function curveOption(data: any, kind: 'roc' | 'pr'): any {
  const series = (data.series || []).map((s: any, i: number) => {
    const x = kind === 'roc' ? s.fpr : s.recall
    const y = kind === 'roc' ? s.tpr : s.precision
    const score = kind === 'roc' ? s.auc : s.ap
    return {
      name: `${s.name}${score !== undefined ? ` (${kind === 'roc' ? 'AUC' : 'AP'}=${Number(score).toFixed(3)})` : ''}`,
      type: 'line',
      showSymbol: false,
      smooth: false,
      lineStyle: { width: 2, color: PALETTE[i % PALETTE.length] },
      itemStyle: { color: PALETTE[i % PALETTE.length] },
      areaStyle: kind === 'roc' ? { opacity: 0.06, color: PALETTE[i % PALETTE.length] } : undefined,
      data: (x || []).map((v: number, idx: number) => [v, (y || [])[idx]]),
    }
  })
  if (kind === 'roc') {
    series.push({
      name: '随机猜测', type: 'line', showSymbol: false, silent: true,
      lineStyle: { width: 1, type: 'dashed', color: '#b9b2a2' },
      data: [[0, 0], [1, 1]], itemStyle: { color: '#b9b2a2' },
    })
  }
  return {
    color: PALETTE,
    tooltip: { ...baseTooltip, trigger: 'axis', valueFormatter: (v: any) => Number(v).toFixed(3) },
    legend: {
      top: 2, right: 4, icon: 'roundRect', itemWidth: 12, itemHeight: 3, itemGap: 8,
      textStyle: { color: TEXT_COLOR, fontSize: 9.5 },
    },
    grid: { left: 10, right: 16, top: 38, bottom: 26, containLabel: true },
    xAxis: {
      type: 'value', min: 0, max: 1, name: kind === 'roc' ? '假正率 FPR' : '召回率 Recall',
      nameLocation: 'middle', nameGap: 22, ...baseAxis,
    },
    yAxis: {
      type: 'value', min: 0, max: 1, name: kind === 'roc' ? '真正率 TPR' : '精确率 Precision',
      nameLocation: 'end', nameGap: 6, ...baseAxis,
      nameTextStyle: { color: TEXT_COLOR, fontSize: 10, align: 'left' },
    },
    series,
  }
}

function barOption(data: any): any {
  const items: { name: string; value: number }[] = data.items || []
  const horizontal = !!data.horizontal
  const names = items.map((i) => i.name)
  const values = items.map((i) => i.value)
  return {
    tooltip: { ...baseTooltip, trigger: 'axis', axisPointer: { type: 'shadow' } },
    grid: { left: 10, right: horizontal ? 42 : 28, top: 34, bottom: 10, containLabel: true },
    xAxis: horizontal
      ? { type: 'value', ...baseAxis, name: data.xLabel || '', nameLocation: 'end', nameGap: 6 }
      : { type: 'category', data: names, ...baseAxis, axisLabel: { ...baseAxis.axisLabel, interval: 0, rotate: names.length > 6 ? 30 : 0 } },
    yAxis: horizontal
      ? { type: 'category', data: names, ...baseAxis, axisLabel: { ...baseAxis.axisLabel, width: 120, overflow: 'truncate' } }
      : {
        type: 'value', ...baseAxis, name: data.xLabel || '', nameLocation: 'end', nameGap: 6,
        nameTextStyle: { color: TEXT_COLOR, fontSize: 10, align: 'left' },
      },
    series: [{
      type: 'bar',
      data: values.map((v) => ({
        value: v,
        itemStyle: { color: v >= 0 ? '#4d67f0' : '#a83f36', borderRadius: horizontal ? [0, 4, 4, 0] : [4, 4, 0, 0] },
      })),
      barMaxWidth: 26,
      label: { show: items.length <= 12, position: horizontal ? 'right' : 'top', fontSize: 10, color: TEXT_COLOR, formatter: (p: any) => Number(p.value).toFixed(2) },
    }],
  }
}

function lineOption(data: any): any {
  const x = data.x || []
  const series = (data.series || []).map((s: any, i: number) => ({
    name: s.name,
    type: 'line',
    data: s.values,
    yAxisIndex: s.axis === 2 ? 1 : 0,
    showSymbol: true,
    symbolSize: 5,
    lineStyle: { width: 2 },
    itemStyle: { color: PALETTE[i % PALETTE.length] },
    connectNulls: true,
  }))
  const dual = (data.series || []).some((s: any) => s.axis)
  return {
    color: PALETTE,
    tooltip: { ...baseTooltip, trigger: 'axis' },
    legend: { bottom: 0, icon: 'roundRect', itemWidth: 12, itemHeight: 3, textStyle: { color: TEXT_COLOR, fontSize: 10 } },
    grid: { left: 10, right: 18, top: 34, bottom: 44, containLabel: true },
    xAxis: {
      type: 'category', data: x, boundaryGap: false, ...baseAxis,
      name: data.xLabel || '', nameLocation: 'middle', nameGap: 24,
      axisLabel: {
        ...baseAxis.axisLabel,
        interval: data.xInterval ?? 'auto',
        formatter: data.xFormat === 'float' ? (v: any) => Number(v).toFixed(2) : undefined,
      },
    },
    yAxis: dual
      ? [
        {
          type: 'value', ...baseAxis, name: data.yLabel || '',
          nameLocation: 'end', nameGap: 6,
          nameTextStyle: { color: TEXT_COLOR, fontSize: 10, align: 'left' },
        },
        { type: 'value', ...baseAxis, name: '', splitLine: { show: false } },
      ]
      : [{
        type: 'value', ...baseAxis, min: data.yMin ?? undefined, max: data.yMax ?? undefined,
        name: data.yLabel || '', nameLocation: 'end', nameGap: 6,
        nameTextStyle: { color: TEXT_COLOR, fontSize: 10, align: 'left' },
      }],
    series,
  }
}

function histOption(data: any): any {
  return {
    tooltip: { ...baseTooltip, trigger: 'axis' },
    grid: { left: 10, right: 18, top: 34, bottom: 30, containLabel: true },
    xAxis: {
      type: 'category', data: (data.bins || []).map((b: number) => b.toFixed(2)),
      ...baseAxis, name: data.xLabel || '', nameLocation: 'middle', nameGap: 24,
      axisLabel: { ...baseAxis.axisLabel, interval: Math.ceil((data.bins || []).length / 10) },
    },
    yAxis: {
      type: 'value', ...baseAxis, name: data.yLabel || '', nameLocation: 'end', nameGap: 6,
      nameTextStyle: { color: TEXT_COLOR, fontSize: 10, align: 'left' },
    },
    series: [{
      type: 'bar', data: data.counts, barWidth: '92%',
      itemStyle: { color: '#6b8f71', borderRadius: [3, 3, 0, 0] },
    }],
  }
}

function scatterOption(data: any): any {
  const series: any[] = (data.series || []).map((s: any, i: number) => ({
    name: s.name,
    type: 'scatter',
    symbolSize: 7,
    data: s.points,
    itemStyle: { color: PALETTE[i % PALETTE.length], opacity: 0.72 },
    emphasis: { itemStyle: { opacity: 1 } },
    z: 2,
  }))
  if (data.centers && data.centers.length) {
    series.push({
      name: '质心', type: 'scatter', symbol: 'diamond', symbolSize: 16,
      data: data.centers,
      itemStyle: { color: '#171b26', borderColor: '#fff', borderWidth: 2 },
      z: 10,
    })
  }
  if (data.diagonal) {
    series.push({
      name: '理想线', type: 'line', showSymbol: false, silent: true, z: 5,
      lineStyle: { color: '#9a9284', type: 'dashed', width: 1.2 },
      data: [data.diagonal[0], data.diagonal[1]],
      itemStyle: { color: '#9a9284' },
    })
  }
  return {
    color: PALETTE,
    tooltip: {
      ...baseTooltip,
      formatter: (p: any) => `${p.seriesName}<br/>(${Number(p.data[0]).toFixed(3)}, ${Number(p.data[1]).toFixed(3)})`,
    },
    legend: { bottom: 0, icon: 'circle', itemWidth: 8, textStyle: { color: TEXT_COLOR, fontSize: 10 }, type: 'scroll' },
    grid: { left: 10, right: 20, top: 34, bottom: 46, containLabel: true },
    xAxis: { type: 'value', ...baseAxis, name: data.xLabel || '', nameLocation: 'middle', nameGap: 26, scale: true },
    yAxis: {
      type: 'value', ...baseAxis, name: data.yLabel || '', nameLocation: 'end', nameGap: 6,
      nameTextStyle: { color: TEXT_COLOR, fontSize: 10, align: 'left' }, scale: true,
    },
    series,
  }
}

function calibrationOption(data: any): any {
  const pts = (data.x || []).map((x: number, i: number) => [x, (data.y || [])[i]])
  return {
    tooltip: { ...baseTooltip, trigger: 'axis', valueFormatter: (v: any) => Number(v).toFixed(3) },
    legend: { bottom: 0, icon: 'roundRect', itemWidth: 12, itemHeight: 3, textStyle: { color: TEXT_COLOR, fontSize: 10 } },
    grid: { left: 10, right: 18, top: 34, bottom: 44, containLabel: true },
    xAxis: { type: 'value', min: 0, max: 1, name: '模型给出的概率', nameLocation: 'middle', nameGap: 24, ...baseAxis },
    yAxis: {
      type: 'value', min: 0, max: 1, name: '实际正例比例', nameLocation: 'end', nameGap: 6,
      ...baseAxis, nameTextStyle: { color: TEXT_COLOR, fontSize: 10, align: 'left' },
    },
    series: [
      { name: '校准曲线', type: 'line', data: pts, symbolSize: 6, lineStyle: { width: 2, color: PALETTE[0] }, itemStyle: { color: PALETTE[0] } },
      { name: '完美校准', type: 'line', data: [[0, 0], [1, 1]], showSymbol: false, silent: true, lineStyle: { type: 'dashed', color: '#b9b2a2', width: 1 }, itemStyle: { color: '#b9b2a2' } },
    ],
  }
}

function liftOption(data: any): any {
  const pts = (data.x || []).map((x: number, i: number) => [x, (data.y || [])[i]])
  return {
    tooltip: { ...baseTooltip, trigger: 'axis', valueFormatter: (v: any) => Number(v).toFixed(3) },
    legend: { bottom: 0, icon: 'roundRect', itemWidth: 12, itemHeight: 3, textStyle: { color: TEXT_COLOR, fontSize: 10 } },
    grid: { left: 10, right: 18, top: 34, bottom: 44, containLabel: true },
    xAxis: { type: 'value', min: 0, max: 1, name: '按概率排序后检查的样本比例', nameLocation: 'middle', nameGap: 24, ...baseAxis },
    yAxis: {
      type: 'value', min: 0, max: 1, name: '抓到的正例比例', nameLocation: 'end', nameGap: 6,
      ...baseAxis, nameTextStyle: { color: TEXT_COLOR, fontSize: 10, align: 'left' },
    },
    series: [
      { name: '模型', type: 'line', data: pts, showSymbol: false, lineStyle: { width: 2, color: PALETTE[0] }, itemStyle: { color: PALETTE[0] } },
      { name: '随机', type: 'line', data: [[0, 0], [1, 1]], showSymbol: false, silent: true, lineStyle: { type: 'dashed', color: '#b9b2a2', width: 1 }, itemStyle: { color: '#b9b2a2' } },
    ],
  }
}

function thresholdOption(data: any): any {
  return {
    tooltip: { ...baseTooltip, trigger: 'axis', valueFormatter: (v: any) => Number(v).toFixed(3) },
    legend: { bottom: 0, icon: 'roundRect', itemWidth: 12, itemHeight: 3, textStyle: { color: TEXT_COLOR, fontSize: 10 } },
    grid: { left: 10, right: 18, top: 34, bottom: 44, containLabel: true },
    xAxis: { type: 'value', min: 0, max: 1, name: '判定阈值', nameLocation: 'middle', nameGap: 24, ...baseAxis },
    yAxis: {
      type: 'value', min: 0, max: 1, name: '得分', nameLocation: 'end', nameGap: 6,
      ...baseAxis, nameTextStyle: { color: TEXT_COLOR, fontSize: 10, align: 'left' },
    },
    series: [
      { name: '精确率', type: 'line', data: (data.thresholds || []).map((t: number, i: number) => [t, data.precision?.[i]]), showSymbol: false, lineStyle: { width: 2, color: PALETTE[0] } },
      { name: '召回率', type: 'line', data: (data.thresholds || []).map((t: number, i: number) => [t, data.recall?.[i]]), showSymbol: false, lineStyle: { width: 2, color: PALETTE[1] } },
    ],
  }
}

function hist2Option(data: any): any {
  return {
    tooltip: { ...baseTooltip, trigger: 'axis', axisPointer: { type: 'shadow' } },
    legend: { bottom: 0, icon: 'roundRect', itemWidth: 10, itemHeight: 8, textStyle: { color: TEXT_COLOR, fontSize: 10 } },
    grid: { left: 10, right: 18, top: 34, bottom: 44, containLabel: true },
    xAxis: { type: 'category', data: (data.bins || []).map((b: number) => Number(b).toFixed(2)), ...baseAxis, name: '预测的正类概率', nameLocation: 'middle', nameGap: 24 },
    yAxis: {
      type: 'value', ...baseAxis, name: '样本数', nameLocation: 'end', nameGap: 6,
      nameTextStyle: { color: TEXT_COLOR, fontSize: 10, align: 'left' },
    },
    series: [
      { name: data.labels?.[0] || '负类', type: 'bar', data: data.neg, barGap: '10%', itemStyle: { color: '#a9b6f0', borderRadius: [3, 3, 0, 0] } },
      { name: data.labels?.[1] || '正类', type: 'bar', data: data.pos, itemStyle: { color: '#2b46c4', borderRadius: [3, 3, 0, 0] } },
    ],
  }
}

function silhouetteOption(data: any): any {
  const series: any[] = (data.series || []).map((s: any, i: number) => ({
    name: s.name,
    type: 'scatter',
    data: s.points,
    symbolSize: 4,
    itemStyle: { color: PALETTE[i % PALETTE.length], opacity: 0.75 },
    emphasis: { itemStyle: { opacity: 1 } },
  }))
  let maxX = 1
  ;(data.series || []).forEach((s: any) => (s.points || []).forEach((p: any) => { if (p[0] > maxX) maxX = p[0] }))
  if (data.mean !== undefined && data.mean !== null) {
    series.push({
      name: '平均值', type: 'line', showSymbol: false, silent: true,
      data: [[0, data.mean], [maxX, data.mean]],
      lineStyle: { type: 'dashed', color: '#a83f36', width: 1 },
      itemStyle: { color: '#a83f36' },
    })
  }
  return {
    color: PALETTE,
    tooltip: { ...baseTooltip, formatter: (p: any) => `${p.seriesName}<br/>#${p.data[0]}：${Number(p.data[1]).toFixed(3)}` },
    legend: { bottom: 0, icon: 'circle', itemWidth: 8, textStyle: { color: TEXT_COLOR, fontSize: 10 }, type: 'scroll' },
    grid: { left: 10, right: 18, top: 34, bottom: 44, containLabel: true },
    xAxis: { type: 'value', ...baseAxis, name: '样本序号', nameLocation: 'middle', nameGap: 24 },
    yAxis: {
      type: 'value', ...baseAxis, name: '轮廓系数', nameLocation: 'end', nameGap: 6,
      nameTextStyle: { color: TEXT_COLOR, fontSize: 10, align: 'left' },
    },
    series,
  }
}

function heatmapOption(data: any): any {
  const xs: string[] = data.x || []
  const ys: string[] = data.y || []
  const matrix: number[][] = data.matrix || []
  const cells: [number, number, number][] = []
  let min = 0
  let max = 0
  matrix.forEach((row, i) => row.forEach((v, j) => {
    cells.push([j, i, v])
    if (v > max) max = v
    if (v < min) min = v
  }))
  const symmetric = min < 0
  return {
    tooltip: {
      ...baseTooltip,
      formatter: (p: any) => `${ys[p.data[1]]} × ${xs[p.data[0]]}<br/>${Number(p.data[2]).toFixed(3)}`,
    },
    grid: { left: 10, right: 26, top: 24, bottom: 40, containLabel: true },
    xAxis: {
      type: 'category', data: xs, ...baseAxis,
      axisLabel: { ...baseAxis.axisLabel, interval: 0, rotate: xs.length > 6 ? 40 : 0, fontSize: 10 },
    },
    yAxis: {
      type: 'category', data: ys, ...baseAxis,
      axisLabel: { ...baseAxis.axisLabel, fontSize: 10 },
    },
    visualMap: {
      min, max, show: false,
      inRange: { color: symmetric ? ['#a83f36', '#f7f4ec', '#2b46c4'] : ['#f5f6fe', '#2b46c4'] },
    },
    series: [{
      type: 'heatmap', data: cells,
      label: {
        show: xs.length * ys.length <= 90, fontSize: 9, color: '#1d2233',
        formatter: (p: any) => Number(p.data[2]).toFixed(2),
      },
      itemStyle: { borderColor: '#fffdf8', borderWidth: 1 },
    }],
  }
}

function kdistanceOption(data: any): any {
  const pts = (data.x || []).map((x: number, i: number) => [x, (data.y || [])[i]])
  return {
    tooltip: { ...baseTooltip, trigger: 'axis', valueFormatter: (v: any) => Number(v).toFixed(3) },
    grid: { left: 10, right: 24, top: 34, bottom: 30, containLabel: true },
    xAxis: { type: 'value', ...baseAxis, name: '样本（按距离排序）', nameLocation: 'middle', nameGap: 24 },
    yAxis: {
      type: 'value', ...baseAxis, name: '到第 k 个邻居的距离', nameLocation: 'end', nameGap: 6,
      nameTextStyle: { color: TEXT_COLOR, fontSize: 10, align: 'left' },
    },
    series: [{
      name: 'k-距离', type: 'line', data: pts, showSymbol: false,
      lineStyle: { width: 2, color: PALETTE[0] },
      markLine: data.eps !== undefined && data.eps !== null ? {
        silent: true, symbol: 'none',
        lineStyle: { color: '#a83f36', type: 'dashed' },
        label: { formatter: `eps = ${data.eps}`, color: '#a83f36', fontSize: 10 },
        data: [{ yAxis: data.eps }],
      } : undefined,
    }],
  }
}

function buildOption(chart: ChartSpec): any {
  switch (chart.kind) {
    case 'confusion':
      return confusionOption(chart.data)
    case 'roc':
      return curveOption(chart.data, 'roc')
    case 'pr':
      return curveOption(chart.data, 'pr')
    case 'bar':
      return barOption(chart.data)
    case 'line':
      return lineOption(chart.data)
    case 'hist':
      return histOption(chart.data)
    case 'scatter':
      return scatterOption(chart.data)
    case 'calibration':
      return calibrationOption(chart.data)
    case 'lift':
      return liftOption(chart.data)
    case 'threshold':
      return thresholdOption(chart.data)
    case 'hist2':
      return hist2Option(chart.data)
    case 'silhouette':
      return silhouetteOption(chart.data)
    case 'heatmap':
      return heatmapOption(chart.data)
    case 'kdistance':
      return kdistanceOption(chart.data)
    default:
      return {}
  }
}

export function EChart({ chart, height = 300 }: { chart: ChartSpec; height?: number }) {
  const ref = useRef<HTMLDivElement>(null)
  const inst = useRef<echarts.ECharts | null>(null)

  useEffect(() => {
    if (!ref.current) return
    const c = echarts.init(ref.current, undefined, { renderer: 'canvas' })
    inst.current = c
    const ro = new ResizeObserver(() => c.resize())
    ro.observe(ref.current)
    return () => {
      ro.disconnect()
      c.dispose()
      inst.current = null
    }
  }, [])

  useEffect(() => {
    if (!inst.current) return
    const option = buildOption(chart)
    inst.current.setOption(option, true)
  }, [chart])

  if (chart.kind === 'image') {
    return (
      <div className="chart-body" style={{ height, display: 'grid', placeItems: 'center' }}>
        <img
          src={chart.data.image}
          alt={chart.title}
          style={{ maxWidth: '100%', maxHeight: height - 24, borderRadius: 8, objectFit: 'contain' }}
        />
      </div>
    )
  }

  return <div className="chart-body" style={{ height }} ref={ref} />
}

export function ChartCard({ chart }: { chart: ChartSpec }) {
  const heatRows = chart.kind === 'heatmap' ? (chart.data?.y?.length || 4) : 0
  const heatCols = chart.kind === 'heatmap' ? (chart.data?.x?.length || 4) : 0
  const wide =
    chart.kind === 'confusion' ||
    chart.kind === 'line' ||
    chart.kind === 'image' ||
    chart.kind === 'silhouette' ||
    chart.kind === 'kdistance' ||
    (chart.kind === 'heatmap' && heatCols > 5) ||
    chart.id === 'cluster_scatter' ||
    chart.id === 'importance' ||
    chart.id === 'projection'
  const height =
    chart.kind === 'confusion' ? 320
      : chart.kind === 'image' ? 440
        : chart.kind === 'heatmap' ? Math.max(220, Math.min(420, 110 + heatRows * 24))
          : chart.kind === 'silhouette' ? 320
            : 300
  return (
    <div className={`chart-card${wide ? ' wide' : ''}`}>
      <div className="chart-head">
        <h3>{chart.title}</h3>
      </div>
      <EChart chart={chart} height={height} />
      {chart.guide && (
        <details className="chart-guide">
          <summary>怎么看这张图</summary>
          <div>{chart.guide}</div>
        </details>
      )}
    </div>
  )
}
