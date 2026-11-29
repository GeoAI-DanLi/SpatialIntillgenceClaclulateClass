export type Task = 'classification' | 'regression' | 'clustering' | 'reduction'

export const TASK_LABEL: Record<Task, string> = {
  classification: '分类',
  regression: '回归',
  clustering: '聚类',
  reduction: '降维',
}

export interface ParamChoice {
  value: string | number | boolean | null
  label: string
}

export interface ParamSpec {
  key: string
  label: string
  type: 'int' | 'float' | 'bool' | 'choice'
  default: unknown
  help: string
  effect: string
  min: number | null
  max: number | null
  step: number | null
  choices: ParamChoice[]
  nullable: boolean
  unit: string
}

export interface Algorithm {
  id: string
  name: string
  task: Task
  group: string
  summary: string
  needs_scaling: boolean
  proba: boolean
  importance: string
  boundary: boolean
  notes: string
  knowledge_id: string
  defaults: Record<string, unknown>
  params: ParamSpec[]
}

export interface ColumnProfile {
  name: string
  kind: 'numeric' | 'categorical'
  dtype: string
  missing: number
  missing_ratio: number
  unique: number
  samples: unknown[]
  min?: number
  max?: number
  mean?: number
  std?: number
  top_values?: { value: string; count: number }[]
  constant?: boolean
}

export interface Profile {
  n_rows: number
  n_cols: number
  duplicates: number
  columns: ColumnProfile[]
  preview: { columns: string[]; rows: unknown[][] }
}

export interface DatasetMeta {
  id: string
  name: string
  source: string
  created_at: string
  profile: Profile
  suggested_target: string | null
  suggested_task: Task | null
}

export interface PreprocessConfig {
  missing: 'median' | 'drop'
  scaling: 'standard' | 'minmax' | 'none'
  test_size: number
  cv: number
  seed: number
}

export interface MetricCard {
  key: string
  label: string
  value: number | null
  format: 'percent' | 'number' | 'int'
  hint?: string
}

export interface ChartSpec {
  id: string
  kind:
    | 'confusion'
    | 'roc'
    | 'pr'
    | 'bar'
    | 'line'
    | 'hist'
    | 'scatter'
    | 'image'
    | 'calibration'
    | 'lift'
    | 'threshold'
    | 'hist2'
    | 'silhouette'
    | 'heatmap'
    | 'kdistance'
  title: string
  guide: string
  data: any
  method?: string
  section?: 'core' | 'advanced' | 'model' | 'data'
}

export interface TableColumn {
  key: string
  label: string
  align?: 'left' | 'right' | 'center'
}

export interface TableSpec {
  id: string
  title: string
  columns: TableColumn[]
  rows: Record<string, any>[]
  note: string
  group: 'evaluation' | 'model' | 'data'
  kind: 'table' | 'text'
}

export interface Diagnostic {
  id: string
  level: 'error' | 'warn' | 'info' | 'good'
  title: string
  detail: string
  advice: string
  action?: { param: string; value: unknown; label: string } | null
}

export interface Explanation {
  headline: string
  summary: string
  sections: { title: string; body: string }[]
  diagnostics: Diagnostic[]
  metric_notes: { key: string; label: string; text: string }[]
  param_notes: { key: string; label: string; value: string; text: string }[]
  next_steps: string[]
}

export interface PerClassRow {
  label: string
  precision: number
  recall: number
  f1: number
  support: number
}

export interface RunResult {
  id: string
  created_at: string
  algorithm: { id: string; name: string; task: Task; group: string; summary: string; knowledge_id: string }
  dataset: { id: string; name: string; n_rows: number; n_cols: number }
  config: {
    target: string | null
    features: string[]
    params: Record<string, unknown>
    preprocessing: PreprocessConfig
    n_train: number
    n_test: number
    cv_k: number
  }
  metrics: {
    primary: { key: string; label: string; value: number | null; format: string }
    cards: MetricCard[]
    details: Record<string, any>
    cv_mean: number | null
    cv_std: number | null
  }
  tables: { items: TableSpec[] }
  model: {
    estimator: string
    n_features_in?: number
    params?: Record<string, any>
    classes?: string[]
    n_iter?: number
    hidden_layers?: number[]
    n_support?: number
    inertia?: number
    n_components?: number
    depth?: number
    leaves?: number
  }
  charts: ChartSpec[]
  classes?: string[] | null
  predictions_full?: {
    index: (string | number)[]
    true: (string | number)[]
    pred: (string | number)[]
  } | null
  prediction_review?: PredictionReview | null
  worksheet?: string
  has_model?: boolean
  explanation: Explanation
  importance: { name: string; value: number }[]
  importance_method: string | null
  timing: { fit_ms: number; total_ms: number }
}

export interface KnowledgeCard {
  id: string
  name: string
  task: Task | 'concept'
  tagline: string
  intuition: string
  steps: string[]
  formula: string
  params: { name: string; meaning: string }[]
  pitfalls: string[]
  when_to_use: string[]
  related: string[]
  quiz: { q: string; a: string }[]
}

export type AgentMode = 'chat' | 'lesson' | 'quiz' | 'compare' | 'socratic'

export interface AppConfig {
  mode: 'both' | 'teacher' | 'student'
  label: string
}

export interface ACOConfig {
  n_cities: number
  ants: number
  iterations: number
  alpha: number
  beta: number
  rho: number
  seed: number
  layout: 'random' | 'circle' | 'clusters'
  source: 'synthetic' | 'berlin52' | 'custom'
}

export interface ACOCity {
  name?: string
  x: number
  y: number
}

export interface ACOResult {
  config: ACOConfig
  source: 'synthetic' | 'berlin52' | 'custom'
  dataset_name: string
  optimal_length: number | null
  optimal_gap: number | null
  cities: { id: number; name: string; x: number; y: number }[]
  best_tour: number[]
  best_length: number
  baseline_tour: number[]
  baseline_length: number
  improvement: number
  history: { iteration: number; best: number; mean: number }[]
  best_tours: number[][]
  pheromone: number[][]
  runtime_ms: number
}

export interface ACOContext {
  n_cities: number
  ants: number
  iterations: number
  alpha: number
  beta: number
  rho: number
  seed: number
  layout: string
  source?: string
  dataset_name?: string
  optimal_length?: number | null
  optimal_gap?: number | null
  best_length: number
  baseline_length: number
  improvement: number
  runtime_ms: number
  frame: number
  current_best: number
  tour: number[]
}

export interface AgentSource {
  id: string
  name: string
  task?: string
}

export interface LLMSettings {
  enabled: boolean
  base_url: string
  model: string
  temperature: number
  max_tokens: number
  has_key: boolean
  key_hint: string
  source: 'file' | 'env' | 'none'
  configured: boolean
}

export interface PredictionInput {
  bucket: string
  overfit: 'yes' | 'no' | ''
  confidence: number
  note: string
}

export interface PredictionReview {
  given_bucket: string | null
  actual_bucket: string | null
  bucket_hit: boolean | null
  given_overfit: string | null
  actual_overfit: boolean
  overfit_hit: boolean | null
  confidence: number
  note: string
  actual_score: number | null
  gap: number | null
}

export interface PredictFeature {
  name: string
  kind: 'numeric' | 'categorical'
  min: number | null
  max: number | null
  mean: number | null
  unique: number
  options: string[]
}

export interface PredictSchema {
  task: Task
  features: PredictFeature[]
  classes: string[]
  target: string | null
  has_model: boolean
}

export interface PredictResult {
  task: Task
  columns: string[]
  predictions: {
    prediction: string | number
    probability?: number
    probabilities?: Record<string, number>
  }[]
}

export interface QuizQuestion {
  stem: string
  options: string[]
  answer: number | null
  explanation: string
  open: boolean
}

export interface QuizPayload {
  mode: 'llm' | 'offline'
  algorithm: { id: string; name: string }
  questions: QuizQuestion[]
  notice: string
}

export interface ComparePayload {
  runs: RunResult[]
  metrics: { key: string; label: string; a: number | null; b: number | null; delta: number | null; format: string }[]
  params: { key: string; a: unknown; b: unknown; changed: boolean }[]
  errors: {
    supported: boolean
    only_a: { count: number; samples: { index: string | number; true: string; pred: string }[] }
    only_b: { count: number; samples: { index: string | number; true: string; pred: string }[] }
    both_wrong: { count: number; samples: { index: string | number; true: string; pred: string }[] }
    both_right: { count: number }
  }
}

export interface RunSummary {
  id: string
  dataset_name: string
  algorithm_name: string
  algorithm_id: string
  task: Task
  params: Record<string, unknown>
  summary: {
    primary_label?: string
    primary_value?: number | null
    primary_format?: string
    headline?: string
    level?: string
  }
  created_at: string
  duration_ms: number
}

export interface SampleInfo {
  key: string
  name: string
  task: Task
  description: string
  target: string
}

export interface SyntheticPreset {
  key: string
  name: string
  task: Task
  description: string
}

export function fmt(value: number | null | undefined, format: string): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  if (format === 'percent') return `${(value * 100).toFixed(1)}%`
  if (format === 'int') return String(Math.round(value))
  return value.toFixed(3)
}

export function pct(value: number | null | undefined): string {
  if (value === null || value === undefined) return '—'
  return `${(value * 100).toFixed(1)}%`
}
