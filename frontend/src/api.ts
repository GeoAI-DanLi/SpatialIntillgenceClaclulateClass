import type {
  ACOCity,
  ACOConfig,
  ACOContext,
  ACOResult,
  Algorithm,
  AppConfig,
  ComparePayload,
  DatasetMeta,
  KnowledgeCard,
  LLMSettings,
  PredictResult,
  PredictSchema,
  PreprocessConfig,
  QuizPayload,
  RunResult,
  RunSummary,
  SampleInfo,
  SyntheticPreset,
} from './types'

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  })
  if (!resp.ok) {
    let detail = `请求失败（${resp.status}）`
    try {
      const data = await resp.json()
      if (typeof data.detail === 'string') detail = data.detail
      else if (Array.isArray(data.detail)) detail = data.detail.map((d: any) => d.msg).join('；')
    } catch {
      /* ignore */
    }
    throw new Error(detail)
  }
  return (await resp.json()) as T
}

export const api = {
  appConfig: () => request<AppConfig>('/api/app-config'),
  acoSolve: (payload: ACOConfig & { cities?: ACOCity[] }) =>
    request<ACOResult>('/api/aco/solve', { method: 'POST', body: JSON.stringify(payload) }),
  algorithms: () => request<{ items: Algorithm[] }>('/api/algorithms'),
  samples: () => request<{ items: SampleInfo[] }>('/api/samples'),
  presets: () => request<{ items: SyntheticPreset[] }>('/api/synthetic-presets'),

  fromSample: (key: string) =>
    request<DatasetMeta>('/api/datasets/sample', { method: 'POST', body: JSON.stringify({ key }) }),

  fromSynthetic: (payload: {
    preset: string
    n_samples: number
    n_features: number
    n_classes: number
    noise: number
    seed: number
  }) =>
    request<DatasetMeta>('/api/datasets/synthetic', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  fromText: (name: string, text: string) =>
    request<DatasetMeta>('/api/datasets/text', { method: 'POST', body: JSON.stringify({ name, text }) }),

  fromTable: (name: string, columns: string[], rows: unknown[][]) =>
    request<DatasetMeta>('/api/datasets/table', {
      method: 'POST',
      body: JSON.stringify({ name, columns, rows }),
    }),

  fromUpload: (filename: string, content_base64: string) =>
    request<DatasetMeta>('/api/datasets/upload', {
      method: 'POST',
      body: JSON.stringify({ filename, content_base64 }),
    }),

  run: (payload: {
    dataset_id: string
    algorithm_id: string
    target: string | null
    features: string[] | null
    params: Record<string, unknown>
    preprocessing: PreprocessConfig
    prediction?: { bucket: string | null; overfit: string | null; confidence: number; note: string }
  }) => request<RunResult>('/api/experiments', { method: 'POST', body: JSON.stringify(payload) }),

  runs: (limit = 100) => request<{ items: RunSummary[] }>(`/api/experiments?limit=${limit}`),
  runDetail: (id: string) => request<RunResult>(`/api/experiments/${id}`),
  deleteRun: (id: string) => request<{ ok: boolean }>(`/api/experiments/${id}`, { method: 'DELETE' }),
  rerun: (id: string, overrides: Record<string, unknown>) =>
    request<RunResult>(`/api/experiments/${id}/rerun`, {
      method: 'POST',
      body: JSON.stringify({ overrides }),
    }),
  compare: (ids: string[]) =>
    request<ComparePayload>('/api/experiments/compare', {
      method: 'POST',
      body: JSON.stringify({ ids }),
    }),
  share: (id: string) =>
    request<{ token: string; url: string }>(`/api/experiments/${id}/share`, { method: 'POST' }),
  publicShare: (token: string) => request<RunResult>(`/api/public/shares/${token}`),
  saveWorksheet: (id: string, text: string) =>
    request<{ ok: boolean; worksheet: string }>(`/api/experiments/${id}/worksheet`, {
      method: 'PATCH',
      body: JSON.stringify({ text }),
    }),
  predictSchema: (id: string) => request<PredictSchema>(`/api/experiments/${id}/predict-schema`),
  predict: (id: string, payload: { rows?: Record<string, unknown>[]; csv_text?: string }) =>
    request<PredictResult>(`/api/experiments/${id}/predict`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  code: (id: string) => request<{ code: string; language: string }>(`/api/experiments/${id}/code`),
  quiz: (algorithmId: string, n = 3) =>
    request<QuizPayload>('/api/quiz', {
      method: 'POST',
      body: JSON.stringify({ algorithm_id: algorithmId, n }),
    }),
  datasets: (limit = 50) =>
    request<{ items: { id: string; name: string; n_rows: number; n_cols: number; created_at: string }[] }>(
      `/api/datasets?limit=${limit}`,
    ),
  dataset: (id: string) => request<DatasetMeta>(`/api/datasets/${id}`),

  knowledgeList: () =>
    request<{ items: { id: string; name: string; task: string; tagline: string }[] }>('/api/knowledge'),
  knowledge: (id: string) => request<KnowledgeCard>(`/api/knowledge/${id}`),

  chat: (message: string, run_id: string | null, history: { role: string; content: string }[]) =>
    request<{ mode: string; answer: string; sources: { id: string; name: string }[]; notice: string }>(
      '/api/agent/chat',
      { method: 'POST', body: JSON.stringify({ message, run_id, history }) },
    ),

  llmSettings: () => request<LLMSettings>('/api/settings/llm'),
  saveLLM: (payload: Partial<LLMSettings> & { api_key?: string; clear_key?: boolean }) =>
    request<LLMSettings>('/api/settings/llm', { method: 'PUT', body: JSON.stringify(payload) }),
  testLLM: () =>
    request<{ ok: boolean; message: string; latency_ms: number | null; model?: string }>(
      '/api/settings/llm/test',
      { method: 'POST' },
    ),

  reportUrl: (id: string, format: 'html' | 'docx') =>
    `/api/experiments/${id}/report?format=${format}`,
}

export interface StreamEvent {
  type: 'meta' | 'delta' | 'error' | 'sources' | 'done'
  text?: string
  mode?: string
  model?: string
  notice?: string
  message?: string
  sources?: { id: string; name: string }[]
}

export async function streamChat(
  payload: {
    message: string
    run_id: string | null
    history: { role: string; content: string }[]
    mode?: string
    level?: string
    compare_with?: string | null
    aco_context?: ACOContext | null
  },
  onEvent: (ev: StreamEvent) => void,
): Promise<void> {
  const resp = await fetch('/api/agent/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  if (!resp.ok || !resp.body) {
    let detail = `请求失败（${resp.status}）`
    try {
      const data = await resp.json()
      if (typeof data.detail === 'string') detail = data.detail
    } catch {
      /* ignore */
    }
    throw new Error(detail)
  }
  const reader = resp.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const blocks = buffer.split('\n\n')
    buffer = blocks.pop() || ''
    for (const block of blocks) {
      const line = block.split('\n').find((l) => l.startsWith('data: '))
      if (!line) continue
      try {
        onEvent(JSON.parse(line.slice(6)) as StreamEvent)
      } catch {
        /* ignore malformed chunk */
      }
    }
  }
}
