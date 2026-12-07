import type {
  AgentEvent,
  AnomaliesResult,
  Dataset,
  EvalResult,
  EvidenceResult,
  FindingsResult,
  Overview,
  TemplatesResult,
} from './types'

// Vite proxies /api → the FastAPI service (see vite.config.ts).
const BASE = import.meta.env.VITE_LOGPULSE_API ?? '/api'

async function get<T>(path: string): Promise<T> {
  const res = await fetch(`${BASE}${path}`)
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`
    try {
      const body = await res.json()
      if (body?.detail) detail = String(body.detail)
    } catch {
      /* keep status text */
    }
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

export const api = {
  health: () => get<{ status: string; mode: string }>('/health'),
  overview: (ds: Dataset) => get<Overview>(`/data/overview/${ds}`),
  templates: (ds: Dataset, sort = 'count', limit = 12) =>
    get<TemplatesResult>(`/data/templates/${ds}?sort=${sort}&limit=${limit}`),
  anomalies: (ds: Dataset, opts: { detector?: string; scope?: string; limit?: number } = {}) => {
    const q = new URLSearchParams({ limit: String(opts.limit ?? 10) })
    if (opts.detector) q.set('detector', opts.detector)
    if (opts.scope) q.set('scope', opts.scope)
    return get<AnomaliesResult>(`/data/anomalies/${ds}?${q}`)
  },
  evidence: (id: string) => get<EvidenceResult>(`/data/evidence/${encodeURIComponent(id)}`),
  findings: (ds?: Dataset) => get<FindingsResult>(`/data/findings${ds ? `?dataset=${ds}` : ''}`),
  eval: () => get<EvalResult>('/data/eval'),

  async ask(prompt: string, threadId?: string): Promise<{ run_id: string; thread_id: string }> {
    const res = await fetch(`${BASE}/ask`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt, thread_id: threadId }),
    })
    if (!res.ok) throw new Error(`ask failed: ${res.status}`)
    return res.json()
  },

  interrupt: (runId: string) => fetch(`${BASE}/runs/${runId}/interrupt`, { method: 'POST' }),

  /** Subscribes to a run's SSE stream. Returns a function that closes it. */
  stream(runId: string, onEvent: (e: AgentEvent) => void, onClose: (err?: string) => void): () => void {
    const src = new EventSource(`${BASE}/runs/${runId}/events`)
    let finished = false
    const handle = (msg: MessageEvent) => {
      try {
        const ev = JSON.parse(msg.data) as AgentEvent
        onEvent(ev)
        if (ev.type === 'done') {
          finished = true
          src.close()
          onClose()
        }
      } catch {
        /* ignore malformed frame */
      }
    }
    for (const t of ['run_started', 'text', 'tool_call', 'tool_result_summary', 'finding_recorded', 'error', 'done'])
      src.addEventListener(t, handle as EventListener)
    src.onerror = () => {
      if (finished) return
      src.close()
      onClose('Lost the event stream from the agent service.')
    }
    return () => src.close()
  },
}
