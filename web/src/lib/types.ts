// Shapes returned by the LogPulse FastAPI service (src/logpulse/api).

export type Dataset = 'bgl' | 'openstack'

export interface Window {
  start: string
  end: string
}

export interface Scope {
  type: string
  id: string
}

export interface AnomalySummary {
  anomaly_id: string
  dataset: Dataset
  detector: string
  detectors?: string[]
  scope: Scope
  window: Window
  score: number
  threshold: number
  signal: string
  summary: string
}

export interface Attribution {
  feature: string
  value: number | null
  baseline: number | null
  shap: number | null
  template_id?: number | null
  template?: string | null
  description?: string | null
}

export interface LogLine {
  event_id: number
  ts: string
  service: string
  host: string
  level: string
  template_id: number
  message: string
}

export interface MetricPoint {
  window_start: string
  value: number | null
  [baseline: string]: unknown
}

export interface Overview {
  dataset: Dataset
  line_count: number
  time_range: Window
  host_count: number
  template_count: number
  anomaly_count: number
  rack_count?: number
  instance_count?: number
  services: { service: string; count: number }[]
  levels: { level: string; count: number }[]
  event_classes: { event_class: string; template_count: number; event_count: number }[]
  timeline: {
    n_events: MetricPoint[]
    error_rate: MetricPoint[]
    anomalies: { anomaly_id: string; window: Window; score: number }[]
  }
}

export interface Template {
  template_id: number
  template: string
  count: number
  first_seen: string
  last_seen: string
  services: string[]
  level?: string
  event_class: string
}

export interface TemplatesResult {
  dataset: Dataset
  sort: string
  templates: Template[]
}

export interface AnomaliesResult {
  dataset: Dataset
  total_matching: number
  anomalies: AnomalySummary[]
}

export interface EvidenceResult {
  anomaly: AnomalySummary & {
    raw_score?: number
    attributions: Attribution[]
    log_ids: number[]
    metadata?: Record<string, unknown>
  }
  sample_logs: LogLine[]
  explanation?: {
    explanation?: string
    drivers?: (Attribution & { template?: string | null; event_class?: string | null; plain_text?: string })[]
  }
  metric?: { name: string; points: MetricPoint[]; range: Window }
}

export interface Finding {
  finding_id: string
  agent: string
  title: string
  claim: string
  severity: 'low' | 'medium' | 'high' | 'critical'
  dataset?: Dataset | null
  anomaly_ids: string[]
  log_ids: number[]
  status: 'proposed' | 'verified' | 'rejected'
  verifier_notes: string
  created_at: string
}

export interface FindingsResult {
  count: number
  findings: Finding[]
}

export interface EvalRow {
  detector: string
  precision: number
  recall: number
  f1: number
  pr_auc: number
  n_flagged_windows: number
}

export interface RankingRow {
  detector: string
  n_instances: number
  n_positives: number
  positive_ranks: { instance_id: string; rank: number; score: number }[]
  recall_at_10: number
  mrr: number
}

export interface EvalResult {
  generated_at: string
  window_size: string
  bgl_overall: EvalRow[]
  bgl_fatal_baseline: Record<string, number>
  openstack_rankings: RankingRow[]
}

export type DataResult =
  | { kind: 'overview'; data: Overview }
  | { kind: 'templates'; data: TemplatesResult }
  | { kind: 'anomalies'; data: AnomaliesResult }
  | { kind: 'evidence'; data: EvidenceResult }
  | { kind: 'findings'; data: FindingsResult }
  | { kind: 'eval'; data: EvalResult }
  | { kind: 'help' }
  | { kind: 'use'; dataset: Dataset }

// Agent events streamed over SSE (src/logpulse/agents/events.py).
export interface AgentEvent {
  type: 'run_started' | 'text' | 'tool_call' | 'tool_result_summary' | 'finding_recorded' | 'error' | 'done'
  run_id: string
  ts: string
  agent: string
  parent_tool_use_id?: string
  thread_id?: string
  prompt?: string
  text?: string
  tool_use_id?: string
  tool_name?: string
  arguments?: Record<string, unknown>
  is_error?: boolean
  preview?: string
  finding_id?: string
  title?: string
  status?: string
  message?: string
  session_id?: string
  num_turns?: number
  total_cost_usd?: number
  duration_ms?: number
  result?: string
  interrupted?: boolean
}

export type TurnStatus = 'pending' | 'streaming' | 'done' | 'error' | 'interrupted'

export interface Turn {
  id: string
  input: string
  kind: 'command' | 'ask'
  /** Default dataset when it was typed (the terminal prompt shows it). */
  dataset: Dataset
  status: TurnStatus
  startedAt: number
  result?: DataResult
  error?: string
  // ask turns
  runId?: string
  events: AgentEvent[]
}
