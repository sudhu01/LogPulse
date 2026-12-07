const nf = new Intl.NumberFormat('en-US')

export const num = (n: number | null | undefined) => (n == null ? '–' : nf.format(Math.round(n)))

export function compact(n: number | null | undefined): string {
  if (n == null) return '–'
  const a = Math.abs(n)
  if (a >= 1e6) return `${(n / 1e6).toFixed(a >= 1e7 ? 0 : 1)}M`
  if (a >= 1e4) return `${(n / 1e3).toFixed(0)}k`
  if (a >= 1e3) return `${(n / 1e3).toFixed(1)}k`
  return Number.isInteger(n) ? String(n) : n.toFixed(2)
}

export const pct = (x: number | null | undefined, digits = 1) => (x == null ? '–' : `${(x * 100).toFixed(digits)}%`)

export const fixed = (x: number | null | undefined, digits = 2) => (x == null ? '–' : x.toFixed(digits))

export const usd = (x: number | null | undefined) => (x == null ? '' : `$${x < 0.01 ? x.toFixed(4) : x.toFixed(2)}`)

const pad = (n: number) => String(n).padStart(2, '0')

/** Log timestamps are historical UTC; always show them in UTC. */
export function hm(iso: string): string {
  const d = new Date(iso)
  return `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`
}

export function day(iso: string): string {
  const d = new Date(iso)
  return `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())}`
}

export function windowLabel(w: { start: string; end: string }): string {
  return `${day(w.start)} ${hm(w.start)}–${hm(w.end)}`
}

export function duration(ms: number | null | undefined): string {
  if (ms == null) return ''
  if (ms < 1000) return `${ms}ms`
  const s = ms / 1000
  return s < 60 ? `${s.toFixed(s < 10 ? 1 : 0)}s` : `${Math.floor(s / 60)}m${pad(Math.round(s % 60))}s`
}

export function scopeLabel(s: { type: string; id: string }): string {
  if (s.type === 'instance') return `instance ${s.id.slice(0, 8)}`
  if (s.type === 'global') return 'global'
  return `${s.type} ${s.id}`
}

export function toolLabel(name: string | undefined): string {
  if (!name) return 'tool'
  const parts = name.split('__')
  return parts.length === 3 ? parts[2] : name
}

export function argsLabel(args: Record<string, unknown> | undefined): string {
  if (!args) return ''
  return Object.entries(args)
    .filter(([, v]) => v != null && v !== '')
    .map(([k, v]) => (typeof v === 'string' ? (k === 'dataset' || k === 'anomaly_id' || k === 'finding_id' ? v : `${k}=${v}`) : `${k}=${JSON.stringify(v)}`))
    .join(', ')
    .slice(0, 80)
}
