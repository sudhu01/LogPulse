import type { ReactNode } from 'react'
import { COMMANDS } from '@/lib/commands'
import { argsLabel, compact, day, duration, fixed, hm, num, scopeLabel, toolLabel, usd } from '@/lib/format'
import type { AnomalySummary, DataResult, EvalResult, EvidenceResult, FindingsResult, Overview, TemplatesResult, Turn } from '@/lib/types'
import { digest } from '@/lib/useConversation'

/* ── ANSI-ish colour spans ── */
export const G = ({ children }: { children: ReactNode }) => <span className="text-term-green">{children}</span>
export const C = ({ children }: { children: ReactNode }) => <span className="text-term-cyan">{children}</span>
export const R = ({ children }: { children: ReactNode }) => <span className="text-term-red">{children}</span>
export const Y = ({ children }: { children: ReactNode }) => <span className="text-term-yellow">{children}</span>
export const D = ({ children }: { children: ReactNode }) => <span className="text-term-dim">{children}</span>
export const B = ({ children }: { children: ReactNode }) => <span className="font-bold text-white">{children}</span>

export const Line = ({ children }: { children?: ReactNode }) => <div className="min-h-[1.55em] whitespace-pre">{children ?? ' '}</div>

const trunc = (s: string, n: number) => (s.length > n ? `${s.slice(0, Math.max(0, n - 1))}…` : s)
const padR = (s: string, n: number) => trunc(s, n).padEnd(n)
const padL = (s: string, n: number) => trunc(s, n).padStart(n)

const BLOCKS = ' ▁▂▃▄▅▆▇█'
export function sparkline(values: number[], width: number): string {
  if (!values.length) return ''
  const buckets: number[] = []
  const per = values.length / width
  for (let i = 0; i < Math.min(width, values.length); i++) {
    const slice = values.slice(Math.floor(i * Math.max(per, 1)), Math.floor((i + 1) * Math.max(per, 1)) || undefined)
    buckets.push(Math.max(...(slice.length ? slice : [0])))
  }
  const max = Math.max(...buckets, 1e-9)
  return buckets.map((v) => BLOCKS[Math.max(v > 0 ? 1 : 0, Math.round((v / max) * 8))]).join('')
}

export function bar(value: number, max: number, width: number): string {
  const cells = (Math.max(0, value) / Math.max(max, 1e-9)) * width
  const full = Math.floor(cells)
  const part = ' ▏▎▍▌▋▊▉'[Math.round((cells - full) * 7)]
  return ('█'.repeat(full) + (full < width && cells > 0 ? part.trim() || (full === 0 ? '▏' : '') : '')).padEnd(width)
}

/** A box-drawn table: ┌─┬─┐ … └─┴─┘, sized to its content within `cols`. */
function Table({ head, rows, align, cols, color }: { head: string[]; rows: string[][]; align?: ('l' | 'r')[]; cols: number; color?: (r: number, c: number, text: string) => ReactNode }) {
  const n = head.length
  const widths = head.map((h, c) => Math.max(h.length, ...rows.map((r) => (r[c] ?? '').length)))
  // Shrink the widest column until the table fits.
  const total = () => widths.reduce((a, b) => a + b, 0) + n * 3 + 1
  while (total() > cols && Math.max(...widths) > 3) widths[widths.indexOf(Math.max(...widths))]--
  const cell = (s: string, c: number) => ((align?.[c] ?? 'l') === 'r' ? padL(s, widths[c]) : padR(s, widths[c]))
  const rule = (l: string, m: string, r: string) => l + widths.map((w) => '─'.repeat(w + 2)).join(m) + r
  return (
    <>
      <Line>
        <D>{rule('┌', '┬', '┐')}</D>
      </Line>
      <Line>
        <D>│</D>
        {head.map((h, c) => (
          <span key={c}>
            {' '}
            <B>{cell(h, c)}</B> <D>│</D>
          </span>
        ))}
      </Line>
      <Line>
        <D>{rule('├', '┼', '┤')}</D>
      </Line>
      {rows.map((r, ri) => (
        <Line key={ri}>
          <D>│</D>
          {r.map((v, c) => (
            <span key={c}>
              {' '}
              {color ? color(ri, c, cell(v, c)) : cell(v, c)} <D>│</D>
            </span>
          ))}
        </Line>
      ))}
      <Line>
        <D>{rule('└', '┴', '┘')}</D>
      </Line>
    </>
  )
}

const levelColor = (level: string, text: ReactNode) => (/^FATAL$/i.test(level) ? <R>{text}</R> : /WARN/i.test(level) ? <Y>{text}</Y> : text)

/* ── Banner + help (first open) ── */

const LETTERS: Record<string, string[]> = {
  L: [' _    ', '| |   ', '| |__ ', '|____|'],
  O: ['  ___  ', ' / _ \\ ', '| (_) |', ' \\___/ '],
  G: ['  ___ ', ' / __|', '| (_ |', ' \\___|'],
  P: [' ___ ', '| _ \\', '|  _/', '|_|  '],
  U: [' _   _ ', '| | | |', '| |_| |', ' \\___/ '],
  S: [' ___ ', '/ __|', '\\__ \\', '|___/'],
  E: [' ___ ', '| __|', '| _| ', '|___|'],
}
const BANNER = [0, 1, 2, 3].map((row) => 'LOGPULSE'.split('').map((ch) => LETTERS[ch][row]).join(''))

export function Banner({ mode }: { mode: string }) {
  return (
    <>
      {BANNER.map((l, i) => (
        <Line key={i}>
          <D>{l}</D>
        </Line>
      ))}
      <div className="min-h-[1.45em] whitespace-pre-wrap">
        <D>v0.1.0 · agent service: </D>
        {mode === 'offline' ? <R>offline</R> : mode === 'stub' ? <Y>stub</Y> : <G>{mode}</G>}
        <D> · datasets: bgl, openstack</D>
      </div>
    </>
  )
}

export function Help({ cols = 120 }: { cols?: number }) {
  const rows = [
    ...COMMANDS.map((c) => ({ head: `/${c.name}`, args: c.hint, desc: c.description, free: !['clear', 'help', 'use'].includes(c.name), cost: false })),
    { head: 'anything else', args: '', desc: 'asked to the agent: orchestrator → explorer → verifier', free: false, cost: true },
    { head: 'ctrl-c', args: '', desc: 'interrupt the agent · ↑ ↓ history · tab completes', free: false, cost: false },
  ]
  const w = Math.max(...rows.map((r) => (r.args ? `${r.head} ${r.args}` : r.head).length)) + 3
  const stacked = cols < w + 40
  return (
    <>
      {rows.map((r) => {
        const left = (
          <>
            {'  '}
            <B>{r.head}</B>
            {r.args && <D>{` ${r.args}`}</D>}
          </>
        )
        const right = (
          <>
            {r.desc}
            {r.free && <D> · free</D>}
            {r.cost && <Y> · costs $</Y>}
          </>
        )
        return stacked ? (
          <div key={r.head}>
            <Line>{left}</Line>
            <div className="pl-[4ch] whitespace-pre-wrap">
              <D>{r.desc}</D>
            </div>
          </div>
        ) : (
          <Line key={r.head}>
            {left}
            {' '.repeat(Math.max(1, w - (r.args ? `${r.head} ${r.args}` : r.head).length))}
            {right}
          </Line>
        )
      })}
    </>
  )
}

/* ── Results ── */

function OverviewOut({ d, cols }: { d: Overview; cols: number }) {
  const facts = [`${num(d.line_count)} lines`, `${day(d.time_range.start)} → ${day(d.time_range.end)}`, `${num(d.template_count)} templates`, d.rack_count ? `${d.rack_count} racks` : '', `${num(d.anomaly_count)} anomalies`].filter(Boolean)
  const lw = Math.max(...d.levels.map((l) => l.level.length), 8) + 2
  const bw = Math.max(10, Math.min(40, cols - lw - 14))
  const maxL = Math.max(...d.levels.map((l) => l.count))
  const series = d.timeline.n_events.map((p) => Number(p.value ?? 0))
  const sw = Math.min(series.length, Math.max(20, cols - 4))
  return (
    <>
      <Line>{facts.join('  ')}</Line>
      <Line />
      {d.levels.slice(0, 6).map((l) => (
        <Line key={l.level}>
          {levelColor(l.level, l.level.padEnd(lw))}
          <C>{bar(l.count, maxL, bw)}</C> {num(l.count)}
        </Line>
      ))}
      <Line />
      <Line>
        <D>events / hour</D>
      </Line>
      <Line>
        <C>{sparkline(series, sw)}</C>
      </Line>
      <Line>
        <D>{(day(d.time_range.start) + day(d.time_range.end).padStart(Math.max(11, sw - 10))).slice(0, Math.max(sw, 21))}</D>
      </Line>
      <Line>
        <D>top anomalies: </D>
        {d.timeline.anomalies.slice(0, 3).map((a, i) => (
          <span key={a.anomaly_id}>
            {i ? <D>, </D> : null}
            <C>{a.anomaly_id}</C>
          </span>
        ))}
        <D> · /evidence &lt;id&gt; for detail</D>
      </Line>
    </>
  )
}

function TemplatesOut({ d, cols }: { d: TemplatesResult; cols: number }) {
  const rows = d.templates.map((t) => [String(t.template_id), num(t.count), t.event_class, day(t.first_seen), t.template])
  return (
    <Table
      cols={cols}
      head={['ID', 'COUNT', 'CLASS', 'FIRST SEEN', 'TEMPLATE']}
      rows={rows}
      align={['r', 'r', 'l', 'l', 'l']}
      color={(_r, c, text) => (c === 2 ? (/error/.test(text) ? <R>{text}</R> : /warn|timeout/.test(text) ? <Y>{text}</Y> : text) : c === 4 ? <C>{text}</C> : text)}
    />
  )
}

function anomalyRows(list: AnomalySummary[]) {
  return list.map((a) => [a.anomaly_id, scopeLabel(a.scope).replace(' ', ':'), `${day(a.window.start).slice(5)} ${hm(a.window.start)}–${hm(a.window.end)}`, (a.detectors?.length ? a.detectors : [a.detector]).join(','), fixed(a.score)])
}

function EvidenceOut({ d, cols }: { d: EvidenceResult; cols: number }) {
  const a = d.anomaly
  const drivers = (d.explanation?.drivers?.length ? d.explanation.drivers : a.attributions).slice(0, 5)
  const shap = drivers.some((x) => x.shap != null)
  const fw = Math.max(...drivers.map((x) => x.feature.length), 8) + 2
  const vals = drivers.map((x) => (shap ? Math.abs(x.shap ?? 0) : Math.log10(Math.max(1, (x.value ?? 0) / Math.max(x.baseline ?? 1, 1e-9))) + 0.05))
  const bw = Math.max(10, Math.min(30, cols - fw - 24))
  const series = (d.metric?.points ?? []).map((p) => Number(p.value ?? 0))
  return (
    <>
      <Line>
        <C>{a.anomaly_id}</C>
        <D> · </D>
        {(a.detectors?.length ? a.detectors : [a.detector]).join(' + ')}
        <D> · </D>
        {scopeLabel(a.scope).replace(' ', ':')}
        <D> · </D>
        {day(a.window.start)} {hm(a.window.start)}–{hm(a.window.end)}
        <D> · score </D>
        {fixed(a.score)}
        <D> / thr {fixed(a.threshold)}</D>
      </Line>
      <Line />
      <Line>
        <B>{shap ? 'DRIVERS (SHAP)' : 'DRIVERS'}</B>
      </Line>
      {drivers.map((x, i) => (
        <Line key={i}>
          {x.feature.padEnd(fw)}
          <C>{bar(vals[i], Math.max(...vals), bw)}</C> {shap ? fixed(x.shap, 3) : `${compact(x.value)} vs ${compact(x.baseline)}`}
        </Line>
      ))}
      {series.length > 1 && (
        <>
          <Line />
          <Line>
            <B>{(d.metric?.name ?? 'metric').toUpperCase()}</B>
            <D> around the window</D>
          </Line>
          <Line>
            <C>{sparkline(series, Math.min(series.length, cols - 4))}</C>
          </Line>
        </>
      )}
      {d.sample_logs.length > 0 && (
        <>
          <Line />
          <Line>
            <B>LOG LINES</B>
          </Line>
          {d.sample_logs.map((l) => (
            <Line key={l.event_id}>
              <D>{String(l.event_id).padEnd(9)}</D>
              {l.ts.slice(0, 19).replace('T', ' ')} <D>{padR(l.host, 20)}</D> {padR(l.service, 8)} {levelColor(l.level, padR(l.level, 7))} {trunc(l.message, Math.max(20, cols - 72))}
            </Line>
          ))}
        </>
      )}
    </>
  )
}

function FindingsOut({ d }: { d: FindingsResult }) {
  if (!d.findings.length)
    return (
      <Line>
        <D>no findings yet · ask a question and the explorer records findings; the verifier checks each citation</D>
      </Line>
    )
  return (
    <>
      {d.findings.map((f) => (
        <div key={f.finding_id}>
          <Line>
            {f.status === 'verified' ? <G>✓</G> : f.status === 'rejected' ? <R>✗</R> : <Y>•</Y>} <C>{f.finding_id}</C> <D>{f.status} · {f.severity}</D> <B>{f.title}</B>
          </Line>
          <Line>
            <D>{'  '}cites </D>
            {f.anomaly_ids.join(', ') || '–'}
          </Line>
        </div>
      ))}
    </>
  )
}

function EvalOut({ d, cols }: { d: EvalResult; cols: number }) {
  const rows = [...d.bgl_overall].sort((a, b) => b.f1 - a.f1).map((r) => [r.detector === 'baseline_any_fatal' ? 'any-FATAL baseline' : r.detector, fixed(r.precision, 3), fixed(r.recall, 3), fixed(r.f1, 3), fixed(r.pr_auc, 3)])
  return (
    <>
      <Line>
        <D>BGL · {d.window_size} windows · </D>
        {num(d.bgl_fatal_baseline?.non_alert_fatal_events)} <D>FATAL lines are not alerts</D>
      </Line>
      <Table cols={cols} head={['DETECTOR', 'PREC', 'RECALL', 'F1', 'PR-AUC']} rows={rows} align={['l', 'r', 'r', 'r', 'r']} color={(_r, c, t) => (c === 0 && t.includes('baseline') ? <D>{t}</D> : t)} />
      {d.openstack_rankings.length > 0 && (
        <>
          <Line>
            <D>OpenStack · ranks of the {d.openstack_rankings[0].n_positives} labelled instances among {d.openstack_rankings[0].n_instances}</D>
          </Line>
          {d.openstack_rankings.map((r) => (
            <Line key={r.detector}>
              {'  '}
              {r.detector.padEnd(18)}
              <C>{r.positive_ranks.map((p) => p.rank).join(', ')}</C>
              <D> · mrr {fixed(r.mrr, 3)}</D>
            </Line>
          ))}
        </>
      )}
    </>
  )
}

export function ResultOut({ result, cols }: { result: DataResult; cols: number }) {
  switch (result.kind) {
    case 'overview':
      return <OverviewOut d={result.data} cols={cols} />
    case 'templates':
      return <TemplatesOut d={result.data} cols={cols} />
    case 'anomalies':
      return (
        <>
          <Line>
            <D>
              top {result.data.anomalies.length} of {num(result.data.total_matching)} · {result.data.dataset}
            </D>
          </Line>
          {cols >= 90 ? (
            <Table cols={cols} head={['ID', 'SCOPE', 'WINDOW', 'DETECTORS', 'SCORE']} rows={anomalyRows(result.data.anomalies)} align={['l', 'l', 'l', 'l', 'r']} color={(_r, c, t) => (c === 0 ? <C>{t}</C> : t)} />
          ) : (
            <Table cols={cols} head={['ID', 'SCOPE', 'AT']} rows={anomalyRows(result.data.anomalies).map((r) => [r[0], r[1], r[2].slice(6, 11)])} align={['l', 'l', 'l']} color={(_r, c, t) => (c === 0 ? <C>{t}</C> : t)} />
          )}
        </>
      )
    case 'evidence':
      return <EvidenceOut d={result.data} cols={cols} />
    case 'findings':
      return <FindingsOut d={result.data} />
    case 'eval':
      return <EvalOut d={result.data} cols={cols} />
    case 'help':
      return <Help cols={cols} />
    case 'use':
      return (
        <Line>
          <D>dataset → </D>
          <G>{result.dataset}</G>
        </Line>
      )
  }
}

/* ── Agent turns ── */

function AgentText({ text }: { text: string }) {
  return (
    <>
      {text.split('\n').map((raw, i) => {
        const line = raw.replace(/^#{1,4}\s+/, '')
        const parts = line.split(/(\*\*[^*]+\*\*|`[^`]+`|\bA-(?:bgl|openstack)-\d{6}\b|\bF-\d{4}\b)/g)
        return (
          <div key={i} className="min-h-[1.55em] whitespace-pre-wrap">
            {parts.map((p, j) =>
              p.startsWith('**') ? (
                <B key={j}>{p.slice(2, -2)}</B>
              ) : p.startsWith('`') ? (
                <C key={j}>{p.slice(1, -1)}</C>
              ) : /^(A-|F-)/.test(p) ? (
                <C key={j}>{p}</C>
              ) : (
                <span key={j}>{p}</span>
              ),
            )}
          </div>
        )
      })}
    </>
  )
}

export function AgentOut({ turn, cols }: { turn: Turn; cols: number }) {
  const { steps, findings, text, done, error, results } = digest(turn)
  const live = turn.status === 'pending' || turn.status === 'streaming'
  return (
    <>
      {steps.map((ev, i) => {
        const last = i === steps.length - 1
        const res = ev.tool_use_id ? results.get(ev.tool_use_id) : undefined
        if (ev.tool_name === 'Task' || ev.tool_name === 'Agent')
          return (
            <Line key={ev.tool_use_id ?? i}>
              <D>◆ {ev.agent} → </D>
              {String(ev.arguments?.subagent_type ?? 'subagent')}
            </Line>
          )
        return (
          <Line key={ev.tool_use_id ?? i}>
            <D>
              {'  '}
              {last && !live ? '└─' : '├─'} {ev.agent === 'orchestrator' ? '' : `${ev.agent} · `}
            </D>
            {trunc(`${toolLabel(ev.tool_name)}(${argsLabel(ev.arguments)})`, cols - 20)}
            {res ? res.is_error ? <R> ✗</R> : <G> ✓</G> : live ? <D> …</D> : null}
          </Line>
        )
      })}
      {live && !steps.length && (
        <Line>
          <D>◆ {turn.status === 'pending' ? 'starting the orchestrator…' : 'thinking…'}</D>
        </Line>
      )}
      {text && (
        <>
          <Line />
          <AgentText text={text} />
        </>
      )}
      {findings.map((f) => (
        <Line key={`${f.finding_id}-${f.status}`}>
          {f.status === 'verified' ? <G>✓</G> : f.status === 'rejected' ? <R>✗</R> : <Y>•</Y>} <C>{f.finding_id}</C> <D>{f.status}</D> {f.title}
        </Line>
      ))}
      {error && (
        <Line>
          <R>error: </R>
          {error}
        </Line>
      )}
      {done && (
        <>
          <Line />
          <Line>
            <D>{[usd(done.total_cost_usd), done.num_turns != null ? `${done.num_turns} turns` : '', duration(done.duration_ms), done.interrupted ? 'interrupted' : '', turn.events.find((e) => e.thread_id)?.thread_id ?? ''].filter(Boolean).join(' · ')}</D>
          </Line>
        </>
      )}
    </>
  )
}
