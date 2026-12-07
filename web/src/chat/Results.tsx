import { ArrowUpRight, Sparkles } from 'lucide-react'
import { useState } from 'react'
import { Bars, TimeChart } from '@/components/charts'
import { GlassButton, GlassTabs } from '@/components/liquid-glass'
import { useActions } from '@/lib/actions'
import { api } from '@/lib/api'
import { COMMANDS } from '@/lib/commands'
import { compact, day, fixed, hm, num, pct, scopeLabel, windowLabel } from '@/lib/format'
import type {
  AnomaliesResult,
  AnomalySummary,
  DataResult,
  EvalResult,
  EvidenceResult,
  FindingsResult,
  Overview,
  TemplatesResult,
} from '@/lib/types'
import { Card, CardHead, Dot, IdLink } from './Card'

const DS_NAME = { bgl: 'BGL', openstack: 'OpenStack' } as const

const th = 'pb-2.5 text-left text-[12px] font-medium text-fg-3'
const td = 'border-t border-rule py-2.5 align-top'

export function Result({ result }: { result: DataResult }) {
  switch (result.kind) {
    case 'overview':
      return <OverviewCard data={result.data} />
    case 'templates':
      return <TemplatesCard data={result.data} />
    case 'anomalies':
      return <AnomaliesCard data={result.data} />
    case 'evidence':
      return <EvidenceCard data={result.data} />
    case 'findings':
      return <FindingsCard data={result.data} />
    case 'eval':
      return <EvalCard data={result.data} />
    case 'help':
      return <HelpCard />
    case 'use':
      return <p className="text-[15px] text-fg-2">Default dataset is now {DS_NAME[result.dataset]}.</p>
  }
}

function investigatePrompt(a: AnomalySummary) {
  return `Investigate anomaly ${a.anomaly_id} on ${scopeLabel(a.scope)} (${windowLabel(a.window)} UTC): what drove it, what preceded it, and is it part of a wider incident?`
}

/* ───────────── Overview ───────────── */

function OverviewCard({ data }: { data: Overview }) {
  const { run, prefill } = useActions()
  const [metric, setMetric] = useState<'n_events' | 'error_rate'>('n_events')
  const series = data.timeline[metric]
    .filter((p) => p.value != null)
    .map((p) => ({ t: Date.parse(p.window_start), v: Number(p.value) }))
  const markers = data.timeline.anomalies.map((a) => ({ t: Date.parse(a.window.start), id: a.anomaly_id }))
  const levelTone = (l: string) => (/^FATAL$/i.test(l) ? 'bad' : /WARN/i.test(l) ? 'warn' : 'dim')
  const facts = [
    `${num(data.line_count)} lines`,
    `${num(data.template_count)} templates`,
    data.rack_count ? `${num(data.rack_count)} racks` : null,
    data.instance_count ? `${num(data.instance_count)} instances` : null,
    `${num(data.host_count)} hosts`,
    `${num(data.anomaly_count)} anomalies`,
  ].filter(Boolean)

  return (
    <Card>
      <CardHead
        title={`${DS_NAME[data.dataset]} overview`}
        meta={`${day(data.time_range.start)} → ${day(data.time_range.end)} · UTC`}
        right={
          <GlassTabs
            aria-label="Timeline metric"
            size="sm"
            value={metric}
            onValueChange={setMetric}
            options={[
              { value: 'n_events', label: 'Events / h' },
              { value: 'error_rate', label: 'Error rate' },
            ]}
          />
        }
      />
      <p className="mb-5 text-[15px] leading-relaxed text-fg">{facts.join(' · ')}</p>
      <TimeChart
        points={series}
        markers={markers}
        format={metric === 'error_rate' ? (v) => pct(v, 0) : compact}
        onMarker={(id) => run(`/evidence ${id}`)}
      />
      <p className="mt-2 text-[12px] text-fg-3">Red marks: the top-ranked anomalies. Click one for its evidence.</p>
      <div className="mt-6 grid gap-8 sm:grid-cols-2">
        <div>
          <h4 className="mb-3 text-[13px] font-medium text-fg-2">Levels</h4>
          <Bars rows={data.levels.slice(0, 6).map((l) => ({ label: l.level, value: l.count, note: num(l.count), tone: levelTone(l.level) }))} />
        </div>
        <div>
          <h4 className="mb-3 text-[13px] font-medium text-fg-2">Services</h4>
          <Bars rows={data.services.slice(0, 6).map((s) => ({ label: s.service, value: s.count, note: num(s.count) }))} />
        </div>
      </div>
      <div className="mt-6 flex flex-wrap gap-2">
        <GlassButton size="sm" onClick={() => run(`/anomalies ${data.dataset}`)}>
          Top anomalies
        </GlassButton>
        <GlassButton size="sm" onClick={() => run(`/templates ${data.dataset}`)}>
          Templates
        </GlassButton>
        <GlassButton size="sm" onClick={() => prefill(`What early signals indicate risk in ${DS_NAME[data.dataset]}?`)}>
          Ask about early signals
        </GlassButton>
      </div>
    </Card>
  )
}

/* ───────────── Templates ───────────── */

const SORT_LABEL = { count: 'Most frequent', rarity: 'Rarest', first_seen: 'Newest' } as const
type Sort = keyof typeof SORT_LABEL

function TemplatesCard({ data: initial }: { data: TemplatesResult }) {
  const [data, setData] = useState(initial)
  const [sort, setSort] = useState<Sort>((initial.sort as Sort) ?? 'count')
  const [loading, setLoading] = useState(false)
  const change = async (s: Sort) => {
    setSort(s)
    setLoading(true)
    try {
      setData(await api.templates(initial.dataset, s))
    } finally {
      setLoading(false)
    }
  }
  const classTone = (c: string) => (c === 'error' ? 'bad' : c === 'warning' || c === 'timeout' ? 'warn' : c === 'info' ? 'dim' : 'ok')
  return (
    <Card>
      <CardHead
        title={`${DS_NAME[initial.dataset]} templates`}
        meta={`Drain3 · ${SORT_LABEL[sort].toLowerCase()}`}
        right={
          <GlassTabs
            aria-label="Sort templates"
            size="sm"
            value={sort}
            onValueChange={change}
            options={(Object.keys(SORT_LABEL) as Sort[]).map((k) => ({ value: k, label: SORT_LABEL[k] }))}
          />
        }
      />
      <div className={`overflow-x-auto transition-opacity ${loading ? 'opacity-40' : ''}`} aria-busy={loading}>
        <table className="w-full min-w-[560px] border-collapse">
          <thead>
            <tr>
              <th className={`${th} w-12`}>ID</th>
              <th className={th}>Template</th>
              <th className={`${th} w-24`}>Class</th>
              <th className={`${th} w-20 text-right`}>Count</th>
              <th className={`${th} w-28 pl-4`}>First seen</th>
            </tr>
          </thead>
          <tbody>
            {data.templates.map((t) => (
              <tr key={t.template_id}>
                <td className={`${td} font-mono text-[13px] text-fg-3 tabular`}>{t.template_id}</td>
                <td className={`${td} pr-4`}>
                  <span className="line-clamp-2 font-mono text-[12.5px] leading-relaxed break-all text-fg">{t.template}</span>
                </td>
                <td className={td}>
                  <span className="inline-flex items-center gap-2 text-[13px] text-fg-2">
                    <Dot tone={classTone(t.event_class)} />
                    {t.event_class}
                  </span>
                </td>
                <td className={`${td} text-right font-mono text-[13px] text-fg tabular`}>{num(t.count)}</td>
                <td className={`${td} pl-4 font-mono text-[12px] text-fg-3 tabular`}>{day(t.first_seen)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  )
}

/* ───────────── Anomalies ───────────── */

export function AnomalyTable({ rows }: { rows: AnomalySummary[] }) {
  const { run, prefill } = useActions()
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse sm:min-w-[600px]">
        <thead>
          <tr>
            <th className={th}>ID</th>
            <th className={th}>Scope</th>
            <th className={`${th} max-sm:hidden`}>Window (UTC)</th>
            <th className={`${th} max-sm:hidden`}>Detectors</th>
            <th className={`${th} text-right`}>Score</th>
            <th className={th}>
              <span className="sr-only">Actions</span>
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map((a) => (
            <tr key={a.anomaly_id}>
              <td className={`${td} pr-3`}>
                <IdLink id={a.anomaly_id} onClick={() => run(`/evidence ${a.anomaly_id}`)} />
              </td>
              <td className={`${td} pr-3 text-[14px] text-fg`}>
                {scopeLabel(a.scope)}
                <div className="font-mono text-[12px] text-fg-3 tabular sm:hidden">
                  {day(a.window.start).slice(5)} {hm(a.window.start)}–{hm(a.window.end)}
                </div>
              </td>
              <td className={`${td} font-mono text-[13px] text-fg-2 tabular max-sm:hidden`}>
                {day(a.window.start).slice(5)} {hm(a.window.start)}–{hm(a.window.end)}
              </td>
              <td className={`${td} text-[13px] text-fg-2 max-sm:hidden`}>{(a.detectors?.length ? a.detectors : [a.detector]).join(', ')}</td>
              <td className={`${td} text-right font-mono text-[13px] text-fg tabular`}>{fixed(a.score)}</td>
              <td className={`${td} pl-4 text-right`}>
                <button
                  type="button"
                  onClick={() => prefill(investigatePrompt(a))}
                  className="cursor-pointer text-[13px] font-medium text-accent-soft transition-colors hover:text-white"
                >
                  Investigate
                </button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function AnomaliesCard({ data }: { data: AnomaliesResult }) {
  return (
    <Card>
      <CardHead
        title={`${DS_NAME[data.dataset]} anomalies`}
        meta={`top ${data.anomalies.length} of ${num(data.total_matching)} · ranked by normalised score`}
      />
      {data.anomalies.length ? <AnomalyTable rows={data.anomalies} /> : <p className="text-[14px] text-fg-2">No anomalies match.</p>}
    </Card>
  )
}

/* ───────────── Evidence ───────────── */

const STEP_MS: Record<string, number> = { '1m': 60e3, '5m': 300e3, '1h': 3600e3 }

/** Windows with no events are absent from the store; for counts they are zeros, not gaps. */
function fillWindows(pts: { t: number; v: number }[], range: { start: string; end: string } | undefined, size: string, zeros: boolean) {
  const step = STEP_MS[size]
  if (!zeros || !range || !step) return pts
  const start = Math.ceil(Date.parse(range.start) / step) * step
  const end = Date.parse(range.end)
  if ((end - start) / step > 600) return pts
  const have = new Map(pts.map((p) => [Math.round(p.t / step) * step, p.v]))
  const out: { t: number; v: number }[] = []
  for (let t = start; t <= end; t += step) out.push({ t, v: have.get(t) ?? 0 })
  return out
}

function EvidenceCard({ data }: { data: EvidenceResult }) {
  const { run } = useActions()
  const a = data.anomaly
  const drivers = (data.explanation?.drivers?.length ? data.explanation.drivers : a.attributions).slice(0, 5)
  const hasShap = drivers.some((d) => d.shap != null)
  const metric = data.metric
  const points = fillWindows(
    (metric?.points ?? []).filter((p) => p.value != null).map((p) => ({ t: Date.parse(p.window_start), v: Number(p.value) })),
    metric?.range,
    String((a.metadata as { window_size?: string } | undefined)?.window_size ?? '5m'),
    metric?.name !== 'error_rate' && !String(metric?.name).startsWith('latency'),
  )
  const levelClass = (l: string) =>
    /FATAL|FAILURE|SEVERE|CRITICAL/i.test(l) ? 'text-bad' : /ERROR/i.test(l) ? 'text-bad' : /WARN/i.test(l) ? 'text-warn' : 'text-fg-3'

  return (
    <Card>
      <CardHead
        title={
          <span className="font-mono text-[15px]">
            {a.anomaly_id} <span className="font-sans text-fg-2">· {scopeLabel(a.scope)}</span>
          </span>
        }
        meta={`${(a.detectors?.length ? a.detectors : [a.detector]).join(' + ')} · ${windowLabel(a.window)} UTC · score ${fixed(a.score)} / threshold ${fixed(a.threshold)}`}
      />
      <div className="grid grid-cols-[minmax(0,1fr)] gap-7">
        <section className="min-w-0">
          <h4 className="mb-3 text-[13px] font-medium text-fg-2">{hasShap ? 'Drivers (SHAP)' : 'Drivers, observed vs baseline'}</h4>
          <Bars
            rows={drivers.map((d) => {
              const ratio = d.value != null && d.baseline ? d.value / Math.max(d.baseline, 1e-9) : 0
              return {
                label: <span className="font-mono text-[12.5px]">{d.template ? `${d.feature} · ${d.template.slice(0, 32)}` : d.feature}</span>,
                value: hasShap ? Math.abs(d.shap ?? 0) : Math.log10(Math.max(ratio, 1)) + 0.05,
                note: hasShap ? fixed(d.shap, 3) : d.value != null ? `${compact(d.value)} vs ${compact(d.baseline)}` : '–',
              }
            })}
          />
        </section>
        {metric && points.length > 0 && (
          <section className="min-w-0">
            <TimeChart
              label={`${metric.name.replace(/_/g, ' ')} · ${scopeLabel(a.scope)}`}
              points={points}
              height={150}
              band={{ start: Date.parse(a.window.start), end: Date.parse(a.window.end) }}
              format={metric.name === 'error_rate' ? (v) => pct(v, 0) : compact}
            />
          </section>
        )}
        {data.sample_logs.length > 0 && (
          <section className="min-w-0">
            <h4 className="mb-2 text-[13px] font-medium text-fg-2">Log lines</h4>
            <div className="overflow-x-auto border-y border-rule py-2">
              {data.sample_logs.map((l) => (
                <div key={l.event_id} className="flex gap-3 font-mono text-[12px] leading-6 whitespace-nowrap tabular">
                  <span className="text-fg-3">{l.event_id}</span>
                  <span className="text-fg-3">{l.ts.slice(11, 19)}</span>
                  <span className="text-fg-2">{l.host}</span>
                  <span className={`w-14 shrink-0 ${levelClass(l.level)}`}>{l.level}</span>
                  <span className="text-fg">{l.message}</span>
                </div>
              ))}
            </div>
          </section>
        )}
      </div>
      <div className="mt-6 flex flex-wrap gap-2">
        <GlassButton size="sm" icon={<Sparkles />} iconPosition="start" onClick={() => run(investigatePrompt(a))}>
          Investigate with the agent
        </GlassButton>
      </div>
    </Card>
  )
}

/* ───────────── Findings ───────────── */

function FindingsCard({ data }: { data: FindingsResult }) {
  const { run, dataset } = useActions()
  if (!data.findings.length)
    return (
      <Card>
        <CardHead title="Findings" />
        <p className="max-w-[60ch] text-[15px] leading-relaxed text-fg-2">
          No findings yet. Ask a question: the explorer records each finding with the anomaly and log IDs it rests on, and the
          verifier checks every citation against the evidence store.
        </p>
        <div className="mt-5">
          <GlassButton size="sm" icon={<ArrowUpRight />} onClick={() => run(`What are the top risks in ${DS_NAME[dataset]} right now?`)}>
            Ask for the top risks in {DS_NAME[dataset]}
          </GlassButton>
        </div>
      </Card>
    )
  const tone = { verified: 'ok', proposed: 'warn', rejected: 'bad' } as const
  return (
    <Card>
      <CardHead title="Findings" meta={`${data.count} recorded by the agents`} />
      <ul className="grid gap-5">
        {data.findings.map((f) => (
          <li key={f.finding_id} className="border-t border-rule pt-4 first:border-0 first:pt-0">
            <div className="flex items-center gap-2.5">
              <Dot tone={tone[f.status]} />
              <span className="font-mono text-[13px] text-fg-2">{f.finding_id}</span>
              <span className="text-[12px] text-fg-3">
                {f.status} · {f.severity} · {f.agent}
              </span>
            </div>
            <h4 className="mt-1.5 text-[16px] font-semibold text-fg">{f.title}</h4>
            <p className="mt-1 max-w-[70ch] text-[14px] leading-relaxed text-fg-2">{f.claim}</p>
            {f.anomaly_ids.length > 0 && (
              <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1">
                {f.anomaly_ids.map((id) => (
                  <IdLink key={id} id={id} onClick={() => run(`/evidence ${id}`)} />
                ))}
              </div>
            )}
            {f.verifier_notes && <p className="mt-2 text-[13px] text-fg-3">Verifier: {f.verifier_notes}</p>}
          </li>
        ))}
      </ul>
    </Card>
  )
}

/* ───────────── Evaluation ───────────── */

const DETECTOR_LABEL: Record<string, string> = {
  baseline_any_fatal: 'Any-FATAL baseline',
  robust_zscore: 'Robust z-score',
  ewma: 'EWMA drift',
  rare_template: 'Rare template',
  iforest_window: 'IsolationForest',
  markov_sequence: 'Markov sequence',
  ensemble: 'Ensemble',
}

function EvalCard({ data }: { data: EvalResult }) {
  const rows = [...data.bgl_overall].sort((a, b) => b.f1 - a.f1)
  const bestF1 = Math.max(...rows.filter((r) => r.detector !== 'baseline_any_fatal').map((r) => r.f1))
  const nonAlertFatal = data.bgl_fatal_baseline?.non_alert_fatal_events
  return (
    <Card>
      <CardHead title="Detector evaluation" meta={`BGL · ${data.window_size} windows · labels read by eval only`} />
      {nonAlertFatal != null && (
        <p className="mb-4 max-w-[68ch] text-[14px] leading-relaxed text-fg-2">
          Severity is not risk: {num(nonAlertFatal)} FATAL lines in BGL are not alerts, so flagging every FATAL window is the baseline to beat.
        </p>
      )}
      <div className="overflow-x-auto">
        <table className="w-full min-w-[520px] border-collapse">
          <thead>
            <tr>
              <th className={th}>Detector</th>
              <th className={`${th} text-right`}>Precision</th>
              <th className={`${th} text-right`}>Recall</th>
              <th className={`${th} text-right`}>F1</th>
              <th className={`${th} text-right`}>PR-AUC</th>
              <th className={`${th} text-right`}>Flagged</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const base = r.detector === 'baseline_any_fatal'
              const best = !base && r.f1 === bestF1
              return (
                <tr key={r.detector} className={base ? 'text-fg-3' : ''}>
                  <td className={`${td} text-[14px] ${base ? 'italic' : 'text-fg'}`}>{DETECTOR_LABEL[r.detector] ?? r.detector}</td>
                  <td className={`${td} text-right font-mono text-[13px] tabular`}>{fixed(r.precision, 3)}</td>
                  <td className={`${td} text-right font-mono text-[13px] tabular`}>{fixed(r.recall, 3)}</td>
                  <td className={`${td} text-right font-mono text-[13px] tabular ${best ? 'font-semibold text-accent-soft' : ''}`}>{fixed(r.f1, 3)}</td>
                  <td className={`${td} text-right font-mono text-[13px] tabular`}>{fixed(r.pr_auc, 3)}</td>
                  <td className={`${td} text-right font-mono text-[13px] tabular`}>{num(r.n_flagged_windows)}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      {data.openstack_rankings.length > 0 && (
        <>
          <h4 className="mt-7 mb-1 text-[13px] font-medium text-fg-2">OpenStack: where the labelled instances rank</h4>
          <p className="mb-3 text-[13px] text-fg-3">
            {data.openstack_rankings[0].n_positives} injected-failure instances among {data.openstack_rankings[0].n_instances}. Lower ranks are better.
          </p>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[460px] border-collapse">
              <thead>
                <tr>
                  <th className={th}>Detector</th>
                  <th className={th}>Ranks of positives</th>
                  <th className={`${th} text-right`}>Recall@10</th>
                  <th className={`${th} text-right`}>MRR</th>
                </tr>
              </thead>
              <tbody>
                {data.openstack_rankings.map((r) => (
                  <tr key={r.detector}>
                    <td className={`${td} text-[14px] text-fg`}>{DETECTOR_LABEL[r.detector] ?? r.detector}</td>
                    <td className={`${td} font-mono text-[13px] text-fg-2 tabular`}>{r.positive_ranks.map((p) => p.rank).join(', ')}</td>
                    <td className={`${td} text-right font-mono text-[13px] tabular`}>{fixed(r.recall_at_10, 2)}</td>
                    <td className={`${td} text-right font-mono text-[13px] tabular`}>{fixed(r.mrr, 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </Card>
  )
}

/* ───────────── Help ───────────── */

function HelpCard() {
  const { prefill } = useActions()
  return (
    <Card>
      <CardHead title="Commands" meta="slash commands read the tools directly: instant and free" />
      <dl className="grid grid-cols-[auto_1fr] gap-x-6 gap-y-2.5">
        {COMMANDS.map((c) => (
          <div key={c.name} className="contents">
            <dt>
              <button
                type="button"
                onClick={() => prefill(`/${c.name} `)}
                className="cursor-pointer font-mono text-[13px] text-fg transition-colors hover:text-accent-soft"
              >
                /{c.name} <span className="text-fg-3">{c.hint}</span>
              </button>
            </dt>
            <dd className="text-[14px] text-fg-2">{c.description}</dd>
          </div>
        ))}
        <dt className="font-mono text-[13px] text-fg">anything else</dt>
        <dd className="text-[14px] text-fg-2">Asked to the agent: orchestrator → explorer → verifier. Shows its cost.</dd>
      </dl>
    </Card>
  )
}
