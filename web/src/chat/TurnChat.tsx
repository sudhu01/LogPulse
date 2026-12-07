import { Check, ChevronRight, CornerDownRight, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import { api } from '@/lib/api'
import { GlassCard } from '@/components/liquid-glass'
import { CLEAR_ON_BLACK } from '@/lib/glass'
import { useActions } from '@/lib/actions'
import { argsLabel, duration, toolLabel, usd } from '@/lib/format'
import type { AgentEvent, AnomalySummary, Dataset, Turn } from '@/lib/types'
import { digest } from '@/lib/useConversation'
import { Card, CardHead, Dot } from './Card'
import { Markdown } from './Markdown'
import { AnomalyTable, Result } from './Results'

export function TurnChat({ turn }: { turn: Turn }) {
  return (
    <article className="grid min-w-0 grid-cols-[minmax(0,1fr)] gap-5">
      <div className="flex justify-end">
        <GlassCard tint={0.14} blur={0} optics={CLEAR_ON_BLACK} className={`max-w-[85%] rounded-[22px] px-5 py-2.5 text-[16px] leading-snug text-fg ${turn.kind === 'command' ? 'font-mono text-[15px]' : ''}`}>
          {turn.input}
        </GlassCard>
      </div>
      {turn.kind === 'command' ? <CommandBody turn={turn} /> : <AgentBody turn={turn} />}
    </article>
  )
}

function CommandBody({ turn }: { turn: Turn }) {
  if (turn.status === 'pending')
    return (
      <div className="grid gap-3" aria-busy="true" aria-label="Loading">
        <div className="h-4 w-2/5 animate-pulse rounded-full bg-white/[0.07]" />
        <div className="h-40 w-full animate-pulse rounded-[28px] bg-white/[0.05]" />
      </div>
    )
  if (turn.status === 'error') return <ErrorLine text={turn.error ?? 'Something went wrong.'} />
  return turn.result ? (
    <div className="settle min-w-0">
      <Result result={turn.result} />
    </div>
  ) : null
}

function ErrorLine({ text }: { text: string }) {
  return (
    <p className="flex items-start gap-2.5 text-[15px] leading-relaxed text-fg-2">
      <X className="mt-1 size-4 shrink-0 text-bad" aria-hidden />
      <span>{text}</span>
    </p>
  )
}

function stepAgent(ev: AgentEvent): string {
  return ev.agent === 'subagent' ? 'agent' : ev.agent
}

function StepLine({ ev, result, live }: { ev: AgentEvent; result?: AgentEvent; live: boolean }) {
  const delegate = ev.tool_name === 'Task' || ev.tool_name === 'Agent'
  if (delegate) {
    const to = String(ev.arguments?.subagent_type ?? ev.arguments?.agent ?? 'subagent')
    return (
      <li className="flex items-center gap-2 text-fg-2">
        <CornerDownRight className="size-3.5 text-fg-3" aria-hidden />
        <span>
          {stepAgent(ev)} → <span className="text-fg">{to}</span>
        </span>
        {live && !result && <span className="pulse-dot ml-1 size-1.5 rounded-full bg-accent" aria-label="running" />}
      </li>
    )
  }
  return (
    <li className="flex min-w-0 items-center gap-2">
      <span className="shrink-0 text-fg-3">{stepAgent(ev)} ·</span>
      <span className="truncate">
        <span className="text-fg">{toolLabel(ev.tool_name)}</span>
        <span className="text-fg-3">({argsLabel(ev.arguments)})</span>
      </span>
      {result ? (
        result.is_error ? (
          <X className="size-3.5 shrink-0 text-bad" aria-label="failed" />
        ) : (
          <Check className="size-3.5 shrink-0 text-ok" aria-label="done" />
        )
      ) : (
        live && <span className="pulse-dot size-1.5 shrink-0 rounded-full bg-accent" aria-label="running" />
      )}
    </li>
  )
}

/** The anomalies the explorer listed, re-read from the store (a free lookup) so the answer carries its evidence. */
function useReviewed(turn: Turn, steps: AgentEvent[], done: boolean) {
  const [rows, setRows] = useState<AnomalySummary[] | null>(null)
  const call = steps.find((s) => s.tool_name?.endsWith('list_anomalies'))
  const key = call ? JSON.stringify(call.arguments ?? {}) : ''
  useEffect(() => {
    if (!done || !call) return
    const a = (call.arguments ?? {}) as { dataset?: string; detector?: string; scope?: string; limit?: number }
    const ds = (a.dataset === 'openstack' ? 'openstack' : a.dataset === 'bgl' ? 'bgl' : turn.dataset) as Dataset
    let live = true
    api
      .anomalies(ds, { detector: a.detector, scope: typeof a.scope === 'string' ? a.scope : undefined, limit: Math.min(Number(a.limit) || 6, 8) })
      .then((r) => live && setRows(r.anomalies))
      .catch(() => live && setRows(null))
    return () => {
      live = false
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [done, key])
  return rows
}

function AgentBody({ turn }: { turn: Turn }) {
  const { run } = useActions()
  const { steps, findings, text, done, error, results } = digest(turn)
  const live = turn.status === 'pending' || turn.status === 'streaming'
  const reviewed = useReviewed(turn, steps, !!done)
  const [open, setOpen] = useState(false)
  const SHOW = 6
  const hidden = open ? 0 : Math.max(0, steps.length - SHOW)
  const visible = steps.slice(hidden)

  return (
    <div className="grid min-w-0 grid-cols-[minmax(0,1fr)] gap-5">
      {(steps.length > 0 || live) && (
        <ol className="grid gap-1.5 font-mono text-[13px] leading-5" aria-live="polite">
          {hidden > 0 && (
            <li>
              <button type="button" onClick={() => setOpen(true)} className="flex cursor-pointer items-center gap-1 text-fg-3 hover:text-fg">
                <ChevronRight className="size-3.5" aria-hidden /> {hidden} earlier steps
              </button>
            </li>
          )}
          {visible.map((ev) => (
            <StepLine key={ev.tool_use_id ?? ev.ts} ev={ev} result={ev.tool_use_id ? results.get(ev.tool_use_id) : undefined} live={live} />
          ))}
          {live && steps.length === 0 && (
            <li className="flex items-center gap-2 text-fg-3">
              <span className="pulse-dot size-1.5 rounded-full bg-accent" />
              {turn.status === 'pending' ? 'starting the orchestrator' : 'thinking'}
            </li>
          )}
        </ol>
      )}

      {text && (
        <div className="settle">
          <Markdown text={text} />
        </div>
      )}

      {reviewed && reviewed.length > 0 && (
        <div className="settle min-w-0">
          <Card>
            <CardHead title="Anomalies the explorer reviewed" meta="re-read from the evidence store · free" />
            <AnomalyTable rows={reviewed} />
          </Card>
        </div>
      )}

      {findings.length > 0 && (
        <div className="flex flex-wrap gap-2">
          {findings.map((f) => (
            <button key={`${f.finding_id}-${f.status}`} type="button" onClick={() => run('/findings')} className="cursor-pointer">
              <GlassCard tint={0.14} blur={0} optics={CLEAR_ON_BLACK} className="flex items-center gap-2.5 rounded-full px-4 py-2 text-[14px] text-fg">
                <Dot tone={f.status === 'verified' ? 'ok' : f.status === 'rejected' ? 'bad' : 'warn'} />
                <span className="font-mono text-[13px]">{f.finding_id}</span>
                <span className="text-fg-2">{f.status}</span>
                {f.title && <span className="max-w-[36ch] truncate">· {f.title}</span>}
              </GlassCard>
            </button>
          ))}
        </div>
      )}

      {error && <ErrorLine text={error} />}

      {done && (
        <p className="font-mono text-[12px] text-fg-3 tabular">
          {[usd(done.total_cost_usd), done.num_turns != null ? `${done.num_turns} turns` : '', duration(done.duration_ms), done.interrupted ? 'interrupted' : '']
            .filter(Boolean)
            .join(' · ')}
        </p>
      )}
    </div>
  )
}
