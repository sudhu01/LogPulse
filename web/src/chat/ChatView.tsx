import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { GlassButton, GlassCard, GlassTabs } from '@/components/liquid-glass'
import { api } from '@/lib/api'
import { num } from '@/lib/format'
import { CLEAR_ON_BLACK, FROSTED_BAR } from '@/lib/glass'
import type { Dataset } from '@/lib/types'
import type { Conversation } from '@/lib/useConversation'
import { Composer, type ComposerHandle } from './Composer'
import { TurnChat } from './TurnChat'

export function Wordmark({ className = '' }: { className?: string }) {
  return (
    <span className={`inline-flex items-center gap-2 text-[19px] font-semibold tracking-[-0.02em] text-white ${className}`}>
      <svg viewBox="0 0 32 32" className="size-[22px]" aria-hidden>
        <path d="M3 17h6l2.6-8 5 15 3-10 1.6 3H29" fill="none" stroke="#3291ff" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
      LogPulse
    </span>
  )
}

const SUGGESTIONS = ['/overview bgl', '/anomalies bgl', '/templates openstack', 'What early signals preceded the 1 Dec 2005 burst in BGL?']
const AGENT_CHIP = 'Signals before the 1 Dec burst'

interface Props {
  convo: Conversation
  draft: string
  setDraft: (v: string) => void
  history: string[]
  composerRef: React.RefObject<ComposerHandle | null>
}

function useDatasetStats() {
  const [stats, setStats] = useState<{ bgl?: number; openstack?: number; anomalies?: number } | null>(null)
  useEffect(() => {
    let live = true
    Promise.allSettled([api.anomalies('bgl', { limit: 1 }), api.anomalies('openstack', { limit: 1 })]).then(([b, o]) => {
      if (!live) return
      setStats({
        anomalies: (b.status === 'fulfilled' ? b.value.total_matching : 0) + (o.status === 'fulfilled' ? o.value.total_matching : 0),
      })
    })
    return () => {
      live = false
    }
  }, [])
  return stats
}

function DatasetTabs({ dataset, onChange }: { dataset: Dataset; onChange: (d: Dataset) => void }) {
  return (
    <GlassTabs<Dataset>
      aria-label="Dataset"
      size="lg"
      value={dataset}
      onValueChange={onChange}
      highlightClassName="bg-[#3291ff]"
      options={[
        { value: 'bgl', label: 'BGL' },
        { value: 'openstack', label: 'OpenStack' },
      ]}
    />
  )
}

export function ChatView({ convo, draft, setDraft, history, composerRef }: Props) {
  const { turns, submit, interrupt, running, dataset, setDataset } = convo
  const stats = useDatasetStats()
  const scroller = useRef<HTMLDivElement>(null)
  const stick = useRef(true)

  const column = useRef<HTMLDivElement>(null)
  // Follow the stream while the reader is at the bottom; leave them be once they scroll up.
  // Content that lands after a turn ends (the reviewed-anomalies table) grows the column too.
  useLayoutEffect(() => {
    const el = scroller.current
    if (el && stick.current) el.scrollTop = el.scrollHeight
  })
  useEffect(() => {
    const col = column.current
    const el = scroller.current
    if (!col || !el) return
    const ro = new ResizeObserver(() => {
      if (stick.current) el.scrollTop = el.scrollHeight
    })
    ro.observe(col)
    return () => ro.disconnect()
  }, [turns.length > 0])

  const composer = (size: 'hero' | 'dock') => (
    <Composer
      ref={composerRef}
      size={size}
      value={draft}
      onChange={setDraft}
      onSubmit={(v) => {
        stick.current = true
        void submit(v)
      }}
      onInterrupt={interrupt}
      running={!!running}
      history={history}
      placeholder={
        typeof window !== 'undefined' && window.innerWidth < 640
          ? 'Ask, or type / for commands'
          : size === 'hero'
            ? `Ask about ${dataset === 'bgl' ? 'BGL' : 'OpenStack'}, or type / for commands`
            : undefined
      }
    />
  )

  if (turns.length === 0)
    return (
      <main className="relative flex h-full flex-col items-center overflow-y-auto px-4">
        <header className="fixed top-[30px] left-[34px] z-40 max-sm:top-5 max-sm:left-5">
          <Wordmark />
        </header>
        <div className="flex w-full max-w-[860px] flex-1 flex-col items-center justify-center pt-24 pb-16">
          <h1 className="text-center text-[clamp(44px,7vw,76px)] leading-[1.02] font-semibold tracking-[-0.035em] text-balance text-white">
            Ask your logs.
          </h1>
          <p className="mt-5 text-center text-[clamp(16px,1.9vw,22px)] text-fg-2 tabular">
            4,747,963 BGL lines · 207,820 OpenStack lines
            {stats?.anomalies ? ` · ${num(stats.anomalies)} anomalies on record` : ''}
          </p>
          <div className="mt-10 w-full">{composer('hero')}</div>
          <div className="mt-6 flex flex-wrap justify-center gap-2">
            {SUGGESTIONS.map((s) => (
              <GlassButton key={s} size="md" onClick={() => void submit(s)} className={s.startsWith('/') ? 'font-mono !font-medium' : '!font-medium'}>
                {s.startsWith('/') ? s : AGENT_CHIP}
              </GlassButton>
            ))}
          </div>
          <p className="mt-6 text-center text-[14px] text-fg-3">Slash commands are free. Questions run the agent and show what they cost.</p>
          <div className="mt-12 flex items-center gap-3 text-[14px] text-fg-2">
            Default dataset
            <DatasetTabs dataset={dataset} onChange={setDataset} />
          </div>
        </div>
      </main>
    )

  return (
    <main className="relative h-full">
      {/* Floating glass bar; the conversation scrolls under it and is bent at its rim. */}
      <div className="fixed inset-x-4 top-4 z-40">
        <GlassCard tint={FROSTED_BAR.tint} blur={FROSTED_BAR.blur} optics={CLEAR_ON_BLACK} className="flex h-16 items-center justify-between rounded-full pr-[132px] pl-7 max-sm:pr-[116px] max-sm:pl-5">
          <Wordmark />
          <div className="absolute left-1/2 -translate-x-1/2 max-md:hidden">
            <DatasetTabs dataset={dataset} onChange={setDataset} />
          </div>
        </GlassCard>
      </div>

      <div
        ref={scroller}
        onScroll={(e) => {
          const el = e.currentTarget
          stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80
        }}
        className="h-full overflow-y-auto px-4"
      >
        <div ref={column} className="mx-auto grid w-full max-w-[760px] grid-cols-[minmax(0,1fr)] gap-12 pt-[120px] pb-[150px]">
          {turns.map((t) => (
            <TurnChat key={t.id} turn={t} />
          ))}
        </div>
      </div>

      <div className="fixed inset-x-4 bottom-6 z-40 mx-auto max-w-[760px]">{composer('dock')}</div>
    </main>
  )
}
