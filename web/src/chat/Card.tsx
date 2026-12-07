import type { ReactNode } from 'react'
import { GlassCard } from '@/components/liquid-glass'
import { CLEAR_ON_BLACK } from '@/lib/glass'

/** The one content container: a clear glass card over black, 28px corners. Never nested. */
export function Card({ children, className = '' }: { children: ReactNode; className?: string }) {
  return (
    <GlassCard tint={0.1} blur={0} optics={CLEAR_ON_BLACK} className={`w-full min-w-0 p-5 sm:p-6 ${className}`}>
      {children}
    </GlassCard>
  )
}

export function CardHead({ title, meta, right }: { title: ReactNode; meta?: ReactNode; right?: ReactNode }) {
  return (
    <div className="mb-4 flex items-start justify-between gap-4">
      <div className="min-w-0">
        <h3 className="text-[15px] font-semibold tracking-[-0.01em] text-fg">{title}</h3>
        {meta && <div className="mt-0.5 font-mono text-[12px] text-fg-3">{meta}</div>}
      </div>
      {right}
    </div>
  )
}

/** An anomaly or finding ID that opens its evidence (a free lookup). */
export function IdLink({ id, onClick }: { id: string; onClick: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="cursor-pointer rounded-md font-mono text-[13px] whitespace-nowrap text-fg tabular underline decoration-white/25 underline-offset-[5px] transition-colors hover:text-accent-soft hover:decoration-accent-soft"
    >
      {id}
    </button>
  )
}

export function Dot({ tone }: { tone: 'ok' | 'warn' | 'bad' | 'dim' }) {
  const c = { ok: 'bg-ok', warn: 'bg-warn', bad: 'bg-bad', dim: 'bg-fg-3' }[tone]
  return <span aria-hidden className={`inline-block size-2 shrink-0 rounded-full ${c}`} />
}
