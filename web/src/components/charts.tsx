import { useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { compact } from '@/lib/format'

function useWidth<T extends HTMLElement>() {
  const ref = useRef<T>(null)
  const [w, setW] = useState(0)
  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    const ro = new ResizeObserver(([e]) => setW(Math.round(e.contentRect.width)))
    ro.observe(el)
    setW(Math.round(el.getBoundingClientRect().width))
    return () => ro.disconnect()
  }, [])
  return [ref, w] as const
}

export interface Pt {
  t: number
  v: number
}

const pad2 = (n: number) => String(n).padStart(2, '0')
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

function tickLabel(t: number, span: number): string {
  const d = new Date(t)
  if (span > 20 * 86400e3) return `${MONTHS[d.getUTCMonth()]} ${d.getUTCDate()}`
  if (span > 2 * 86400e3) return `${MONTHS[d.getUTCMonth()]} ${d.getUTCDate()}`
  return `${pad2(d.getUTCHours())}:${pad2(d.getUTCMinutes())}`
}

function niceMax(v: number): number {
  if (v <= 0) return 1
  const p = 10 ** Math.floor(Math.log10(v))
  for (const m of [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * p >= v) return m * p
  return 10 * p
}

/**
 * A single series over time. Markers are anomaly windows: a dot on the line at its value, a
 * hairline down to the axis. `band` shades one window (the evidence window).
 */
export function TimeChart({
  points,
  markers = [],
  band,
  height = 168,
  format = compact,
  label,
  onMarker,
}: {
  points: Pt[]
  markers?: { t: number; id: string }[]
  band?: { start: number; end: number }
  height?: number
  format?: (v: number) => string
  label?: ReactNode
  onMarker?: (id: string) => void
}) {
  const [ref, width] = useWidth<HTMLDivElement>()
  const [hover, setHover] = useState<number | null>(null)
  const left = 44
  const right = 8
  const top = 10
  const bottom = 22
  const W = Math.max(0, width)
  const H = height
  const innerW = Math.max(1, W - left - right)
  const innerH = H - top - bottom

  const sorted = [...points].sort((a, b) => a.t - b.t)
  const t0 = Math.min(sorted[0]?.t ?? 0, band?.start ?? Infinity)
  const t1 = Math.max(sorted.at(-1)?.t ?? 1, band?.end ?? -Infinity)
  const span = Math.max(1, t1 - t0)
  const yMax = niceMax(Math.max(...sorted.map((p) => p.v), 0))
  const x = (t: number) => left + ((t - t0) / span) * innerW
  const y = (v: number) => top + innerH - (v / yMax) * innerH

  const path = sorted.map((p, i) => `${i ? 'L' : 'M'}${x(p.t).toFixed(1)},${y(p.v).toFixed(1)}`).join('')
  const area = sorted.length ? `${path}L${x(sorted.at(-1)!.t).toFixed(1)},${y(0)}L${x(sorted[0].t).toFixed(1)},${y(0)}Z` : ''
  const ticks = 5
  const xTicks = Array.from({ length: ticks }, (_, i) => t0 + (span * i) / (ticks - 1))
  const nearest = (t: number) => sorted.reduce((best, p) => (Math.abs(p.t - t) < Math.abs(best.t - t) ? p : best), sorted[0])
  const valueAt = (t: number) => nearest(t)?.v ?? 0
  const hovered = hover != null && sorted.length ? nearest(hover) : null

  return (
    <div className="relative">
      {label && <div className="mb-2 text-[13px] font-medium text-fg-2">{label}</div>}
      <div ref={ref} className="relative w-full" style={{ height: H }}>
        {W > 0 && (
          <svg
            width={W}
            height={H}
            className="block overflow-visible"
            role="img"
            aria-label={typeof label === 'string' ? label : 'Time series'}
            onPointerMove={(e) => {
              const r = e.currentTarget.getBoundingClientRect()
              const px = e.clientX - r.left
              if (px < left || px > W - right) return setHover(null)
              setHover(t0 + ((px - left) / innerW) * span)
            }}
            onPointerLeave={() => setHover(null)}
          >
            <defs>
              <linearGradient id="tc-fill" x1="0" x2="0" y1="0" y2="1">
                <stop offset="0" stopColor="#3291ff" stopOpacity="0.28" />
                <stop offset="1" stopColor="#3291ff" stopOpacity="0" />
              </linearGradient>
            </defs>
            {[0, 0.5, 1].map((f) => (
              <g key={f}>
                <line x1={left} x2={W - right} y1={y(yMax * f)} y2={y(yMax * f)} stroke="rgb(255 255 255 / 0.07)" />
                <text x={left - 8} y={y(yMax * f) + 4} textAnchor="end" className="fill-fg-3 font-mono text-[11px] tabular">
                  {format(yMax * f)}
                </text>
              </g>
            ))}
            {band && (
              <rect
                x={x(band.start)}
                width={Math.max(3, x(band.end) - x(band.start))}
                y={top}
                height={innerH}
                fill="#3291ff"
                fillOpacity="0.16"
                rx="2"
              />
            )}
            <path d={area} fill="url(#tc-fill)" />
            <path d={path} fill="none" stroke="#3291ff" strokeWidth="1.6" strokeLinejoin="round" strokeLinecap="round" />
            {markers.map((m) => (
              <g
                key={m.id}
                className={onMarker ? 'cursor-pointer' : ''}
                onClick={() => onMarker?.(m.id)}
                role={onMarker ? 'button' : undefined}
                aria-label={onMarker ? `Evidence for ${m.id}` : undefined}
              >
                <line x1={x(m.t)} x2={x(m.t)} y1={y(valueAt(m.t))} y2={y(0)} stroke="#ff453a" strokeOpacity="0.5" strokeDasharray="2 3" />
                <circle cx={x(m.t)} cy={y(valueAt(m.t))} r="4" fill="#000" stroke="#ff453a" strokeWidth="1.8" />
              </g>
            ))}
            {xTicks.map((t, i) => (
              <text
                key={t}
                x={x(t)}
                y={H - 4}
                textAnchor={i === 0 ? 'start' : i === ticks - 1 ? 'end' : 'middle'}
                className="fill-fg-3 font-mono text-[11px] tabular"
              >
                {tickLabel(t, span)}
              </text>
            ))}
            {hovered && (
              <g pointerEvents="none">
                <line x1={x(hovered.t)} x2={x(hovered.t)} y1={top} y2={y(0)} stroke="rgb(255 255 255 / 0.25)" />
                <circle cx={x(hovered.t)} cy={y(hovered.v)} r="3.5" fill="#fff" />
              </g>
            )}
          </svg>
        )}
        {hovered && (
          <div
            className="pointer-events-none absolute -top-1 rounded-md bg-white/10 px-2 py-1 font-mono text-[11px] text-fg tabular backdrop-blur-md"
            style={{ left: Math.min(Math.max(x(hovered.t) - 60, 0), Math.max(0, W - 130)) }}
          >
            {new Date(hovered.t).toISOString().slice(0, 16).replace('T', ' ')} · {format(hovered.v)}
          </div>
        )}
      </div>
    </div>
  )
}

/** Horizontal bars, one per row, shared scale. */
export function Bars({
  rows,
  tone = 'accent',
  format = compact,
}: {
  rows: { label: ReactNode; value: number; note?: ReactNode; tone?: 'accent' | 'bad' | 'warn' | 'dim' }[]
  tone?: 'accent' | 'bad' | 'warn' | 'dim'
  format?: (v: number) => string
}) {
  const max = Math.max(...rows.map((r) => r.value), 1)
  const color = { accent: 'bg-accent', bad: 'bg-bad', warn: 'bg-warn', dim: 'bg-white/35' }
  return (
    <div className="grid grid-cols-[minmax(84px,auto)_1fr_auto] items-center gap-x-4 gap-y-2.5">
      {rows.map((r, i) => (
        <div key={i} className="contents">
          <div className="truncate text-[13px] text-fg-2">{r.label}</div>
          <div className="h-2 overflow-hidden rounded-full bg-white/[0.07]">
            <div
              className={`h-full w-full origin-left rounded-full ${color[r.tone ?? tone]}`}
              style={{ transform: `scaleX(${Math.max(0.015, r.value / max)})`, transition: 'transform 600ms var(--ease-out-expo)' }}
            />
          </div>
          <div className="text-right font-mono text-[12px] text-fg tabular">{r.note ?? format(r.value)}</div>
        </div>
      ))}
    </div>
  )
}
