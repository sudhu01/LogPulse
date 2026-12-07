import { useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { COMMANDS, suggest } from '@/lib/commands'
import type { Conversation } from '@/lib/useConversation'
import { AgentOut, Banner, D, G, Help, Line, R, ResultOut } from './render'

interface Props {
  convo: Conversation
  draft: string
  setDraft: (v: string) => void
  history: string[]
  mode: string
  onClose: () => void
  active: boolean
}

const LOGIN = (() => {
  const d = new Date()
  const days = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat']
  const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
  const p = (n: number) => String(n).padStart(2, '0')
  return `Last login: ${days[d.getDay()]} ${months[d.getMonth()]} ${String(d.getDate()).padStart(2)} ${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())} on logpulse`
})()

function useGrid(el: React.RefObject<HTMLElement | null>, active: boolean) {
  const [grid, setGrid] = useState({ cols: 120, rows: 36 })
  useLayoutEffect(() => {
    const node = el.current
    if (!node) return
    const probe = document.createElement('span')
    probe.textContent = 'M'.repeat(50)
    probe.style.cssText = 'position:absolute;visibility:hidden;white-space:pre'
    node.appendChild(probe)
    const measure = () => {
      const cw = probe.getBoundingClientRect().width / 50 || 9
      const lh = parseFloat(getComputedStyle(node).lineHeight) || 23
      const cs = getComputedStyle(node)
      const w = node.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight)
      const h = node.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom)
      // Hidden (display: none) measures as zero: keep the last good grid.
      if (w < 120 || h < 60) return
      setGrid({ cols: Math.max(24, Math.floor(w / cw)), rows: Math.max(4, Math.floor(h / lh)) })
    }
    measure()
    const ro = new ResizeObserver(measure)
    ro.observe(node)
    return () => {
      ro.disconnect()
      probe.remove()
    }
  }, [el, active])
  return grid
}

export function TerminalView({ convo, draft, setDraft, history, mode, onClose, active }: Props) {
  const { turns, submit, interrupt, running, dataset } = convo
  const body = useRef<HTMLDivElement>(null)
  const input = useRef<HTMLInputElement>(null)
  const { cols, rows } = useGrid(body, active)
  const [cursor, setCursor] = useState(0)
  const [recall, setRecall] = useState(-1)
  const [zoomed, setZoomed] = useState(false)
  const [notes, setNotes] = useState<{ after: number; text: string }[]>([])
  const [focused, setFocused] = useState(false)

  useEffect(() => {
    if (active) input.current?.focus({ preventScroll: true })
  }, [active])

  useLayoutEffect(() => {
    const el = body.current
    if (el) el.scrollTop = el.scrollHeight
  })

  const prompt = (ds: string) => (
    <>
      <G>logpulse</G> <span className="text-term-dim">~</span> <G>{ds}</G> <G><b>❯</b></G>{' '}
    </>
  )

  const setValue = (v: string, at = v.length) => {
    setDraft(v)
    setCursor(at)
  }

  const onKey = (e: KeyboardEvent<HTMLInputElement>) => {
    const sync = () => requestAnimationFrame(() => setCursor(input.current?.selectionStart ?? 0))
    if (e.ctrlKey && e.key.toLowerCase() === 'c') {
      e.preventDefault()
      if (running) interrupt()
      else {
        setNotes((n) => [...n, { after: turns.length, text: `${draft}^C` }])
        setValue('')
      }
      return
    }
    if (e.ctrlKey && e.key.toLowerCase() === 'l') {
      e.preventDefault()
      void submit('/clear')
      setNotes([])
      return
    }
    if (e.key === 'Enter') {
      e.preventDefault()
      const v = draft.trim()
      if (!v) {
        setNotes((n) => [...n, { after: turns.length, text: '' }])
        return
      }
      const cmd = v === 'help' || v === 'clear' ? `/${v}` : v
      if (running && !cmd.startsWith('/')) {
        setNotes((n) => [...n, { after: turns.length, text: `${v}\n!agent busy · wait for it or press ctrl-c` }])
        setValue('')
        return
      }
      if (cmd === '/clear') setNotes([])
      void submit(cmd)
      setValue('')
      setRecall(-1)
      return
    }
    if (e.key === 'Tab') {
      e.preventDefault()
      const m = suggest(draft)
      if (m.length === 1) setValue(`/${m[0].name} `)
      else if (m.length > 1) setNotes((n) => [...n, { after: turns.length, text: `${draft}\n~${m.map((c) => `/${c.name}`).join('   ')}` }])
      return
    }
    if (e.key === 'ArrowUp' && history.length) {
      e.preventDefault()
      const next = Math.min(history.length - 1, recall + 1)
      setRecall(next)
      setValue(history[history.length - 1 - next])
      return
    }
    if (e.key === 'ArrowDown') {
      e.preventDefault()
      const next = recall - 1
      setRecall(Math.max(-1, next))
      setValue(next < 0 ? '' : history[history.length - 1 - next])
      return
    }
    sync()
  }

  const title = `logpulse — ${running ? 'agent' : 'ask'} — ${cols}×${rows}`
  const before = draft.slice(0, cursor)
  const at = draft[cursor] ?? ' '
  const after = draft.slice(cursor + 1)

  const transcript = useMemo(() => {
    const out: React.ReactNode[] = []
    const noteAt = (i: number) =>
      notes
        .filter((n) => n.after === i)
        .forEach((n, k) => {
          const [first, second] = n.text.split('\n')
          out.push(
            <Line key={`n${i}-${k}`}>
              {prompt(dataset)}
              {first}
            </Line>,
          )
          if (second?.startsWith('!'))
            out.push(
              <Line key={`n${i}-${k}b`}>
                <R>{second.slice(1)}</R>
              </Line>,
            )
          if (second?.startsWith('~'))
            out.push(
              <Line key={`n${i}-${k}c`}>
                <D>{second.slice(1)}</D>
              </Line>,
            )
        })
    turns.forEach((t, i) => {
      noteAt(i)
      out.push(
        <div key={t.id} className="mb-[1.55em]">
          <Line>
            {prompt(t.dataset)}
            <span className="text-white">{t.input}</span>
          </Line>
          {t.kind === 'command' ? (
            t.status === 'pending' ? (
              <Line>
                <D>…</D>
              </Line>
            ) : t.status === 'error' ? (
              <Line>
                <R>error: </R>
                {t.error}
              </Line>
            ) : t.result ? (
              <ResultOut result={t.result} cols={cols} />
            ) : null
          ) : (
            <AgentOut turn={t} cols={cols} />
          )}
        </div>,
      )
    })
    noteAt(turns.length)
    return out
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [turns, notes, cols, dataset])

  return (
    <main className="flex h-full items-start justify-center px-4 pt-[88px] pb-8 max-sm:px-2 max-sm:pt-[84px] max-sm:pb-2" onClick={() => input.current?.focus({ preventScroll: true })}>
      <section
        aria-label="LogPulse terminal"
        className={`flex flex-col overflow-hidden rounded-[11px] bg-term shadow-[0_0_0_1px_rgb(255_255_255/0.13),0_28px_70px_rgb(0_0_0/0.9),0_10px_24px_rgb(0_0_0/0.6)] transition-[width,height] duration-300 ease-[cubic-bezier(0.16,1,0.3,1)] ${
          zoomed ? 'h-[calc(100dvh-112px)] w-full' : 'h-[min(calc(100dvh-128px),860px)] w-full max-w-[1180px] max-sm:h-[calc(100dvh-92px)]'
        }`}
      >
        <header className="relative flex h-[38px] shrink-0 items-center border-b border-black/60 bg-term-chrome px-4 select-none">
          <div className="group flex gap-2">
            <button type="button" onClick={onClose} aria-label="Close terminal, back to chat" className="grid size-3 cursor-pointer place-items-center rounded-full bg-[#ff5f57] ring-1 ring-black/25 ring-inset">
              <svg viewBox="0 0 8 8" className="size-[7px] opacity-0 group-hover:opacity-100" aria-hidden>
                <path d="M1.5 1.5l5 5M6.5 1.5l-5 5" stroke="#4d0000" strokeWidth="1.3" />
              </svg>
            </button>
            <span aria-hidden className="grid size-3 place-items-center rounded-full bg-[#febc2e] ring-1 ring-black/25 ring-inset">
              <svg viewBox="0 0 8 8" className="size-[7px] opacity-0 group-hover:opacity-100">
                <path d="M1.2 4h5.6" stroke="#5a3d00" strokeWidth="1.3" />
              </svg>
            </span>
            <button type="button" onClick={() => setZoomed((z) => !z)} aria-label={zoomed ? 'Restore window size' : 'Fill the screen'} className="grid size-3 cursor-pointer place-items-center rounded-full bg-[#28c840] ring-1 ring-black/25 ring-inset">
              <svg viewBox="0 0 8 8" className="size-[7px] opacity-0 group-hover:opacity-100" aria-hidden>
                <path d="M2 2h3.2L2 5.2zM6 6H2.8L6 2.8z" fill="#003d00" />
              </svg>
            </button>
          </div>
          <h1 className="pointer-events-none absolute inset-x-0 text-center font-sans text-[13px] font-semibold text-[#c7c7cc]">
            <span className="mr-1.5 inline-block translate-y-[1px] text-[#98989d]" aria-hidden>
              <svg viewBox="0 0 16 16" className="inline size-[13px]">
                <rect x="1" y="2" width="14" height="12" rx="2.5" fill="none" stroke="currentColor" strokeWidth="1.3" />
                <path d="M4 6l2.2 2L4 10M8 10.5h4" fill="none" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </span>
            {title}
          </h1>
        </header>

        <div
          ref={body}
          className="relative min-h-0 flex-1 overflow-y-auto px-5 py-3 font-mono text-[15px] leading-[1.45] text-term-fg selection:bg-white/30 max-sm:text-[11.5px]"
          style={{ fontVariantLigatures: 'none' }}
        >
          <Line>
            <D>{LOGIN}</D>
          </Line>
          <Line />
          <Banner mode={mode} />
          <Line />
          <Line>
            <G>logpulse</G> <span className="text-term-dim">~</span> <G><b>❯</b></G> help
          </Line>
          <Help cols={cols} />
          <Line />
          {transcript}

          {/* The live prompt line: a real input underneath, a drawn block cursor on top. */}
          <div className="relative min-h-[1.55em] whitespace-pre-wrap break-all">
            {prompt(dataset)}
            <span className="text-white">{before}</span>
            <span className={`${focused ? 'caret-blink bg-term-fg text-term' : 'outline outline-1 -outline-offset-1 outline-term-fg'} ${running && !draft ? 'opacity-60' : ''}`}>{at}</span>
            <span className="text-white">{after}</span>
            {running && !draft && <D>{'  '}agent running · ctrl-c to stop</D>}
            <input
              ref={input}
              value={draft}
              aria-label="Terminal input"
              autoComplete="off"
              autoCapitalize="off"
              spellCheck={false}
              onChange={(e) => setValue(e.target.value, e.target.selectionStart ?? e.target.value.length)}
              onKeyDown={onKey}
              onSelect={(e) => setCursor(e.currentTarget.selectionStart ?? 0)}
              onFocus={() => setFocused(true)}
              onBlur={() => setFocused(false)}
              className="absolute inset-0 w-full cursor-text bg-transparent text-transparent caret-transparent opacity-0 outline-none"
            />
          </div>
          {draft.startsWith('/') && !draft.includes(' ') && suggest(draft).length > 0 && (
            <Line>
              <D>{suggest(draft).map((c) => `/${c.name}`).join('   ')}</D>
            </Line>
          )}
          <span className="sr-only">{COMMANDS.length} commands available. Type help.</span>
        </div>
      </section>
    </main>
  )
}
