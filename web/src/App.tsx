import { useEffect, useMemo, useRef, useState } from 'react'
import { ChatView } from '@/chat/ChatView'
import type { ComposerHandle } from '@/chat/Composer'
import { ViewToggle, type View } from '@/components/ViewToggle'
import { ActionsContext } from '@/lib/actions'
import { api } from '@/lib/api'
import { sweepView } from '@/lib/sweep'
import { useConversation } from '@/lib/useConversation'
import { TerminalView } from '@/terminal/TerminalView'

const VIEW_KEY = 'logpulse.view'

function initialView(): View {
  try {
    const v = localStorage.getItem(VIEW_KEY)
    if (v === 'terminal' || v === 'chat') return v
  } catch {
    /* storage blocked */
  }
  return 'chat'
}

export default function App() {
  const convo = useConversation()
  const [view, setView] = useState<View>(initialView)
  const [draft, setDraft] = useState('')
  const [mode, setMode] = useState('connecting')
  const composer = useRef<ComposerHandle>(null)
  const toggleRef = useRef<HTMLElement | null>(null)

  useEffect(() => {
    api
      .health()
      .then((h) => setMode(h.mode))
      .catch(() => setMode('offline'))
  }, [])

  useEffect(() => {
    try {
      localStorage.setItem(VIEW_KEY, view)
    } catch {
      /* storage blocked */
    }
  }, [view])

  const history = useMemo(() => convo.turns.map((t) => t.input), [convo.turns])

  const switchTo = (next: View, control: HTMLElement | null = toggleRef.current) => {
    if (next === view) return
    if (control) toggleRef.current = control
    sweepView(control, () => setView(next))
  }

  const actions = useMemo(
    () => ({
      run: (input: string) => void convo.submit(input),
      prefill: (input: string) => {
        setDraft(input)
        requestAnimationFrame(() => composer.current?.focus())
      },
      dataset: convo.dataset,
    }),
    [convo],
  )

  return (
    <ActionsContext.Provider value={actions}>
      <ViewToggle view={view} onChange={(v, el) => switchTo(v, el)} />
      <div className="h-full" hidden={view !== 'chat'}>
        <ChatView convo={convo} draft={draft} setDraft={setDraft} history={history} composerRef={composer} />
      </div>
      <div className="h-full" hidden={view !== 'terminal'}>
        <TerminalView
          convo={convo}
          draft={draft}
          setDraft={setDraft}
          history={history}
          mode={mode}
          active={view === 'terminal'}
          onClose={() => switchTo('chat', toggleRef.current ?? document.querySelector<HTMLElement>('[data-sweep-keep]'))}
        />
      </div>
      {mode === 'offline' && view === 'chat' && (
        <div role="status" className="fixed bottom-1.5 left-1/2 z-50 -translate-x-1/2 text-[12px] text-fg-3">
          Agent service offline · start it with <code className="font-mono text-fg-2">uv run logpulse serve</code>
        </div>
      )}
    </ActionsContext.Provider>
  )
}
