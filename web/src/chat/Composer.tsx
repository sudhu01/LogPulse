import { ArrowUp, Square } from 'lucide-react'
import { forwardRef, useImperativeHandle, useRef, useState, type KeyboardEvent } from 'react'
import { GlassButton, GlassCard, GlassLayer } from '@/components/liquid-glass'
import { suggest } from '@/lib/commands'
import { CLEAR_ON_BLACK, FROSTED_BAR } from '@/lib/glass'

export interface ComposerHandle {
  focus: () => void
}

interface Props {
  value: string
  onChange: (v: string) => void
  onSubmit: (v: string) => void
  onInterrupt: () => void
  running: boolean
  history: string[]
  size?: 'hero' | 'dock'
  placeholder?: string
}

/** The glass pill everything is typed into. Slash commands get a suggestion list above it. */
export const Composer = forwardRef<ComposerHandle, Props>(function Composer(
  { value, onChange, onSubmit, onInterrupt, running, history, size = 'dock', placeholder = 'Ask LogPulse, or type / for commands' },
  handle,
) {
  const input = useRef<HTMLInputElement>(null)
  const [sel, setSel] = useState(0)
  const [recall, setRecall] = useState(-1)
  useImperativeHandle(handle, () => ({ focus: () => input.current?.focus() }))

  const matches = suggest(value)
  const hero = size === 'hero'

  const complete = (name: string) => {
    onChange(`/${name} `)
    setSel(0)
    input.current?.focus()
  }

  const send = () => {
    const v = value.trim()
    if (!v || running) return
    onSubmit(v)
    onChange('')
    setRecall(-1)
  }

  const onKey = (e: KeyboardEvent<HTMLInputElement>) => {
    if (matches.length) {
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault()
        setSel((s) => (s + (e.key === 'ArrowDown' ? 1 : matches.length - 1)) % matches.length)
        return
      }
      if (e.key === 'Tab' || (e.key === 'Enter' && value.trim() !== `/${matches[sel]?.name}`)) {
        e.preventDefault()
        complete(matches[Math.min(sel, matches.length - 1)].name)
        return
      }
      if (e.key === 'Escape') {
        onChange('')
        return
      }
    }
    if (e.key === 'Enter') {
      e.preventDefault()
      send()
    } else if (e.key === 'ArrowUp' && (!value || recall >= 0) && history.length) {
      e.preventDefault()
      const next = Math.min(history.length - 1, recall + 1)
      setRecall(next)
      onChange(history[history.length - 1 - next])
    } else if (e.key === 'ArrowDown' && recall >= 0) {
      e.preventDefault()
      const next = recall - 1
      setRecall(next)
      onChange(next < 0 ? '' : history[history.length - 1 - next])
    } else if (e.key === 'Escape' && running) {
      onInterrupt()
    }
  }

  return (
    <div className="relative w-full">
      {matches.length > 0 && (
        <div className={`absolute inset-x-0 z-20 ${hero ? 'top-full mt-3' : 'bottom-full mb-3'}`}>
          <GlassCard tint={0.72} blur={12} optics={CLEAR_ON_BLACK} className="rounded-[24px] p-2">
            <ul role="listbox" aria-label="Commands">
              {matches.map((c, i) => (
                <li key={c.name} role="option" aria-selected={i === sel}>
                  <button
                    type="button"
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={() => complete(c.name)}
                    onMouseEnter={() => setSel(i)}
                    className={`flex w-full cursor-pointer items-baseline gap-4 rounded-2xl px-4 py-2.5 text-left transition-colors ${i === sel ? 'bg-white/[0.09]' : ''}`}
                  >
                    <span className="w-[250px] shrink-0 truncate font-mono text-[14px] whitespace-nowrap text-fg max-sm:w-auto">
                      /{c.name} <span className="text-fg-3">{c.hint}</span>
                    </span>
                    <span className="truncate text-[14px] text-fg-2 max-sm:hidden">{c.description}</span>
                  </button>
                </li>
              ))}
            </ul>
          </GlassCard>
        </div>
      )}
      <form
        onSubmit={(e) => {
          e.preventDefault()
          send()
        }}
        data-glass-host=""
        className={`relative flex w-full items-center rounded-full border border-white/20 bg-[#1c1c1e]/80 ${hero ? 'h-[72px] pr-3 pl-7' : 'h-16 pr-2.5 pl-6'}`}
      >
        <GlassLayer material="clear" tint={hero ? 0.12 : FROSTED_BAR.tint} blur={hero ? 0 : FROSTED_BAR.blur} optics={CLEAR_ON_BLACK} swell={false} pull={false} />
        <label htmlFor="composer" className="sr-only">
          Ask LogPulse
        </label>
        <input
          id="composer"
          ref={input}
          value={value}
          onChange={(e) => {
            onChange(e.target.value)
            setSel(0)
          }}
          onKeyDown={onKey}
          placeholder={placeholder}
          autoComplete="off"
          spellCheck={false}
          className={`relative z-10 min-w-0 flex-1 bg-transparent text-fg outline-none placeholder:text-fg-3 ${hero ? 'text-[19px]' : 'text-[17px]'} ${value.startsWith('/') ? 'font-mono' : ''}`}
          style={{ outline: 'none' }}
        />
        <div className="relative z-10 ml-3 flex items-center">
          {running ? (
            <GlassButton
              type="button"
              material="tinted"
              onClick={onInterrupt}
              aria-label="Stop the agent"
              className={`!rounded-full !px-0 bg-white text-black ${hero ? '!size-12' : '!size-11'}`}
            >
              <Square className="!size-4 fill-current" />
            </GlassButton>
          ) : (
            <GlassButton
              type="submit"
              material="tinted"
              aria-label="Send"
              aria-disabled={!value.trim() || undefined}
              className={`!rounded-full !px-0 !opacity-100 bg-[#3291ff] text-white ${hero ? '!size-12' : '!size-11'}`}
            >
              <ArrowUp className={`!size-5 transition-opacity ${value.trim() ? '' : 'opacity-55'}`} strokeWidth={2.4} />
            </GlassButton>
          )}
        </div>
      </form>
    </div>
  )
})
