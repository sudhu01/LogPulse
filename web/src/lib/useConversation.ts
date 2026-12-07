import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from './api'
import { isCommand, runCommand } from './commands'
import type { AgentEvent, Dataset, Turn } from './types'

let seq = 0
const newId = () => `t${Date.now().toString(36)}${(seq++).toString(36)}`

/**
 * One conversation, shared by the chat view and the terminal view: switching views never
 * loses a turn or a running agent stream.
 */
export function useConversation() {
  const [turns, setTurns] = useState<Turn[]>([])
  const [dataset, setDataset] = useState<Dataset>('bgl')
  const [threadId, setThreadId] = useState<string | undefined>()
  const closers = useRef(new Map<string, () => void>())

  useEffect(() => () => closers.current.forEach((close) => close()), [])

  const patch = useCallback((id: string, fn: (t: Turn) => Turn) => {
    setTurns((all) => all.map((t) => (t.id === id ? fn(t) : t)))
  }, [])

  const running = turns.find((t) => t.kind === 'ask' && (t.status === 'pending' || t.status === 'streaming'))

  const submit = useCallback(
    async (raw: string) => {
      const input = raw.trim()
      if (!input) return
      const id = newId()

      if (isCommand(input)) {
        setTurns((all) => [...all, { id, input, kind: 'command', status: 'pending', startedAt: Date.now(), events: [], dataset }])
        try {
          const result = await runCommand(input, dataset)
          if (result === 'clear') {
            setTurns([])
            return
          }
          if (result.kind === 'use') setDataset(result.dataset)
          patch(id, (t) => ({ ...t, status: 'done', result }))
        } catch (err) {
          patch(id, (t) => ({ ...t, status: 'error', error: err instanceof Error ? err.message : String(err) }))
        }
        return
      }

      setTurns((all) => [...all, { id, input, kind: 'ask', status: 'pending', startedAt: Date.now(), events: [], dataset }])
      try {
        const { run_id, thread_id } = await api.ask(input, threadId)
        setThreadId(thread_id)
        patch(id, (t) => ({ ...t, runId: run_id, status: 'streaming' }))
        const close = api.stream(
          run_id,
          (ev: AgentEvent) =>
            patch(id, (t) => ({
              ...t,
              events: [...t.events, ev],
              status: ev.type === 'done' ? (ev.interrupted ? 'interrupted' : ev.is_error ? 'error' : 'done') : t.status,
            })),
          (err) => {
            closers.current.delete(id)
            if (err) patch(id, (t) => (t.status === 'streaming' ? { ...t, status: 'error', error: err } : t))
          },
        )
        closers.current.set(id, close)
      } catch (err) {
        patch(id, (t) => ({
          ...t,
          status: 'error',
          error: `The agent service didn't answer (${err instanceof Error ? err.message : String(err)}). Start it with \`uv run logpulse serve\`.`,
        }))
      }
    },
    [dataset, threadId, patch],
  )

  const interrupt = useCallback(() => {
    if (running?.runId) void api.interrupt(running.runId)
  }, [running])

  const reset = useCallback(() => {
    closers.current.forEach((close) => close())
    closers.current.clear()
    setTurns([])
    setThreadId(undefined)
  }, [])

  return { turns, dataset, setDataset, threadId, submit, interrupt, reset, running }
}

export type Conversation = ReturnType<typeof useConversation>

/** Folds an ask turn's events into what both views draw. */
export function digest(turn: Turn) {
  const steps: AgentEvent[] = []
  const findings: AgentEvent[] = []
  let text = ''
  let done: AgentEvent | undefined
  let error: string | undefined = turn.error
  for (const ev of turn.events) {
    if (ev.type === 'tool_call') steps.push(ev)
    else if (ev.type === 'finding_recorded') findings.push(ev)
    else if (ev.type === 'text' && ev.agent === 'orchestrator' && ev.text) text += (text ? '\n\n' : '') + ev.text
    else if (ev.type === 'done') done = ev
    else if (ev.type === 'error') error = ev.message
  }
  // The final result text wins when the orchestrator narrated along the way.
  if (done?.result && done.result.length >= text.length * 0.5) text = done.result
  const results = new Map<string, AgentEvent>()
  for (const ev of turn.events) if (ev.type === 'tool_result_summary' && ev.tool_use_id) results.set(ev.tool_use_id, ev)
  return { steps, findings, text, done, error, results }
}
