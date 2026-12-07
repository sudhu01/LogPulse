import { flushSync } from 'react-dom'
import { sweepFrom, sweepPage } from '@/components/liquid-glass/glass-sweep'

/** A toggle is a quick turn: the page barely leans before the wave crosses from the right. */
const QUICK_TURN = {
  gather: 160,
  hold: 0.6,
  strike: 1.1,
  snap: 260,
  beat: 0,
  release: 520,
  run: 1100,
  ripple: 0,
  dusk: 0.06,
}

const reducedMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches

/**
 * Swaps the view behind a band that sweeps from the right edge to the left.
 * 1. Liquid Glass UI's wave (WebGL2 + View Transitions).
 * 2. Otherwise a View Transition that uncovers the new view from the right.
 * 3. Otherwise (or with reduced motion) an instant swap.
 */
export function sweepView(control: HTMLElement | null, change: () => void) {
  const apply = () => flushSync(change)
  if (reducedMotion()) return apply()

  if (control) {
    const played = sweepPage({
      ...sweepFrom(control, 'right'),
      tune: QUICK_TURN,
      work: Promise.resolve(),
      change: apply,
    })
    if (played) return
  }

  const doc = document as Document & { startViewTransition?: (cb: () => void) => { finished: Promise<void> } }
  if (!doc.startViewTransition) return apply()
  const root = document.documentElement
  root.dataset.viewSweep = ''
  const t = doc.startViewTransition(apply)
  void t.finished.finally(() => delete root.dataset.viewSweep)
}
