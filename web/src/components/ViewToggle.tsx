import { MessageCircle, Terminal } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { GlassTabs } from '@/components/liquid-glass'

export type View = 'chat' | 'terminal'

/**
 * Chat ⇄ terminal. Fixed top-right over both views, so it stays put while the other view
 * sweeps in under it (`data-sweep-keep`). The lens travels at once; once the view has
 * turned, the control is set afresh so the lens rests on the chosen side whatever the
 * page turn did to the glass mid-travel.
 */
export function ViewToggle({ view, onChange }: { view: View; onChange: (v: View, control: HTMLElement | null) => void }) {
  const ref = useRef<HTMLDivElement>(null)
  const [shown, setShown] = useState(view)
  const [settled, setSettled] = useState(0)
  useEffect(() => {
    setShown(view)
    // After the sweep (≈1.1 s) the glass engine has the page back: rest the lens.
    const t = setTimeout(() => setSettled((n) => n + 1), 1400)
    return () => clearTimeout(t)
  }, [view])
  return (
    <div ref={ref} data-sweep-keep="" className="fixed top-6 right-[30px] z-50 max-sm:right-6">
      <GlassTabs<View>
        key={settled}
        aria-label="View"
        size="lg"
        value={shown}
        onValueChange={(v) => {
          setShown(v)
          onChange(v, ref.current)
        }}
        highlightClassName="bg-[#3291ff]"
        className="[&_[role=radio]]:!text-white/80 [&_svg]:!size-[18px]"
        options={[
          { value: 'chat', label: '', icon: <MessageCircle strokeWidth={2.2} />, 'aria-label': 'Chat view' },
          { value: 'terminal', label: '', icon: <Terminal strokeWidth={2.4} />, 'aria-label': 'Terminal view' },
        ]}
      />
    </div>
  )
}
