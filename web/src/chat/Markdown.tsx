import { Fragment, type ReactNode } from 'react'
import { useActions } from '@/lib/actions'

// IDs the agent cites: anomaly A-bgl-000112 / A-openstack-000003, finding F-0007.
const ID_RE = /\b(A-(?:bgl|openstack)-\d{6}|F-\d{4})\b/g

function Inline({ text }: { text: string }) {
  const { run } = useActions()
  const out: ReactNode[] = []
  // **bold**, `code`, then IDs inside plain runs.
  const tokens = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g)
  tokens.forEach((tok, i) => {
    if (!tok) return
    if (tok.startsWith('**') && tok.endsWith('**')) {
      out.push(
        <strong key={i} className="font-semibold text-white">
          <Inline text={tok.slice(2, -2)} />
        </strong>,
      )
      return
    }
    if (tok.startsWith('`') && tok.endsWith('`')) {
      out.push(
        <code key={i} className="rounded-md bg-white/[0.08] px-1.5 py-0.5 font-mono text-[0.86em] text-fg">
          {tok.slice(1, -1)}
        </code>,
      )
      return
    }
    const parts = tok.split(ID_RE)
    parts.forEach((p, j) => {
      if (j % 2 === 1) {
        const cmd = p.startsWith('A-') ? `/evidence ${p}` : '/findings'
        out.push(
          <button
            key={`${i}-${j}`}
            type="button"
            onClick={() => run(cmd)}
            className="cursor-pointer rounded-full bg-white/[0.07] px-2 py-px font-mono text-[0.84em] text-fg ring-1 ring-white/15 transition-colors ring-inset hover:bg-[#3291ff]/25 hover:ring-[#3291ff]/50"
          >
            {p}
          </button>,
        )
      } else if (p) out.push(<Fragment key={`${i}-${j}`}>{p}</Fragment>)
    })
  })
  return <>{out}</>
}

/** Enough Markdown for agent answers: headings, lists, tables, bold, code, cited IDs. */
export function Markdown({ text }: { text: string }) {
  const blocks: ReactNode[] = []
  const lines = text.replace(/\r/g, '').split('\n')
  let i = 0
  let key = 0
  while (i < lines.length) {
    const line = lines[i]
    if (!line.trim()) {
      i++
      continue
    }
    const h = /^(#{1,4})\s+(.*)$/.exec(line)
    if (h) {
      blocks.push(
        <h4 key={key++} className="mt-2 text-[16px] font-semibold tracking-[-0.01em] text-white">
          <Inline text={h[2]} />
        </h4>,
      )
      i++
      continue
    }
    if (/^\s*\|.*\|\s*$/.test(line) && i + 1 < lines.length && /^\s*\|?[\s:-]+\|/.test(lines[i + 1])) {
      const row = (l: string) => l.trim().replace(/^\||\|$/g, '').split('|').map((c) => c.trim())
      const head = row(line)
      i += 2
      const body: string[][] = []
      while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) body.push(row(lines[i++]))
      blocks.push(
        <div key={key++} className="overflow-x-auto">
          <table className="w-full border-collapse text-[14px]">
            <thead>
              <tr>
                {head.map((c, j) => (
                  <th key={j} className="pr-4 pb-2 text-left text-[12px] font-medium text-fg-3">
                    <Inline text={c} />
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {body.map((r, k) => (
                <tr key={k}>
                  {r.map((c, j) => (
                    <td key={j} className="border-t border-rule py-2 pr-4 align-top text-fg tabular">
                      <Inline text={c} />
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>,
      )
      continue
    }
    if (/^\s*([-*•]|\d+[.)])\s+/.test(line)) {
      const ordered = /^\s*\d/.test(line)
      const items: string[] = []
      while (i < lines.length && /^\s*([-*•]|\d+[.)])\s+/.test(lines[i])) items.push(lines[i++].replace(/^\s*([-*•]|\d+[.)])\s+/, ''))
      const List = ordered ? 'ol' : 'ul'
      blocks.push(
        <List key={key++} className={`grid gap-1.5 pl-5 ${ordered ? 'list-decimal' : 'list-disc'} marker:text-fg-3`}>
          {items.map((it, j) => (
            <li key={j} className="pl-1">
              <Inline text={it} />
            </li>
          ))}
        </List>,
      )
      continue
    }
    const para: string[] = []
    while (i < lines.length && lines[i].trim() && !/^(#{1,4}\s|\s*([-*•]|\d+[.)])\s|\s*\|)/.test(lines[i])) para.push(lines[i++])
    blocks.push(
      <p key={key++}>
        <Inline text={para.join(' ')} />
      </p>,
    )
  }
  return <div className="grid max-w-[66ch] gap-4 text-[18px] leading-[1.6] tracking-[-0.005em] text-fg">{blocks}</div>
}
