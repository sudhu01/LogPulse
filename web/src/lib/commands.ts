import { api } from './api'
import type { DataResult, Dataset } from './types'

export interface CommandSpec {
  name: string
  args: string
  /** Short argument hint for tight spaces (palette, terminal help). */
  hint: string
  description: string
}

/** Slash commands: direct tool lookups, no agent run, no cost. */
export const COMMANDS: CommandSpec[] = [
  { name: 'overview', args: '[bgl|openstack]', hint: '[dataset]', description: 'Line counts, time range, services, levels, timeline' },
  { name: 'templates', args: '[dataset] [count|rarity|first_seen]', hint: '[dataset] [sort]', description: 'Top and newly appearing templates' },
  { name: 'anomalies', args: '[dataset] [detector]', hint: '[dataset] [detector]', description: 'Ranked anomalies from all detectors' },
  { name: 'evidence', args: '<anomaly-id>', hint: '<anomaly-id>', description: 'Evidence lines, drivers, metric around the window' },
  { name: 'findings', args: '[dataset]', hint: '[dataset]', description: 'Findings recorded by the agents' },
  { name: 'eval', args: '', hint: '', description: 'Detector precision, recall, F1 vs the FATAL baseline' },
  { name: 'use', args: '<bgl|openstack>', hint: '<dataset>', description: 'Switch the default dataset' },
  { name: 'help', args: '', hint: '', description: 'This list' },
  { name: 'clear', args: '', hint: '', description: 'Clear the conversation' },
]

const DATASETS: Dataset[] = ['bgl', 'openstack']
const SORTS = ['count', 'rarity', 'first_seen']
const DETECTORS = ['ensemble', 'robust_zscore', 'ewma', 'rare_template', 'iforest_window', 'markov_sequence']

export function isCommand(input: string): boolean {
  return input.trim().startsWith('/')
}

export function parse(input: string): { name: string; args: string[] } {
  const [head, ...rest] = input.trim().slice(1).split(/\s+/)
  return { name: (head ?? '').toLowerCase(), args: rest.filter(Boolean) }
}

/** Suggestions for the composer / prompt while a slash command is being typed. */
export function suggest(input: string): CommandSpec[] {
  if (!isCommand(input) || input.includes(' ')) return []
  const q = input.trim().slice(1).toLowerCase()
  return COMMANDS.filter((c) => c.name.startsWith(q))
}

export async function runCommand(input: string, fallback: Dataset): Promise<DataResult | 'clear'> {
  const { name, args } = parse(input)
  const ds = (args.find((a) => DATASETS.includes(a as Dataset)) as Dataset | undefined) ?? fallback
  switch (name) {
    case 'overview':
      return { kind: 'overview', data: await api.overview(ds) }
    case 'templates': {
      const sort = args.find((a) => SORTS.includes(a)) ?? 'count'
      return { kind: 'templates', data: await api.templates(ds, sort) }
    }
    case 'anomalies': {
      const detector = args.find((a) => DETECTORS.includes(a))
      return { kind: 'anomalies', data: await api.anomalies(ds, { detector }) }
    }
    case 'evidence': {
      const id = args.find((a) => /^A-/i.test(a))
      if (!id) throw new Error('Usage: /evidence <anomaly-id>, e.g. /evidence A-bgl-000004')
      return { kind: 'evidence', data: await api.evidence(id) }
    }
    case 'findings':
      return { kind: 'findings', data: await api.findings(args.length ? ds : undefined) }
    case 'eval':
      return { kind: 'eval', data: await api.eval() }
    case 'use':
      if (!args.some((a) => DATASETS.includes(a as Dataset))) throw new Error('Usage: /use bgl or /use openstack')
      return { kind: 'use', dataset: ds }
    case 'help':
      return { kind: 'help' }
    case 'clear':
      return 'clear'
    default:
      throw new Error(`Unknown command /${name}. Type /help for the list.`)
  }
}
