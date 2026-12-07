import { createContext, useContext } from 'react'
import type { Dataset } from './types'

export interface Actions {
  /** Runs a command or question now. */
  run: (input: string) => void
  /** Puts text in the composer / prompt for the presenter to edit, without sending. */
  prefill: (input: string) => void
  dataset: Dataset
}

export const ActionsContext = createContext<Actions>({ run: () => {}, prefill: () => {}, dataset: 'bgl' })

export const useActions = () => useContext(ActionsContext)
