import { createContext, useContext } from 'react'

export interface ModeState {
  teacher: boolean
  presenting: boolean
  scaffold: boolean
  notes: boolean
  setPresenting: (v: boolean) => void
  setScaffold: (v: boolean) => void
  setNotes: (v: boolean) => void
}

export const ModeContext = createContext<ModeState>({
  teacher: false,
  presenting: false,
  scaffold: true,
  notes: true,
  setPresenting: () => undefined,
  setScaffold: () => undefined,
  setNotes: () => undefined,
})

export const useMode = () => useContext(ModeContext)
