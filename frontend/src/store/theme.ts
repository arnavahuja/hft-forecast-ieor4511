import { useEffect, useState } from 'react'
import { create } from 'zustand'
import { persist } from 'zustand/middleware'

export type ThemeChoice = 'dark' | 'light' | 'system'

/** The theme actually in force: 'system' resolved against the OS setting. */
export type Theme = 'dark' | 'light'

const QUERY = '(prefers-color-scheme: light)'

function systemTheme(): Theme {
  return typeof window !== 'undefined' && window.matchMedia(QUERY).matches ? 'light' : 'dark'
}

export function resolve(choice: ThemeChoice): Theme {
  return choice === 'system' ? systemTheme() : choice
}

/** Put the theme on <html>, which is what the CSS variables in index.css key off. */
function apply(choice: ThemeChoice): void {
  if (typeof document === 'undefined') return
  document.documentElement.dataset.theme = resolve(choice)
}

interface ThemeState {
  choice: ThemeChoice
  setChoice: (choice: ThemeChoice) => void
}

/** The chosen theme (persisted in the browser). */
export const useThemeStore = create<ThemeState>()(
  persist(
    (set) => ({
      choice: 'dark',
      setChoice: (choice) => {
        apply(choice)
        set({ choice })
      },
    }),
    {
      name: 'backbone-theme',
      version: 1,
      // the attribute is written before React renders (see main.tsx) and again here,
      // because rehydration happens after that first write
      onRehydrateStorage: () => (state) => apply(state?.choice ?? 'dark'),
    },
  ),
)

/** The resolved theme, re-read when the OS setting changes under 'system'. */
export function useTheme(): Theme {
  const choice = useThemeStore((s) => s.choice)
  return useSystemAware(choice)
}

function useSystemAware(choice: ThemeChoice): Theme {
  const [theme, setTheme] = useState<Theme>(() => resolve(choice))
  useEffect(() => {
    setTheme(resolve(choice))
    if (choice !== 'system') return
    const media = window.matchMedia(QUERY)
    const onChange = () => {
      setTheme(resolve('system'))
      apply('system')
    }
    media.addEventListener('change', onChange)
    return () => media.removeEventListener('change', onChange)
  }, [choice])
  return theme
}

/** Called once at startup, before the first paint, to avoid a flash of the wrong theme. */
export function applyStoredTheme(): void {
  try {
    const raw = localStorage.getItem('backbone-theme')
    const choice = raw ? (JSON.parse(raw) as { state?: { choice?: ThemeChoice } }) : null
    apply(choice?.state?.choice ?? 'dark')
  } catch {
    apply('dark')
  }
}
