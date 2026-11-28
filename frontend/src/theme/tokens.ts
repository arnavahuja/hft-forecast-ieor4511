/**
 * Design tokens: the only place color values live.
 *
 * Rule: no purple, violet, indigo, magenta or lavender anywhere (including chart palettes,
 * focus rings, gradients and library defaults).
 *
 * Tailwind reads these through the CSS variables that `index.css` defines, so a component
 * written in `bg-surface` / `text-primary` follows the theme without knowing it exists.
 * Anything that cannot go through a class -- the ECharts theme, a canvas -- imports
 * `tokens` or `lightTokens` and picks by `useThemeStore`.
 */
export interface Tokens {
  bg: { base: string; surface: string; elevated: string }
  border: string
  text: { primary: string; secondary: string; muted: string }
  accent: string
  accentStrong: string
  positive: string
  negative: string
  warning: string
  info: string
  fill: { negativeBand: string; accentSoft: string; accentMedium: string }
}

export const tokens: Tokens = {
  bg: { base: '#0A0A0A', surface: '#121212', elevated: '#1A1A1A' },
  border: '#262626',
  text: { primary: '#EDEDED', secondary: '#A3A3A3', muted: '#6B6B6B' },
  accent: '#14B8A6',
  accentStrong: '#0D9488',
  positive: '#22C55E',
  negative: '#EF4444',
  warning: '#F59E0B',
  info: '#38BDF8',
  fill: {
    negativeBand: 'rgba(239,68,68,0.10)',
    accentSoft: 'rgba(20,184,166,0.12)',
    accentMedium: 'rgba(20,184,166,0.2)',
  },
}

/** Chart series palette, in order. */
export const seriesPalette = [
  '#14B8A6',
  '#F59E0B',
  '#38BDF8',
  '#F97316',
  '#84CC16',
  '#EF4444',
  '#EAB308',
  '#06B6D4',
  '#E5E5E5',
  '#10B981',
] as const

/** Benchmark series are always this gray, dashed. */
export const benchmarkColor = '#8A8A8A'

/** Diverging scale for heatmaps (negative -> neutral -> positive), no purple. */
export const divergingScale = ['#EF4444', '#7F1D1D', '#1A1A1A', '#134E4A', '#14B8A6'] as const

export type SeriesColor = (typeof seriesPalette)[number]

/** The same shape, for the light theme. Darker ink and accents: teal #14B8A6 on white is
 * only 2.3:1, which fails on text, so the light accent is two steps down. */
export const lightTokens: Tokens = {
  bg: { base: '#FFFFFF', surface: '#F7F8F9', elevated: '#ECEEF0' },
  border: '#D5DADE',
  text: { primary: '#14181B', secondary: '#4A5258', muted: '#767E85' },
  accent: '#0D9488',
  accentStrong: '#0F766E',
  positive: '#15803D',
  negative: '#DC2626',
  warning: '#B45309',
  info: '#0369A1',
  fill: {
    negativeBand: 'rgba(220,38,38,0.08)',
    accentSoft: 'rgba(13,148,136,0.10)',
    accentMedium: 'rgba(13,148,136,0.18)',
  },
}

/** A diverging scale for the light theme: the dark one's midpoint is near-black. */
export const lightDivergingScale = ['#DC2626', '#FCA5A5', '#ECEEF0', '#5EEAD4', '#0D9488'] as const

/** The token set for a resolved theme: what a canvas has to ask for by hand. */
export function palette(theme: 'dark' | 'light'): Tokens {
  return theme === 'light' ? lightTokens : tokens
}
