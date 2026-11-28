/** The CSS variable names Tailwind reads, and the token values behind them.
 *
 * Tailwind resolves colors at build time, so a runtime theme has to go through variables:
 * the config emits `rgb(var(--c-surface) / <alpha-value>)`, which keeps the `/30` opacity
 * modifiers working, and the variable holds a bare `R G B` triple for that reason.
 */
export const COLOR_VARS = [
  'canvas',
  'surface',
  'elevated',
  'border',
  'primary',
  'secondary',
  'muted',
  'accent',
  'accent-strong',
  'positive',
  'negative',
  'warning',
  'info',
] as const

export type ColorVar = (typeof COLOR_VARS)[number]

/** `rgb(var(--c-x) / <alpha-value>)` for every name, which is what the Tailwind config wants. */
export const colorPalette = Object.fromEntries(
  COLOR_VARS.map((name) => [name, `rgb(var(--c-${name}) / <alpha-value>)`]),
) as Record<ColorVar, string>
