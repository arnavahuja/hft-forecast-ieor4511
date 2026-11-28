import type { Config } from 'tailwindcss'
import { colorPalette } from './src/theme/vars'

// Tailwind's default palette includes purple/violet/indigo/fuchsia; we replace the whole
// color palette with design tokens so those classes do not exist at all. The values are CSS
// variables rather than literals so that light mode is a `data-theme` attribute on <html>
// and not a second set of classes on every component; `index.css` defines both sets.
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    colors: {
      transparent: 'transparent',
      current: 'currentColor',
      ...colorPalette,
    },
    extend: {
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'SFMono-Regular', 'monospace'],
      },
      fontSize: { '2xs': ['0.6875rem', '1rem'] },
    },
  },
  plugins: [],
} satisfies Config
