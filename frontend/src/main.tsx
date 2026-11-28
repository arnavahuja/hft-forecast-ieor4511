import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import * as echarts from 'echarts'
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { RouterProvider } from 'react-router-dom'
import { ApiError } from '@/api/client'
import { router } from '@/router'
import { applyStoredTheme } from '@/store/theme'
import {
  ECHARTS_LIGHT_THEME_NAME,
  ECHARTS_THEME_NAME,
  echartsLightTheme,
  echartsTheme,
} from '@/theme/echartsTheme'
import './index.css'

echarts.registerTheme(ECHARTS_THEME_NAME, echartsTheme)
echarts.registerTheme(ECHARTS_LIGHT_THEME_NAME, echartsLightTheme)

// before the first paint: the store rehydrates after React renders, and a frame of the
// wrong theme is the one thing a theme toggle must not do
applyStoredTheme()

const MAX_RETRIES = 2

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      refetchOnWindowFocus: false,
      retry: (count, error) =>
        !(error instanceof ApiError && error.status < 500) && count < MAX_RETRIES,
    },
  },
})

const root = document.getElementById('root')
if (!root) throw new Error('Root element missing')

createRoot(root).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <RouterProvider router={router} />
    </QueryClientProvider>
  </StrictMode>,
)
