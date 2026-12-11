import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// In development (npm run dev) the dashboard runs on :5173 and forwards API
// calls to the FastAPI backend on :8000, so the browser sees one origin.
// In Docker, nginx does the same forwarding (see nginx.conf).
export default defineConfig({
  plugins: [react()],
  build: { chunkSizeWarningLimit: 1200 },
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://localhost:8000',
      '/health': 'http://localhost:8000',
    },
  },
})
