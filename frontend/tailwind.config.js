/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        cyber: {
          bg:      '#0a0e1a',
          card:    '#111827',
          surface: '#1e293b',
          border:  '#1e3a5f',
          cyan:    '#06b6d4',
          pink:    '#ec4899',
          green:   '#10b981',
          red:     '#ef4444',
          amber:   '#f59e0b',
        },
      },
      fontFamily: {
        sans: ['Inter', 'Segoe UI', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'Fira Code', 'monospace'],
      },
      animation: {
        'pulse-slow': 'pulse 3s cubic-bezier(0.4, 0, 0.6, 1) infinite',
        'spin-slow':  'spin 8s linear infinite',
      },
      boxShadow: {
        'glow-cyan': '0 0 15px rgba(6,182,212,0.35), 0 0 40px rgba(6,182,212,0.10)',
        'glow-pink': '0 0 15px rgba(236,72,153,0.35), 0 0 40px rgba(236,72,153,0.10)',
      },
    },
  },
  plugins: [],
}
