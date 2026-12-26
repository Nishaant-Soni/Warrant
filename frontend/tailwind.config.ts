import type { Config } from "tailwindcss";

// Colours are CSS variables with a light and a dark value (src/index.css). They hold plain
// hex, so opacity modifiers like `bg-accent/10` don't work: use the `-soft` tints instead.
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        page: "var(--page)",
        surface: "var(--surface)",
        hover: "var(--hover)",
        line: "var(--line)",
        control: "var(--control)",
        ink: "var(--ink)",
        muted: "var(--muted)",
        accent: { DEFAULT: "var(--accent)", soft: "var(--accent-soft)", on: "var(--accent-on)" },
        success: { DEFAULT: "var(--success)", soft: "var(--success-soft)" },
        warning: { DEFAULT: "var(--warning)", soft: "var(--warning-soft)" },
        danger: { DEFAULT: "var(--danger)", soft: "var(--danger-soft)" },
      },
      fontFamily: {
        sans: ['"Source Sans 3"', "system-ui", "sans-serif"],
        serif: ['"Source Serif 4"', "Georgia", "serif"],
      },
    },
  },
  plugins: [],
} satisfies Config;
