---
version: 1
slug: "web-src-app-tsx"
primary_target: "web/src/App.tsx"
related_targets: []
---

## Scope and mode
LogPulse dashboard (D1.9), `web/`. Operate mode with demo pressure: a presenter types, checkpoint judges read from a projector.

## Task
Ask questions of the logs and see the evidence behind each answer. Slash commands (/overview, /templates, /anomalies, /evidence, /findings, /eval, /help, /clear) call the tools directly at zero cost; free text runs the agent (orchestrator → explorer → verifier) over SSE, showing tool steps, findings and the cost.

## Direction (user-pinned)
Chat view: Apple-style liquid glass on flat #000, minimalist. Terminal view: an original macOS-style terminal window. A toggle sweeps the other view in from the right (Liquid Glass UI `sweepPage({from:'right'})`).

## Approved comps (2026-12-07)
- Chat: `.impeccable/mocks/chat-a-column.png` (conversation), with `.impeccable/mocks/chat-c-empty-hero.png` as the empty state.
- Terminal: `.impeccable/mocks/tui-a-window.png` (window), with the ASCII banner and help from `.impeccable/mocks/tui-c-help-fullscreen.png` on first open.
Not chosen: chat-b-evidence-rail, tui-b-tabs-split.

## Design system read from the comps
- Corners: full pills for every control (top bar, composer, chips, toggle); 28px radius for content cards; terminal window 10px.
- Lines: glass rims only, a 1px hairline in white at 8–10% for table rules. No other borders.
- Elevation: glass only floats (top bar, composer); cards sit flat in the flow. Terminal window has one soft OS shadow.
- Type: SF Pro–like grotesk (Geist Variable) for UI, ramp of 13/15/17/20 and a 72px empty-state headline; monospace (Geist Mono) only for agent steps, IDs, cost, and the whole terminal. Terminal text 15px for projector.
- Colour: white/grey on black; one accent #3291FF (selected segment, send, links); green #30D158 verified and prompt; terminal ANSI: green prompt, cyan data, red FATAL, yellow WARN.

## Inventory
| Element | Medium |
|---|---|
| Floating top bar (wordmark, dataset tabs, view toggle) | GlassCard rounded-full live + GlassTabs ×2 |
| Composer pill 64px + round send | GlassLayer host + GlassButton tinted blue |
| User message capsule | small GlassCard pill |
| Agent step trail | mono text, lucide icons |
| Inline anomaly table, templates, eval | GlassCard + semantic table |
| Timeline, metric window | authored SVG line charts |
| Driver bars | authored SVG/HTML bars |
| Finding chip | glass pill + status dot |
| Empty-state headline, stats line, suggestion chips, stat tiles | HTML; chips are GlassButtons |
| Terminal window chrome + traffic lights | HTML/CSS + SVG |
| Terminal output (box tables, block sparklines, bars) | text rendered in mono |
| View sweep | sweepPage from right; fallback: View Transition clip-path sweep |
No raster assets needed: every comp region is UI, type or chart.

## Open
Findings list is empty until an agent run records one; the empty state says so.
