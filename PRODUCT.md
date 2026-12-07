# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

React 19 + TypeScript + Vite + Tailwind v4 in `web/`, proxying to the FastAPI agent service (`logpulse serve`, `src/logpulse/api/app.py`). Replaces the Streamlit dashboard named in docs/PLAN.md D1.9 (Streamlit stays in pyproject, unused). Glass components come from Liquid Glass UI (https://liquidglass.onemorethink.dev/, copy-in shadcn registry) wherever one fits. User decision, 2026-12-07.

## Users

Primary: hackathon checkpoint judges watching a live demo. A presenter types questions on a shared or projected screen and the judges read the answers from a distance. Secondary: SRE / on-call engineers who would use the same surface on a laptop to ask questions of historical logs.

## Product Purpose

LogPulse is predictive incident intelligence over historical logs. It ingests Loghub BGL (4.75M lines, supercomputer) and OpenStack (207k lines, cloud) logs, parses them into Drain3 templates, computes window metrics, runs six detectors (robust z-score, EWMA, rare template, IsolationForest + SHAP, Markov sequence, ensemble), and lets Claude agents (orchestrator, explorer, verifier) investigate through MCP tools and record findings with cited evidence. Day 1 checkpoint question: "Show us how you explored the logs, what key patterns you found, and what early signals indicate risk." Success for the dashboard is a live run that answers that question on screen: a typed question, streamed agent steps, verified findings with evidence.

## Positioning

Every claim is backed by evidence an agent can't invent: anomaly IDs (`A-bgl-000112`), log IDs, SHAP attributions, and a verifier agent that rejects findings whose citations don't match the store. The interface should make that chain (question → tool calls → evidence → verified finding) visible.

## Operating Context

- The FastAPI service exposes `POST /ask {thread_id?, prompt}` → `{run_id, thread_id}`, `GET /runs/{id}/events` (SSE), `POST /runs/{id}/interrupt`, `/threads`. Event types: `run_started`, `text`, `tool_call`, `tool_result_summary`, `finding_recorded`, `error`, `done` (carries `total_cost_usd`, `num_turns`, `session_id`). Events carry `agent` (orchestrator / explorer / verifier).
- Tool functions in `logpulse.tools` (dataset_overview, query_logs, get_templates, get_metrics, list_anomalies, get_evidence, explain_anomaly, get_subgraph, verify_finding) can be called directly without an agent run, at zero model cost.
- Agent runs cost real money; cost per answer is shown.
- Real data is on disk: profiles, templates, 4,211 BGL anomalies, eval report (`artifacts/reports/`).

## Capabilities and Constraints

- Chat-first, no page navigation. Data views (overview, templates, anomalies, evidence + SHAP, findings, evaluation) render inline in the conversation as rich results. Slash commands pull them up directly from the tools without spending agent budget; free text goes to the agent.
- Two views over the same conversation: a chat view (default) and a terminal (TUI) view, switched by a toggle with a right-to-left sweep transition.
- Labels are never shown outside the evaluation view; tools never return them.
- Day 2/3 will add incidents, predictions and recommendations; the inline-result model must take new result kinds.

## Brand Commitments

User-pinned, binding:
- Chat view: liquid glass on a plain black background, minimalist.
- Terminal view: close to the macOS Terminal app.
- Toggle between them with a smooth sweep from right to left.
- Liquid Glass UI components wherever applicable.

## Evidence on Hand

Real dataset statistics, anomalies, templates, SHAP attributions, eval metrics in `data/processed/` and `artifacts/reports/`, reachable through the tools. No customers, testimonials or production deployments exist; don't invent any.

## Product Principles

1. Evidence first: every answer shows what it is built on, with IDs a judge can click.
2. Show the agent working: tool calls and subagent hand-offs are visible, not hidden behind a spinner.
3. Free where possible: direct tool lookups never cost a model call; agent runs show their cost.
4. Legible at a distance: the demo is projected.
