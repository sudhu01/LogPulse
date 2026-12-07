# LogPulse architecture

Predictive incident intelligence over historical logs. This document is the system design. The day-wise build plan is in [PLAN.md](PLAN.md).

## 1. Design principles

1. **Models scan, the LLM reasons.** Deterministic code and trained models process every log line. The LLM agents never read raw logs in bulk. They call tools that return aggregates, rankings and a handful of evidence lines.
2. **Everything goes through one set of MCP tools.** Every capability (query, detect, explain, graph, findings) is an MCP tool, written once as plain Python and exposed through thin adapters. The agent driver is the Claude Agent SDK from Day 1, behind our own runner module, so a distilled open-weights model could replace it later without touching the tools.
3. **Every claim has evidence.** Detectors write evidence objects with stable IDs. Agents may only claim what they can cite. A Verifier agent rejects findings whose citations don't hold up.
4. **Labels stay out of the tool layer.** Ground-truth labels (BGL alert tags, OpenStack anomalous instances) are used only by the evaluation module. No MCP tool returns them, so the agents can't cheat.
5. **Stable interfaces, swappable internals.** A detector is a class with `fit / score / explain`. The Markov sequence model on Day 1 is replaced by DeepLog on Day 2 behind the same interface and the same tool.
6. **Log everything the agents do.** Every tool call and finding is written to a trajectory log. Those logs become the SFT and RL dataset if we train our own agent model later.

## 2. High-level design

```mermaid
flowchart TB
  %% ---------- Presentation ----------
  subgraph WEB["Web UI · React 19 + Vite + Tailwind (web/)"]
    direction LR
    CHAT["Chat view ⇄ Terminal (TUI) view<br/>results render inline"]
    SLASH["/slash commands<br/>data views · $0"]
    FREE["Free text<br/>agent run · cost shown"]
  end

  CLI["CLI<br/>logpulse ask / investigate"]

  %% ---------- Service ----------
  subgraph API["Agent service · FastAPI (logpulse serve)"]
    direction LR
    DATA["/data/*<br/>overview · templates · anomalies ·<br/>evidence · metrics · findings · eval"]
    ASK["POST /ask · GET /runs/{id}/events (SSE)<br/>POST /runs/{id}/interrupt · /threads<br/>thread → session_id"]
  end

  %% ---------- Agents ----------
  subgraph RUN["Runner · Claude Agent SDK (ClaudeSDKClient)"]
    ORCH["Orchestrator"]
    EXPL["Explorer (D1)"]
    CORR["Correlator (D2)"]
    PRED["Predictor (D2)"]
    ADV["Advisor (D3)"]
    VER["Verifier<br/>rejects findings with bad citations"]
    GUARD["Locked down: built-in tools disallowed · setting_sources=[]<br/>max_turns 20 · max_budget_usd 1.50 · resume per thread"]
  end

  %% ---------- Tools ----------
  subgraph TOOLS["logpulse.tools · plain functions + guardrails"]
    T1["dataset_overview · query_logs · get_templates · get_metrics"]
    T2["list_anomalies · get_evidence · explain_anomaly · get_subgraph"]
    T3["record_finding · verify_finding"]
    T4["D2: correlate · predict_failure<br/>D3: recommend_actions"]
    TG["limit 20 / cap 100 · truncated messages · ≤200 points · never returns labels"]
  end

  SDKMCP["In-process SDK MCP server<br/>mcp__logpulse__*"]
  STDIO["stdio MCP server (.mcp.json)<br/>Claude Code during development"]

  %% ---------- Stores ----------
  subgraph STORES["Stores · data/processed"]
    direction LR
    EV[("events + templates<br/>Parquet + DuckDB")]
    MET[("window metrics ·<br/>sessions · matrices")]
    ANOM[("evidence store<br/>anomalies + SHAP")]
    KG[("knowledge graph<br/>rack › midplane › node ·<br/>services · instances · templates")]
    FIND[("findings +<br/>trajectories → SFT/RL later")]
  end

  %% ---------- Pipeline ----------
  subgraph PIPE["Batch pipeline · no LLM (logpulse pipeline)"]
    ING["Adapters<br/>BGL · OpenStack"]
    PARSE["Masking + Drain3 in Rust<br/>logpulse_parse_rs · Python fallback"]
    FEAT["Windows · sessions · matrices"]
    DET["Detectors: robust z-score · EWMA · rare template ·<br/>IsolationForest + SHAP · Markov sequence · ensemble ranker<br/>D2: DeepLog · failure predictor"]
    GB["Graph builder"]
  end

  EVAL["eval<br/>only reader of labels<br/>P/R/F1 vs FATAL baseline"]
  RAW[/"BGL.log · infra · 4.75M lines<br/>OpenStack nova-* · app · 208k lines"/]

  %% ---------- Flows ----------
  SLASH -- "Vite proxy /api/*" --> DATA
  FREE -- "Vite proxy /api/*" --> ASK
  ASK -. "SSE: run_started · text · tool_call ·<br/>tool_result_summary · finding_recorded · done" .-> CHAT

  ASK -- "background run" --> ORCH
  CLI --> ORCH
  ORCH --> EXPL & CORR & PRED & ADV
  EXPL & CORR & PRED & ADV --> VER

  RUN <--> SDKMCP
  SDKMCP --> TOOLS
  STDIO --> TOOLS
  DATA -- "direct call" --> TOOLS

  TOOLS --> EV & MET & ANOM & KG
  T3 <--> FIND

  RAW --> ING --> PARSE --> EV
  EV --> FEAT --> MET
  MET --> DET --> ANOM
  EV --> GB
  ANOM --> GB --> KG
  ANOM -.-> EVAL
```

Slash commands in the web UI call `/data/*`, which runs the tool functions directly at no model cost. Free text goes to `/ask`, which starts a Claude Agent SDK run that reaches the same tools through the in-process MCP server. Dotted lines are the event stream back to the UI and the label-only path into `eval`. D2/D3 items are planned, not built yet.

## 3. Datasets

| | BGL | OpenStack |
|---|---|---|
| Role | Infrastructure (BlueGene/L supercomputer, LLNL) | Application (nova-api, nova-compute, nova-scheduler on CloudLab) |
| Files | `bgl/BGL.log` | `openstack_normal1.log`, `openstack_normal2.log`, `openstack_abnormal.log`, `anomaly_labels.txt` |
| Lines | 4,747,963 | 207,820 (52,312 + 137,074 normal, 18,434 abnormal) |
| Time span | 2005-06-03 to 2006-01-04 | 2017-05-14 (abnormal, ~2.3 h), 2017-05-16/17 (normal) |
| Labels | Per line: column 1 is `-` for non-alert, otherwise an alert category. 348,460 alert lines (7.3%) | Per instance: 4 of the 198 VM instances in the abnormal file had injected faults |
| Entities | Location codes `R02-M1-N0-C:J12-U11` (rack, midplane, node card, card, unit), component (KERNEL, APP, MMCS, ...), level | Service (file prefix), pid, `req-` request IDs, `[instance: uuid]`, HTTP status, latency |
| Performance signals | None | `time: 0.2477` (API latency), `status:`, `len:` on nova-api lines |
| Alert categories (top) | KERNDTLB 152,734 · KERNSTOR 63,491 · APPSEV 49,651 · KERNMNTF 31,531 · KERNTERM 23,338 | n/a |

**Facts from profiling that shape the design**

- **Severity is not a label.** BGL has 855,195 `FATAL`-level lines, and 506,797 of them are *not* alerts. A "count the FATALs" baseline would be badly wrong. This is the "normal spike vs real anomaly" problem in concrete form, and it's a good Day 1 checkpoint finding.
- **BGL alerts come in bursts.** 225,153 of the 348,460 alerts are in June 2005. The rest are spread across later months. Train/test splits must be chronological, and metrics must be reported per period, or June will dominate.
- **OpenStack anomalies live at instance level.** Detection there is about workflow sequences per VM instance (sessions), not time windows. Only 4 positives exist, so treat OpenStack as a case study ("do the 4 injected instances rank at the top?") rather than a statistical benchmark.
- **OpenStack has the cross-service structure.** A request ID shows up in nova-api and then in nova-compute. That gives real `calls` edges for the graph.
- **No CPU or memory metrics.** We use performance signals derived from logs (latency, rates). Any synthetic metrics added for the demo must be labelled synthetic.

## 4. Data model

### 4.1 `events` (Parquet, one row per log line, queried with DuckDB)

| Column | Type | BGL | OpenStack |
|---|---|---|---|
| `event_id` | int64 | global, sequential per dataset | same |
| `dataset` | str | `bgl` | `openstack` |
| `split` | str | `train` / `test` (chronological) | `normal` / `abnormal` (from filename) |
| `ts` | timestamp (UTC, µs) | col 5 `2005-06-03-15.42.50.363779` | cols 2–3 |
| `service` | str | component (KERNEL, APP, MMCS, ...) | `nova-api`, `nova-compute`, `nova-scheduler` |
| `host` | str | full location code | `service:pid` |
| `rack`, `midplane`, `nodecard` | str | parsed from location | null |
| `level` | str | col 9 | col 5 |
| `logger` | str | col 7 (RAS) | e.g. `nova.compute.manager` |
| `message` | str | free text | free text |
| `template_id` | int32 | Drain3 cluster | Drain3 cluster |
| `params` | list[str] | Drain3 variables | Drain3 variables |
| `request_id` | str | null | `req-...` |
| `instance_id` | str | null | `[instance: ...]` |
| `http_status`, `latency_s` | int, float | null | from nova-api lines |
| `label` | str | alert category or null | `anomalous_instance` or null |

`label` is written to a **separate** `labels.parquet` keyed by `event_id`, not into `events`. Only `logpulse.eval` reads it.

### 4.2 Derived tables

- `templates(template_id, dataset, template, count, first_seen, last_seen, services[])`
- `window_metrics(dataset, window_start, window_size, scope_type, scope_id, n_events, n_error, error_rate, n_unique_templates, n_new_templates, latency_p50, latency_p95, template_counts map)`. `scope_type` is `global`, `service`, `rack` or `host`.
- `sessions(dataset, session_id, kind, start, end, template_seq list[int])`. OpenStack: one per `instance_id`. BGL: per-node sequences cut into fixed windows.

### 4.3 Evidence object (anomaly)

```json
{
  "anomaly_id": "A-bgl-000112",
  "dataset": "bgl",
  "detector": "iforest_window",
  "detector_version": "0.1.0",
  "scope": {"type": "rack", "id": "R23"},
  "window": {"start": "2005-06-04T00:20:00Z", "end": "2005-06-04T00:25:00Z"},
  "score": 0.81,
  "threshold": 0.62,
  "signal": "template_mix",
  "summary": "Template E142 (ciod: failed to read message prefix) at 37x baseline",
  "attributions": [
    {"feature": "tpl:E142", "value": 412, "baseline": 11, "shap": 0.34},
    {"feature": "error_rate", "value": 0.61, "baseline": 0.04, "shap": 0.12}
  ],
  "log_ids": [88213, 88214, 88290],
  "metric_refs": ["bgl/rack/R23/2005-06-04T00:20/5m"],
  "created_at": "..."
}
```

### 4.4 Finding (written by agents)

```json
{
  "finding_id": "F-0007",
  "agent": "explorer",
  "title": "Control-stream failures across 4 racks at 00:24",
  "claim": "...",
  "severity": "high",
  "anomaly_ids": ["A-bgl-000112", "A-bgl-000118"],
  "log_ids": [88213, 88290],
  "status": "proposed | verified | rejected",
  "verifier_notes": "..."
}
```

## 5. Pipeline components

```mermaid
flowchart LR
  A["raw line"] --> B["adapter.parse_line()<br/>regex per dataset"]
  B --> C["mask variables<br/>IP · hex · uuid · req-id ·<br/>numbers · BGL location"]
  C --> D{"masked msg<br/>in cache?"}
  D -- yes --> F["template_id"]
  D -- no --> E["Drain3 (Rust: logpulse_parse_rs,<br/>Python drain3 fallback)"] --> F
  F --> G["batch of rows"] --> H["events.parquet<br/>(chunked writes)"]
```

| Module | Responsibility |
|---|---|
| `logpulse.ingest` | `LogAdapter` protocol (`detect`, `parse_line -> RawRecord`). `BGLAdapter`, `OpenStackAdapter`. Streams files in chunks, never loads 740 MB at once. `profile` builds the dataset profile report. |
| `logpulse.parse` | Masking rules, Drain3 wrapper with a masked-message cache (BGL repeats heavily, so the cache cuts Drain3 calls by orders of magnitude), template table, parser validation (`validate.py`, grouping accuracy on Loghub's 2k structured samples). Masking and Drain run in the native Rust extension when it's installed, with the pure-Python path as fallback. |
| `rust/logpulse_parse_rs` | Rust extension (`masking.rs`, `drain.rs`, `pipeline.rs`) built as a Python wheel. Same output as the Python path, much faster on BGL's 4.75M lines. |
| `logpulse.store` | DuckDB connection over the Parquet files, schema checks, standard queries. |
| `logpulse.features` | Window aggregation (1m, 5m, 1h) per scope, sessionisation, template-count matrices (raw and proportion-normalised). |
| `logpulse.detect` | `Detector` base (`fit`, `score`, `explain`, `to_evidence`). Day 1: `RobustZScore` (MAD), `EWMA`, `RareTemplate` (new or rare template), `IForestWindow`, `MarkovSequence`, plus `EnsembleRanker` that merges overlapping anomalies into one ranked list. Day 2: `DeepLog`, `FailurePredictor`. |
| `logpulse.explain` | SHAP `TreeExplainer` for IsolationForest and the failure predictor. Attributions are attached to evidence. |
| `logpulse.graph` | Builds and queries the knowledge graph. `get_subgraph(entity, hops, time_window)`. |
| `logpulse.evidence` | Pydantic models for anomalies and findings, JSONL store, ID minting, citation checks. |
| `logpulse.eval` | Reads labels. Window and event P/R/F1, PR-AUC, OpenStack instance ranking, lead time (Day 2). |
| `logpulse.tools` | The tool functions from section 7 as plain, typed Python (no MCP or agent imports). Unit-tested directly. |
| `logpulse.mcp_server` | Two thin adapters over `logpulse.tools`: an in-process SDK MCP server for the runner, and a FastMCP stdio server so interactive Claude Code sessions can use the same tools while developing. |
| `logpulse.agents` | Agent definitions and prompts, the Agent SDK runner, trajectory logger. |
| `logpulse.api` | FastAPI agent service (`logpulse serve`). `app.py`: starts runs, streams events, keeps chat-to-session mapping. `data.py`: the `/data/*` router that calls the tool functions directly, with no model cost. |
| `web/` | React 19 + TypeScript + Vite + Tailwind v4 front end. Chat-first, with a terminal view. Proxies `/api/*` to the agent service. See `PRODUCT.md`. |

## 6. Knowledge graph

Built deterministically from parsed fields, not with LLM entity extraction.

```mermaid
flowchart LR
  subgraph BGL
    R["Rack R23"] -->|contains| M["Midplane R23-M1"] -->|contains| N["Node card R23-M1-N8"] -->|contains| H["Node R23-M1-N8-I:J18-U11"]
    H -->|emits| T1["Template E142"]
    C1["Component APP"] -->|emits| T1
  end
  subgraph OpenStack
    API["nova-api"] -->|calls via req-id| CMP["nova-compute"]
    API -->|calls| SCH["nova-scheduler"]
    CMP -->|manages| I["Instance 544fd51c..."]
    CMP -->|emits| T2["Template E31"]
  end
  A1["Anomaly A-bgl-000112"] -->|observed_on| R
  A1 -->|involves| T1
  A2["Anomaly A-os-000007"] -->|observed_on| I
  A1 -.->|precedes, lag 4m (D2)| A3["Anomaly ..."]
```

| Node type | Source |
|---|---|
| `service` / `component` | BGL col 8, OpenStack file prefix |
| `rack`, `midplane`, `nodecard`, `node` | BGL location code |
| `instance` | OpenStack `[instance: ...]` |
| `template` | Drain3 |
| `anomaly` | evidence store |
| `incident` (D2) | clusters of related anomalies |

| Edge | Day | Built from |
|---|---|---|
| `contains` | 1 | BGL location hierarchy |
| `emits` | 1 | service/host × template counts |
| `manages` | 1 | instance IDs on nova-compute lines |
| `observed_on`, `involves` | 1 | evidence objects |
| `calls` | 2 | shared request IDs across services, ordered by timestamp |
| `co_occurs` | 2 | anomalies in overlapping windows on related scopes |
| `precedes` | 2 | lagged cross-correlation between template or anomaly series |

Storage: NetworkX `MultiDiGraph`, pickled to `data/processed/graph.pkl`. Template and node nodes are aggregated (with counts and time ranges on edges), never one node per log line, so the graph stays at tens of thousands of nodes.

## 7. MCP tool contracts

All tools return compact JSON with a default `limit` (20) and truncated messages (200 chars). None of them return labels.

| Tool | Args | Returns | Day |
|---|---|---|---|
| `dataset_overview` | `dataset` | line counts, time range, services, levels, template count | 1 |
| `query_logs` | `dataset, filters{service,host,level,template_id,time_range,text}, limit` | matching events (id, ts, service, host, level, message) | 1 |
| `get_templates` | `dataset, sort=count\|rarity\|first_seen, service?, limit` | templates with counts and first/last seen | 1 |
| `get_metrics` | `dataset, scope_type, scope_id?, metric, window, time_range` | time series (downsampled to ≤ 200 points) | 1 |
| `list_anomalies` | `dataset, detector?, min_score?, scope?, time_range?, limit` | ranked anomaly summaries | 1 |
| `get_evidence` | `anomaly_id, n_lines=10` | full evidence object plus sample log lines | 1 |
| `explain_anomaly` | `anomaly_id` | top SHAP attributions in plain words | 1 |
| `get_subgraph` | `entity, hops=1, time_window?, edge_types?` | nodes and edges around an entity, capped | 1 (basic), 2 (full) |
| `record_finding` | finding fields | `finding_id` | 1 |
| `verify_finding` | `finding_id` | citation check results (IDs exist, values match) | 1 |
| `correlate` | `anomaly_id \| time_range` | related anomalies, likely origin, lag | 2 |
| `predict_failure` | `dataset, scope, horizon` | probability, drivers (SHAP), lead time | 2 |
| `recommend_actions` | `finding_id` | candidate actions from the runbook KB with matching evidence | 3 |

## 8. Agents

```mermaid
sequenceDiagram
  participant O as Orchestrator
  participant E as Explorer
  participant M as MCP server
  participant V as Verifier
  O->>E: "Profile BGL and report early warning signals"
  E->>M: dataset_overview(bgl)
  E->>M: list_anomalies(bgl, min_score=0.7)
  M-->>E: 20 ranked anomalies
  loop top anomalies
    E->>M: get_evidence(id) / explain_anomaly(id)
    E->>M: get_subgraph(rack, hops=1)
  end
  E->>M: record_finding(claim, anomaly_ids, log_ids)
  O->>V: verify new findings
  V->>M: verify_finding(id), get_evidence(id)
  alt citations hold
    V->>M: mark verified
  else unsupported claim
    V-->>O: rejected + reason
    O->>E: revise
  end
```

| Agent | Day | Allowed tools | Output |
|---|---|---|---|
| Orchestrator | 1 | delegates only | plan, final report |
| Explorer / Analyst | 1 | overview, query, templates, metrics, anomalies, evidence, explain, subgraph, record_finding | findings on early signals |
| Verifier | 1 | get_evidence, query_logs, get_metrics, verify_finding | verified or rejected findings |
| Correlator | 2 | + correlate, full subgraph | incidents with likely origin |
| Predictor | 2 | + predict_failure | risk forecasts with lead time |
| Advisor | 3 | + recommend_actions | ranked recommendations with evidence |

### 8.1 Runner (Claude Agent SDK, from Day 1)

`logpulse.agents.runner` is the only module that imports `claude_agent_sdk`. The CLI, the agent service and the tests all go through it.

- **Agents in code.** The orchestrator is the main agent (`ClaudeAgentOptions.system_prompt`). Specialists are `AgentDefinition(description, prompt, tools=[...], model, maxTurns)` entries in `ClaudeAgentOptions.agents`, each limited to its tool list from the table above. Prompts live in `src/logpulse/agents/prompts/*.md`.
- **Tools.** `create_sdk_mcp_server(name="logpulse", tools=[...])` wraps `logpulse.tools` in-process, so DuckDB and the graph are loaded once per service process, not once per run. Tool names are `mcp__logpulse__<tool>`.
- **Locked down.** Claude Code's built-in tools (Bash, Read, Write, Edit, Web*) are removed with `disallowed_tools`, and only `mcp__logpulse__*` and the subagent tool are in `allowed_tools`. `setting_sources=[]`, so no user or project settings, CLAUDE.md or hooks from the developer's machine leak into runs. The agent can only touch data through our tools.
- **Limits per run.** `max_turns` and `max_budget_usd`. Cost and token usage are read from `ResultMessage.total_cost_usd` and `model_usage` (which includes subagents) and logged.
- **Sessions.** `ResultMessage.session_id` is stored per chat thread. A follow-up question passes `resume=<session_id>`, so the agent remembers what it already looked at.
- **Events.** The runner turns SDK messages into a small event stream: `run_started`, `text`, `tool_call` (name + args), `tool_result_summary`, `finding_recorded`, `error`, `done` (`total_cost_usd`, `num_turns`, `session_id`). Every event carries `agent` (orchestrator, explorer or verifier), worked out from `parent_tool_use_id`. The same events go to the trajectory log, the CLI and the web UI.
- **Auth.** `ANTHROPIC_API_KEY` from `.env` (gitignored). The SDK drives the Claude Code CLI as a subprocess, so the CLI must be installed on the machine running the service.

### 8.2 Invocation paths

| Entry point | Use | How |
|---|---|---|
| Web UI, free text | Questions: "why did rack R23 spike at 00:24?" | `/api/ask` (Vite proxy) → `POST /ask` → runner → SSE events streamed back into the conversation |
| Web UI, slash commands | Data views (overview, templates, anomalies, evidence + SHAP, findings, evaluation) rendered inline | `/api/data/*` → `GET /data/*` → tool functions directly. No agent run, no model cost |
| Web UI, actions on results | "Investigate" on an anomaly shown inline | free-text path with a prompt filled in with the `anomaly_id` or scope and time range |
| CLI | Batch runs and the checkpoint report: `logpulse investigate --dataset bgl` | runner directly, events printed with rich |
| Claude Code (development) | Poking at the tools while building | stdio MCP server registered in `.mcp.json` |

```mermaid
sequenceDiagram
  participant U as User
  participant S as Web UI (React)
  participant A as Agent service (FastAPI)
  participant R as Runner
  participant SDK as Claude Agent SDK
  participant T as logpulse tools (in-process MCP)
  U->>S: "Why did R23 spike at 00:24?"
  S->>A: POST /ask {thread_id, prompt}
  A->>R: start run (resume = session for thread)
  A-->>S: run_id
  S->>A: GET /runs/{run_id}/events (SSE)
  R->>SDK: ClaudeSDKClient.query(prompt)
  SDK->>T: mcp__logpulse__list_anomalies(...)
  T-->>SDK: compact JSON
  R-->>A: tool_call / text events
  A-->>S: SSE events (rendered live)
  SDK->>T: record_finding(...)
  SDK-->>R: ResultMessage (session_id, cost)
  R-->>A: done
  A-->>S: final answer + links to findings
```

Why runs live in a service rather than in the UI: a service keeps runs alive when the browser reconnects, holds the loaded data and tools once, applies budgets in one place, and lets the CLI and web UI share one code path. (It was also the reason Streamlit was a poor fit: it re-runs its whole script on every interaction. The UI moved to React on 2026-12-07; see `PRODUCT.md`.)

### 8.3 Later

A small open model distilled from logged trajectories, with optional GRPO using the label-derived reward below, would plug in behind the same runner interface.

## 9. Learning loop (stretch, designed in from Day 1)

- **Trajectory log** (`runs/<run_id>/trajectory.jsonl`): every prompt, tool call, tool result hash, finding and verifier verdict.
- **Reward** (computed by `logpulse.eval`, never shown to agents during a run):
  `R = w1·(flagged true anomalous windows or instances) + w2·(lead time before alert burst) + w3·(share of claims verified) − w4·(false findings) − w5·(tool calls)`
- **SFT:** distil verified Claude trajectories into a 7–8B open model.
- **RL:** GRPO on the distilled model with `R`.
- **Recommendation ranking:** optional contextual bandit over the Advisor's candidates, with feedback from the web UI (simulated in the demo and labelled as such).

## 10. Tech stack

| Concern | Choice |
|---|---|
| Language, env | Python 3.12, uv |
| Storage, query | Parquet + DuckDB, polars for transforms |
| Log parsing | Drain3 algorithm with custom masking: native Rust extension (`logpulse_parse_rs`), `drain3` Python package as fallback |
| ML | scikit-learn (IsolationForest), LightGBM (D2), PyTorch (DeepLog, D2) |
| Explainability | shap |
| Graph | NetworkX |
| Tool server | In-process SDK MCP server (runner) + MCP Python SDK / FastMCP (stdio, for development) |
| Agents | Claude Agent SDK (`claude-agent-sdk`), Claude Opus 5.5 for the orchestrator |
| Agent service | FastAPI + uvicorn, server-sent events |
| Validation | pydantic |
| UI | React 19 + TypeScript + Vite + Tailwind v4 (`web/`), Liquid Glass UI components where they fit |
| Static report plots | matplotlib (checkpoint PNGs in `artifacts/reports/`) |
| Tests | pytest |

## 11. Repository layout

```
LogPulse/
├── pyproject.toml, uv.lock
├── README.md, PRODUCT.md     (PRODUCT.md: web UI product and design brief)
├── .mcp.json                 stdio MCP server for Claude Code during development
├── docs/            ARCHITECTURE.md, PLAN.md, findings/
├── scripts/         download_data.sh, smoke_sdk.py, benchmark_parser.py
├── data/            raw/, processed/          (gitignored)
├── artifacts/       models/, reports/         (gitignored)
├── runs/            trajectory logs           (gitignored)
├── rust/logpulse_parse_rs/   Rust extension: masking.rs, drain.rs, pipeline.rs, lib.rs
├── src/logpulse/
│   ├── config.py, cli.py
│   ├── ingest/      base.py, bgl.py, openstack.py, profile.py, writer.py
│   ├── parse/       masking.py, drain.py, templates.py, validate.py
│   ├── store/       duck.py, schema.py
│   ├── features/    windows.py, sessions.py, matrices.py, taxonomy.py, plots.py, pipeline.py
│   ├── detect/      base.py, stats.py, rare.py, iforest.py, markov.py, ensemble.py, pipeline.py,
│   │                deeplog.py*, predictor.py*
│   ├── explain/     shap_explain.py
│   ├── graph/       build.py, query.py
│   ├── evidence/    models.py, store.py
│   ├── eval/        labels.py, metrics.py, report.py
│   ├── tools/       query.py, anomalies.py, graph.py, findings.py, guardrails.py, context.py
│   ├── mcp_server/  sdk_server.py (in-process), stdio_server.py (dev), stub_server.py (tests)
│   ├── agents/      definitions.py, prompts/*.md, runner.py, events.py, trajectory.py, report.py
│   └── api/         app.py (/ask, /runs/{id}/events, /runs/{id}/interrupt, /threads), data.py (/data/*)
├── web/             React + Vite app: src/App.tsx, src/lib/ (api, commands, useConversation),
│                    src/components/liquid-glass/
└── tests/           one test module per package, plus test_tools_and_mcp.py, test_agents_and_api.py
```

`*` = Day 2 or later.

## 12. Out of scope (per the brief)

No full monitoring platform, no Dynatrace or Grafana integration, no live production integration, no Kubernetes or multi-cluster setup, and no automatic remediation. LogPulse recommends actions and doesn't execute them.
