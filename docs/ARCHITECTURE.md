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
  subgraph RAW["Raw data (data/raw)"]
    BGL["BGL.log<br/>4.75M lines, 7 months<br/>infrastructure"]
    OS["OpenStack logs<br/>208k lines, nova-*<br/>application"]
  end

  subgraph PIPE["Batch pipeline (no LLM)"]
    ING["Ingest adapters<br/>per-format line parsers"]
    PARSE["Normalise + Drain3<br/>template mining"]
    FEAT["Feature builder<br/>windows, sessions, metrics"]
    DET["Detectors<br/>stats · rare template ·<br/>IsolationForest · Markov→DeepLog"]
    EXP["Explainers<br/>SHAP"]
    GB["Graph builder"]
    EVAL["Evaluation<br/>(only place labels are read)"]
  end

  subgraph STORE["Stores (data/processed)"]
    EV[("events.parquet<br/>+ DuckDB")]
    TPL[("templates")]
    MET[("window metrics<br/>sessions")]
    ANOM[("evidence store<br/>anomalies + attributions")]
    KG[("knowledge graph<br/>NetworkX")]
    FIND[("findings +<br/>trajectory logs")]
  end

  subgraph MCP["LogPulse MCP server"]
    T1["query_logs · get_templates · get_metrics"]
    T2["list_anomalies · get_evidence · explain_anomaly"]
    T3["get_subgraph · correlate* · predict_failure*"]
    T4["record_finding · verify_finding"]
  end

  subgraph AGENTS["Agent layer: Claude Agent SDK runner"]
    ORCH["Orchestrator"]
    EXPL["Explorer / Analyst (D1)"]
    CORR["Correlator (D2)"]
    PRED["Predictor (D2)"]
    ADV["Advisor (D3)"]
    VER["Verifier (all days)"]
  end

  API["Agent service (FastAPI)<br/>POST /ask · GET /runs/{id}/events (SSE)<br/>session resume · budgets · trajectory log"]
  CLI["CLI<br/>logpulse ask / investigate"]
  UI["Dashboard (Streamlit)<br/>Ask LogPulse chat · Investigate buttons<br/>+ Markdown report"]

  BGL --> ING
  OS --> ING
  ING --> PARSE --> EV
  PARSE --> TPL
  EV --> FEAT --> MET
  MET --> DET --> ANOM
  DET --> EXP --> ANOM
  EV --> GB --> KG
  ANOM --> GB
  ANOM -.-> EVAL
  EV --> T1
  TPL --> T1
  MET --> T1
  ANOM --> T2
  KG --> T3
  FIND <--> T4
  MCP <--> AGENTS
  ORCH --> EXPL & CORR & PRED & ADV
  EXPL & CORR & PRED & ADV --> VER
  UI -- "user query" --> API
  API -- "streamed events" --> UI
  CLI --> AGENTS
  API --> AGENTS
  ANOM --> UI
  FIND --> UI
  MET --> UI
```

`*` = added on Day 2.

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
  D -- no --> E["Drain3 add_log_message"] --> F
  F --> G["batch of rows"] --> H["events.parquet<br/>(chunked writes)"]
```

| Module | Responsibility |
|---|---|
| `logpulse.ingest` | `LogAdapter` protocol (`detect`, `parse_line -> RawRecord`). `BGLAdapter`, `OpenStackAdapter`. Streams files in chunks, never loads 740 MB at once. `profile` builds the dataset profile report. |
| `logpulse.parse` | Masking rules, Drain3 wrapper with a masked-message cache (BGL repeats heavily, so the cache cuts Drain3 calls by orders of magnitude), template table. Validated against Loghub's 2k structured samples. |
| `logpulse.store` | DuckDB connection over the Parquet files, schema checks, standard queries. |
| `logpulse.features` | Window aggregation (1m, 5m, 1h) per scope, sessionisation, template-count matrices (raw and proportion-normalised). |
| `logpulse.detect` | `Detector` base (`fit`, `score`, `explain`, `to_evidence`). Day 1: `RobustZScore` (MAD), `EWMA`, `RareTemplate` (new or rare template), `IForestWindow`, `MarkovSequence`. Day 2: `DeepLog`, `FailurePredictor`. |
| `logpulse.explain` | SHAP `TreeExplainer` for IsolationForest and the failure predictor. Attributions are attached to evidence. |
| `logpulse.graph` | Builds and queries the knowledge graph. `get_subgraph(entity, hops, time_window)`. |
| `logpulse.evidence` | Pydantic models for anomalies and findings, JSONL store, ID minting, citation checks. |
| `logpulse.eval` | Reads labels. Window and event P/R/F1, PR-AUC, OpenStack instance ranking, lead time (Day 2). |
| `logpulse.tools` | The tool functions from section 7 as plain, typed Python (no MCP or agent imports). Unit-tested directly. |
| `logpulse.mcp_server` | Two thin adapters over `logpulse.tools`: an in-process SDK MCP server for the runner, and a FastMCP stdio server so interactive Claude Code sessions can use the same tools while developing. |
| `logpulse.agents` | Agent definitions and prompts, the Agent SDK runner, trajectory logger. |
| `logpulse.api` | FastAPI agent service: starts runs, streams events, keeps chat-to-session mapping. |
| `dashboard/` | Streamlit app, a thin client of the data stores and the agent service. |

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
- **Events.** The runner turns SDK messages into a small event stream: `text`, `tool_call` (name + args, with `parent_tool_use_id` showing which subagent made it), `tool_result_summary`, `finding_recorded`, `done` (cost, turns, session ID). The same events go to the trajectory log, the CLI and the dashboard.
- **Auth.** `ANTHROPIC_API_KEY` from `.env` (gitignored). The SDK drives the Claude Code CLI as a subprocess, so the CLI must be installed on the machine running the service.

### 8.2 Invocation paths

| Entry point | Use | How |
|---|---|---|
| Dashboard chat ("Ask LogPulse") | Free-form questions: "why did rack R23 spike at 00:24?" | Streamlit → `POST /ask` → runner → SSE events streamed back into the chat |
| Dashboard context buttons | "Investigate" on an anomaly row, "Explain" on a chart window | Same endpoint with a prompt template filled with `anomaly_id` or scope and time range |
| CLI | Batch runs and the checkpoint report: `logpulse investigate --dataset bgl` | runner directly, events printed with rich |
| Claude Code (development) | Poking at the tools while building | stdio MCP server registered in `.mcp.json` |

```mermaid
sequenceDiagram
  participant U as User (dashboard)
  participant S as Streamlit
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

Why a separate service instead of calling the SDK inside Streamlit: Streamlit re-runs the whole script on every interaction, which would cut off or restart a running agent. A service keeps runs alive, holds the loaded data and tools once, applies budgets in one place, and lets the CLI and dashboard share one code path.

### 8.3 Later

A small open model distilled from logged trajectories, with optional GRPO using the label-derived reward below, would plug in behind the same runner interface.

## 9. Learning loop (stretch, designed in from Day 1)

- **Trajectory log** (`runs/<run_id>/trajectory.jsonl`): every prompt, tool call, tool result hash, finding and verifier verdict.
- **Reward** (computed by `logpulse.eval`, never shown to agents during a run):
  `R = w1·(flagged true anomalous windows or instances) + w2·(lead time before alert burst) + w3·(share of claims verified) − w4·(false findings) − w5·(tool calls)`
- **SFT:** distil verified Claude trajectories into a 7–8B open model.
- **RL:** GRPO on the distilled model with `R`.
- **Recommendation ranking:** optional contextual bandit over the Advisor's candidates, with feedback from the dashboard (simulated in the demo and labelled as such).

## 10. Tech stack

| Concern | Choice |
|---|---|
| Language, env | Python 3.12, uv |
| Storage, query | Parquet + DuckDB, polars for transforms |
| Log parsing | Drain3 with custom masking |
| ML | scikit-learn (IsolationForest), LightGBM (D2), PyTorch (DeepLog, D2) |
| Explainability | shap |
| Graph | NetworkX |
| Tool server | In-process SDK MCP server (runner) + MCP Python SDK / FastMCP (stdio, for development) |
| Agents | Claude Agent SDK (`claude-agent-sdk`), Claude Opus 5.5 for the orchestrator |
| Agent service | FastAPI + uvicorn, server-sent events |
| Validation | pydantic |
| UI | Streamlit + Plotly, httpx for the agent service |
| Tests | pytest |

## 11. Repository layout

```
LogPulse/
├── pyproject.toml
├── README.md
├── docs/            ARCHITECTURE.md, PLAN.md, findings/
├── scripts/         download_data.sh
├── data/            raw/, processed/          (gitignored)
├── artifacts/       models/, reports/         (gitignored)
├── runs/            trajectory logs           (gitignored)
├── src/logpulse/
│   ├── config.py
│   ├── cli.py
│   ├── ingest/      base.py, bgl.py, openstack.py, profile.py
│   ├── parse/       masking.py, drain.py, templates.py
│   ├── store/       duck.py, schema.py
│   ├── features/    windows.py, sessions.py, matrices.py
│   ├── detect/      base.py, stats.py, rare.py, iforest.py, markov.py, deeplog.py*, predictor.py*
│   ├── explain/     shap_explain.py
│   ├── graph/       build.py, query.py
│   ├── evidence/    models.py, store.py
│   ├── eval/        labels.py, metrics.py, report.py
│   ├── tools/       query.py, anomalies.py, graph.py, findings.py   (plain functions)
│   ├── mcp_server/  sdk_server.py (in-process), stdio_server.py (dev)
│   ├── agents/      definitions.py, prompts/*.md, runner.py, events.py, trajectory.py
│   └── api/         app.py (FastAPI: /ask, /runs/{id}/events, /threads)
├── .mcp.json        stdio server for Claude Code during development
├── dashboard/       app.py, pages/ (incl. ask.py chat page)
└── tests/
```

`*` = Day 2 or later.

## 12. Out of scope (per the brief)

No full monitoring platform, no Dynatrace or Grafana integration, no live production integration, no Kubernetes or multi-cluster setup, and no automatic remediation. LogPulse recommends actions and doesn't execute them.
