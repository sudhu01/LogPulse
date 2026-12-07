# LogPulse build plan

Day-wise breakdown. System design is in [ARCHITECTURE.md](ARCHITECTURE.md).

- **Day 1 (current scope): Build the system's eyes.** Ingest, parse, baseline, detect early anomalies, share findings with evidence.
- **Day 2 (provisional): Correlate and predict.** Cross-service correlation, sequence model, failure prediction with lead time.
- **Day 3 (provisional): Recommend and present.** Recommendations, polish, demo, evaluation report.

Day 2 and 3 follow the brief's five stages (understand → detect → correlate → predict → recommend). Adjust them when the organisers publish their slides for those days.

Time estimates assume one focused developer working with Claude. Divide by team size and run the parallel tracks at the same time.

## Overview

```mermaid
flowchart LR
  subgraph D1["Day 1: Eyes"]
    A1["D1.0 Setup"] --> A2["D1.1 Ingest & profile"] --> A3["D1.2 Parse & structure"]
    A3 --> A4["D1.3 Key events & baselines"] --> A5["D1.4 Detectors + SHAP"]
    A3 --> A6["D1.5 Basic graph"]
    A5 --> A7["D1.6 Evidence store + eval"]
    A5 & A6 & A7 --> A8["D1.7 Tools + MCP adapters"] --> A9["D1.8 Agent SDK runner + agent service"]
    A5 --> A10["D1.9 Web UI (React)"]
    A9 --> A10
    A9 & A10 --> A11["D1.10 Checkpoint pack"]
  end
  subgraph D2["Day 2: Correlate & predict"]
    B1["Graph: calls / co_occurs / precedes"] --> B2["Incident clustering"]
    B3["DeepLog"] --> B4["Failure predictor + SHAP"]
    B2 & B4 --> B5["Correlator + Predictor agents"]
  end
  subgraph D3["Day 3: Recommend & present"]
    C1["Runbook KB"] --> C2["Advisor agent"] --> C3["Demo + report"]
  end
  D1 --> D2 --> D3
```

---

## Day 1: Build the system's eyes

**Checkpoint question:** "Show us how you explored the logs, what key patterns you found, and what early signals indicate risk."

**Expected outcome (slide):** logs ingested → structured log data → key metrics and trends → early anomalies → findings and evidence.

### D1.0 Project setup (≈ 45 min)

| # | Task | Done when |
|---|---|---|
| 0.1 | `uv init --package`, Python 3.12, `src/logpulse` layout from ARCHITECTURE §11 | `uv run python -c "import logpulse"` works |
| 0.2 | Python dependencies: `duckdb polars pyarrow drain3 scikit-learn shap networkx pydantic mcp claude-agent-sdk fastapi uvicorn httpx python-dotenv matplotlib typer rich pytest pytest-asyncio ruff`. Front end: Node + `npm install` in `web/`. Optional: Rust toolchain + maturin to build `logpulse_parse_rs` | `uv sync` and `npm run build` succeed |
| 0.2b | `.env` with `ANTHROPIC_API_KEY` (gitignored) and `.env.example` committed. Check the Claude Code CLI is on PATH, since the Agent SDK runs it as a subprocess | a 3-line SDK smoke test (`query("say ok")`) prints a `ResultMessage` |
| 0.3 | `config.py`: paths (`data/raw`, `data/processed`, `artifacts`, `runs`), window sizes, seeds, split dates | one config object imported everywhere |
| 0.4 | `cli.py` (Typer): placeholders for `ingest`, `parse`, `features`, `detect`, `graph`, `eval`, `serve`, `pipeline` | `uv run logpulse --help` lists the commands |
| 0.5 | Download Loghub 2k samples (`BGL_2k.log_structured.csv`, `BGL_2k.log_templates.csv`, and the OpenStack equivalents) into `data/raw/samples/` | files present. They are ground truth for parser checks |
| 0.6 | ruff + pytest config, `tests/` skeleton | `uv run pytest` runs (0 tests is fine) |

### D1.1 Ingest and explore (≈ 1.5 h) — slide step 1

| # | Task | Details | Done when |
|---|---|---|---|
| 1.1 | `LogAdapter` protocol | `name`, `files() -> list[Path]`, `parse_line(line, file) -> RawRecord or None`. `RawRecord` is a pydantic/dataclass with the columns from ARCHITECTURE §4.1, minus template fields | protocol plus a unit test with one fake adapter |
| 1.2 | `BGLAdapter` | Split on whitespace with `maxsplit=9`: `label_tag, epoch, date, node, ts, node_repeat, logger, component, level, message`. Parse `ts` with format `%Y-%m-%d-%H.%M.%S.%f`. Split location `R23-M1-N8-I:J18-U11` into rack/midplane/nodecard (allow for `NULL`/`UNKNOWN_LOCATION`). Send `label_tag` to the label sink, not to events | parses all 4,747,963 lines. Malformed lines (a few have odd level tokens like `single`, `microseconds`) are counted and sampled, not dropped silently |
| 1.3 | `OpenStackAdapter` | Regex: `^(?P<file>\S+) (?P<date>\S+) (?P<time>\S+) (?P<pid>\d+) (?P<level>\w+) (?P<logger>\S+) \[(?P<ctx>[^\]]*)\] (?P<msg>.*)$`. Service = file prefix before `.log`. `request_id` from `req-[0-9a-f-]{36}`. `instance_id` from `\[instance: ([0-9a-f-]{36})\]`. For nova-api: `status: (\d+) len: (\d+) time: ([\d.]+)`. Split = `normal`/`abnormal` from the filename. Labels: any event whose instance is in `anomaly_labels.txt` | parses all 207,820 lines. 198 / 557 / 1,315 distinct instances per file |
| 1.4 | Chunked streaming writer | Read in blocks of 200k lines, write Parquet row groups. Memory stays under about 1 GB | BGL ingest finishes in a few minutes |
| 1.5 | `profile` command | Per dataset: lines, time range, lines per day/hour, services, levels, hosts/racks, malformed count, label rate (from the label sink, eval only). Write `artifacts/reports/profile_<dataset>.md` + JSON | report exists and matches the numbers in ARCHITECTURE §3 |
| 1.6 | Tests | Golden lines for each adapter, including edge cases | `pytest tests/test_ingest.py` passes |

### D1.2 Parse and structure (≈ 2 h) — slide step 2

| # | Task | Details | Done when |
|---|---|---|---|
| 2.1 | Masking rules | Ordered regexes replaced by `<*>`: BGL location codes, UUIDs, `req-...`, IPv4[:port], hex (`0x[0-9a-f]+`), paths, numbers. Keep the masking list in config so it's easy to tune | unit tests for each mask |
| 2.2 | Drain3 wrapper | `TemplateMiner` per dataset, `depth=4`, `sim_th≈0.4–0.5`, `max_children=100`. **Masked-message cache:** a dict from masked message to cluster ID, so repeated messages skip Drain3 entirely. Persist miner state to `data/processed/drain_<dataset>.bin` | BGL parse in under about 10 min. Cache hit rate logged |
| 2.2b | Native parser | `rust/logpulse_parse_rs`: masking and Drain in Rust behind the same Python interface, selected automatically when installed. `scripts/benchmark_parser.py` checks bit-for-bit parity with the Python path and reports the speed-up | parity check passes; Python fallback still works without the wheel |
| 2.3 | Parser validation | Run on the 2k samples and compare clusters with Loghub's `EventId` using **grouping accuracy** (a message counts as correct if its cluster has exactly the same members as the ground-truth group) | GA ≥ 0.9 on both datasets, or the gap is explained. Tune `sim_th` and masks here |
| 2.4 | Write `events.parquet` | Add `template_id` and `params` to each event. Partition by dataset. Write `labels.parquet` separately (`event_id, label`) | DuckDB `SELECT count(*)` matches line counts |
| 2.5 | `templates` table | `template_id, template, count, first_seen, last_seen, services[]` | top 20 templates per dataset look sensible on manual review |
| 2.6 | DuckDB helpers | `store/duck.py`: connection, views (`events`, `templates`), parameterised standard queries (by time, service, host, template, text) | queries return in under a second on BGL for indexed filters |

### D1.3 Key events and baseline metrics (≈ 1.5 h) — slide step 3

| # | Task | Details | Done when |
|---|---|---|---|
| 3.1 | Event taxonomy | Tag templates with `event_class`: `error`, `warning`, `restart`, `timeout`, `slow_request`, `resource`, `info`. Use keyword rules (`fail`, `error`, `timeout`, `refused`, `restart`, `reboot`, `terminat`, `unavailable`) plus the level. Write the mapping to `templates.event_class` | every template has a class. Review the top 50 by hand |
| 3.2 | Window metrics | `features/windows.py`: for windows of 1m, 5m and 1h and scopes `global`, `service`, `rack` (BGL) and `service` (OpenStack), compute `n_events, n_error, error_rate, n_unique_templates, n_new_templates`, plus `latency_p50/p95/max` and `http_5xx` for nova-api | `window_metrics.parquet` written |
| 3.3 | Template-count matrices | Window × template counts (top K=200 templates plus an "other" bucket), raw and as row proportions | `.npz` or Parquet matrices for IsolationForest |
| 3.4 | Sessions | OpenStack: one session per `instance_id`, the time-ordered template sequence. BGL: per-node sequences split into 1h windows | `sessions.parquet` written |
| 3.5 | Baselines | Rolling median and MAD per metric and scope (train period only for BGL). Seasonality check (hour of day) | baseline columns available to the detectors |
| 3.6 | Trend plots | Notebook or script: volume and error rate over time (BGL whole period plus zoom on June 2005), latency over time (OpenStack), level vs label confusion for BGL | PNGs in `artifacts/reports/` for the checkpoint |

### D1.4 Detect early anomalies (≈ 2.5 h) — slide step 4

All detectors implement `Detector.fit(train) / score(data) / explain(item) / to_evidence(...)`.

| # | Detector | Input | Method | Output |
|---|---|---|---|---|
| 4.1 | `RobustZScore` | window metrics per scope | `z = (x − median) / (1.4826·MAD)`, flag `z > 4` on error_rate, volume, latency_p95, n_new_templates. Minimum support so tiny windows don't fire | anomalies with `signal`, value and baseline |
| 4.2 | `EWMA` | same | EWMA control chart (λ=0.3, L=3) for gradual drift: "errors increasing before a failure" | drift anomalies with start time |
| 4.3 | `RareTemplate` | templates × windows | Template unseen in train, or frequency below the 1st percentile, appearing in a window. Weighted by event class | "new error type appeared" anomalies |
| 4.4 | `IForestWindow` | proportion-normalised template-count matrix + error_rate + n_unique | `IsolationForest(n_estimators=300, contamination='auto')`, fit on the BGL train period. Threshold at a train-score percentile | anomalies with score |
| 4.5 | SHAP for 4.4 | IForest model | `shap.TreeExplainer(model)`. Top 5 features per anomaly, mapped back to template text | `attributions[]` on evidence |
| 4.6 | `MarkovSequence` | sessions | Transition probabilities `P(next | prev)` with Laplace smoothing, fit on OpenStack normal sessions. Session score = mean negative log-likelihood plus count of transitions with P below ε. Same idea per BGL node window | ranked anomalous sessions with the offending transitions as evidence |
| 4.7 | Ensemble ranking | all detector outputs | Normalise scores per detector, merge overlapping anomalies (same scope, overlapping window) into one evidence object listing several detectors | one ranked list per dataset |

**Splits:** BGL is chronological. Proposed: train = 2005-07-01 to 2005-09-30 (quieter months), test = the rest, including June. June's huge burst is the main early-warning case study. Revisit after profiling. OpenStack: train on normal1 + normal2, test on abnormal.

### D1.5 Basic knowledge graph (≈ 1 h, can run in parallel with D1.4)

| # | Task | Done when |
|---|---|---|
| 5.1 | Nodes: service/component, rack → midplane → nodecard → node (BGL), instance (OpenStack), template | graph builds in under 2 min |
| 5.2 | Edges: `contains`, `emits` (with counts and first/last seen), `manages` | node and edge counts logged |
| 5.3 | Attach anomalies: `observed_on`, `involves` | anomalies reachable from their scope |
| 5.4 | `get_subgraph(entity, hops, time_window, edge_types, max_nodes=50)` with ranking by edge weight | returns at most 50 nodes, serialised as compact JSON |

### D1.6 Evidence store and evaluation (≈ 1 h)

| # | Task | Done when |
|---|---|---|
| 6.1 | Pydantic models `Anomaly`, `Finding` (ARCHITECTURE §4.3–4.4). JSONL store with ID minting (`A-bgl-000112`, `F-0007`) | round-trip tests pass |
| 6.2 | `verify_finding`: every cited `anomaly_id` and `log_id` exists, cited values match stored values, time ranges overlap | test with one valid and one fabricated finding |
| 6.3 | `eval` (the only reader of `labels.parquet`): BGL window-level P/R/F1 and PR-AUC per detector and per month. Event-level recall on alert categories. OpenStack: rank of the 4 labelled instances among 198 | `artifacts/reports/eval_day1.md` with a table per detector |
| 6.4 | Baseline to beat: "flag windows with any FATAL line" | baseline row in the eval table. It should be clearly worse than our detectors, given 506,797 non-alert FATAL lines |

### D1.7 Tools and MCP adapters (≈ 1.5 h)

| # | Task | Done when |
|---|---|---|
| 7.1 | `logpulse.tools`: the Day 1 tools from ARCHITECTURE §7 as plain typed functions returning dicts: `dataset_overview, query_logs, get_templates, get_metrics, list_anomalies, get_evidence, explain_anomaly, get_subgraph, record_finding, verify_finding` | each tool has a pytest calling it directly |
| 7.2 | Guardrails inside the tools: default `limit=20`, hard cap 100, message truncation, time-series downsampling to ≤ 200 points, no label columns reachable | test that no response contains `label` |
| 7.3 | `mcp_server/sdk_server.py`: wrap each tool with the SDK's `@tool(name, description, schema)` and build `create_sdk_mcp_server(name="logpulse", tools=[...])`. Results returned as `{"content": [{"type": "text", "text": json}]}` | the runner lists `mcp__logpulse__*` tools |
| 7.4 | `mcp_server/stdio_server.py`: FastMCP adapter over the same functions, registered in `.mcp.json` for development in Claude Code | `/mcp` shows `logpulse` connected |
| 7.5 | Tool descriptions written for the model: what each returns, when to use it, size limits. These matter more than prompt wording | reviewed once against a real run |

### D1.8 Agent SDK runner and agent service (≈ 2.5 h)

| # | Task | Done when |
|---|---|---|
| 8.1 | `agents/prompts/`: `orchestrator.md`, `explorer.md` (method: overview → top anomalies → evidence → explain → subgraph → record findings; cite anomaly IDs and log IDs for every claim), `verifier.md` (read-only tools plus `verify_finding`; reject claims without matching evidence, with a reason) | prompts reviewed |
| 8.2 | `agents/definitions.py`: `AgentDefinition` for `explorer` and `verifier` with their tool lists from ARCHITECTURE §8 (camelCase fields: `maxTurns`, `disallowedTools`) | import works, tool names match the server |
| 8.3 | `agents/runner.py`: builds `ClaudeAgentOptions` (orchestrator prompt, `agents`, `mcp_servers={"logpulse": sdk_server}`, `allowed_tools` = `mcp__logpulse__*` + subagent tool, built-in tools in `disallowed_tools`, `setting_sources=[]`, `model`, `max_turns`, `max_budget_usd`, `resume`). `async def run(prompt, session_id=None) -> AsyncIterator[Event]` using `ClaudeSDKClient` | `logpulse ask "what are the top risks in BGL?"` streams events and ends with a `done` event carrying cost and session ID |
| 8.4 | `agents/events.py` + `trajectory.py`: map `AssistantMessage` blocks (text, tool use, with `parent_tool_use_id` for subagents) and `ResultMessage` to `Event` objects. Write every event to `runs/<run_id>/trajectory.jsonl` | log file appears after a run |
| 8.5 | `api/app.py` (FastAPI): `POST /ask {thread_id?, prompt}` → `{run_id, thread_id}`; `GET /runs/{run_id}/events` streams SSE; `POST /runs/{run_id}/interrupt`; thread → session ID map kept in a small JSON or SQLite file. Runs execute as background asyncio tasks with a concurrency limit of 1–2 | `curl -N` on the events endpoint shows a live run |
| 8.6 | Safety tests: a run can't call Bash/Read/Write, cost cap stops a runaway run, a fabricated finding is rejected by the Verifier | tests pass |
| 8.7 | `logpulse investigate --dataset bgl|openstack`: fixed orchestrator prompt (Explorer on the dataset, then Verifier, then summary) and a findings report generator → `docs/findings/day1.md` (top anomalies, affected services and components, early warning signals with evidence snippets, metrics, time windows) | report reads well without the web UI |
| 8.8 | `api/data.py`: `/data/*` router (overview, templates, anomalies, evidence, metrics, findings, eval) calling the tool and eval functions directly, for the web UI's slash commands. Labels only through `/data/eval` | endpoints return the same shapes as the tools, no agent run |

### D1.9 Web UI (≈ 2 h, parallel track)

React 19 + TypeScript + Vite + Tailwind v4 in `web/`, replacing the Streamlit dashboard (decision 2026-12-07, details in `PRODUCT.md`). Chat-first with no page navigation: every view renders inline in the conversation. Vite proxies `/api/*` to the agent service.

| # | Task | Done when |
|---|---|---|
| 9.1 | Conversation shell: chat view and terminal (TUI) view over the same conversation, toggled with a right-to-left sweep. `thread_id` kept so follow-ups resume the agent session | both views show the same history |
| 9.2 | Free text → `POST /api/ask`, then the SSE stream from `/api/runs/{id}/events` rendered live: text as it arrives, tool calls as collapsible "Explorer → list_anomalies(...)" steps grouped by `agent`, findings as cards, cost and turns from `done`. Interrupt button calls `/api/runs/{id}/interrupt` | a question streams to a final answer with links to findings |
| 9.3 | Slash commands → `/api/data/*`, no model cost: `/overview <dataset>` (counts, time range, services, levels, volume and error-rate timeline), `/templates`, `/anomalies` (ranked table), `/evidence <id>` (log lines, SHAP bars, metric around the window), `/findings`, `/eval` (detector P/R/F1, FATAL baseline, OpenStack ranking) | each command renders an inline result |
| 9.4 | Actions on inline results: "Investigate" on an anomaly sends a filled-in prompt (`Investigate anomaly A-bgl-000112 ...`) down the free-text path | one click starts an agent run about that anomaly |
| 9.5 | Readable from a distance for the projected demo; labels appear only in the `/eval` view | checked on a projector-sized window |
| 9.6 | Result kinds are pluggable so Day 2/3 can add incidents, predictions and recommendations | adding a kind needs one renderer, no shell changes |

### D1.10 Checkpoint pack (≈ 45 min)

| # | Deliverable |
|---|---|
| 10.1 | **How we explored:** profile reports, schema, parser accuracy on the 2k samples |
| 10.2 | **Key patterns:** top templates, event classes, BGL alert bursts by month, severity ≠ alert (506,797 non-alert FATAL lines), OpenStack request flow api → compute |
| 10.3 | **Early signals:** top anomalies with evidence and SHAP, lead time before the June 2005 alert burst (qualitative on Day 1, measured on Day 2), whether the 4 injected OpenStack instances ranked near the top |
| 10.4 | **Architecture:** HLD diagram, plus how Day 1 output feeds correlation and prediction on Day 2 |
| 10.5 | A live run: a question typed into the web UI, answered by the orchestrator and Explorer through the tools, checked by the Verifier, with slash-command views of the evidence |

### Day 1 schedule (single developer, about 12 h; split across people where marked)

```mermaid
gantt
  dateFormat HH:mm
  axisFormat %H:%M
  title Day 1
  section Data
  D1.0 Setup               :a0, 09:00, 45m
  D1.1 Ingest & profile    :a1, after a0, 90m
  D1.2 Parse & structure   :a2, after a1, 120m
  D1.3 Events & baselines  :a3, after a2, 90m
  section Detection
  D1.4 Detectors + SHAP    :a4, after a3, 150m
  D1.6 Evidence + eval     :a6, after a4, 60m
  section Graph & tools
  D1.5 Basic graph         :a5, after a2, 60m
  D1.7 Tools + MCP         :a7, after a6, 90m
  D1.8 Runner + service    :a8, after a7, 150m
  section Presentation
  D1.9 Web UI              :a9, after a4, 120m
  D1.10 Checkpoint pack    :a10, after a8, 45m
```

**Parallel tracks for a team:**
- Person A: D1.1 → D1.2 → D1.3 (data path)
- Person B: D1.4 → D1.6 (detectors and eval), starting on the 2k samples before full data is ready
- Person C: D1.0 smoke test → D1.8 runner and service against two stub tools, then D1.5 → D1.7 on real data
- Person D: D1.9 web UI (chat against the stub service first), then D1.10

**Day 1 risks**

| Risk | Mitigation |
|---|---|
| Drain3 is slow on 4.7M lines | masked-message cache plus the Rust parser (`logpulse_parse_rs`), with parity checked against Python |
| Poor template quality (over- or under-merging) | validate with GA on the 2k samples. Tune masks before `sim_th` |
| June 2005 dominates BGL metrics | chronological splits, report per month |
| OpenStack has only 4 positive instances | present it as a ranking case study, not an F1 score |
| Agents drown in tool output | hard limits and compact JSON in every tool |
| Label leakage into the agent | labels in a separate file, read only by `eval`, tested |
| Agent runs cost too much or loop | `max_turns`, `max_budget_usd` per run, cost shown in the UI |
| The agent reaches the filesystem or shell | built-in tools disallowed, `setting_sources=[]`, test that asserts it |
| UI disconnects kill agent runs | runs live in the FastAPI service; the web UI only reads the event stream |

---

## Day 2 (provisional): Correlate and predict

### D2.1 Graph correlation edges (≈ 2 h)
- `calls`: for each `request_id` seen in more than one service, add an edge from the first service to the later ones, weighted by count and median gap.
- `co_occurs`: anomalies on related scopes (same rack or midplane, the same instance, or services linked by `calls`) with overlapping windows.
- `precedes`: lagged cross-correlation of per-scope error-rate series (lags 1–30 min). Keep pairs above a threshold where the lag is consistently positive. Optional Granger test.

### D2.2 Incident clustering (≈ 1.5 h)
- Group anomalies into incidents: connected components over `co_occurs` and `precedes` within a time gap.
- Pick the likely origin as the earliest anomaly with no inbound `precedes` from inside the incident, ranked by how far its effects spread.
- Write `incident` nodes, with `correlate` returning incident, origin, members and lag chain.

### D2.3 DeepLog (≈ 2.5 h)
- PyTorch LSTM, window h=10, 2 layers, 64 hidden units, top-g=9 (paper defaults) over template IDs.
- Train on OpenStack normal sessions and BGL train-period node sequences.
- Score: an event is anomalous if the true next template isn't in the top-g. A session is anomalous if any event is. Evidence shows the expected vs actual template.
- Replaces `MarkovSequence` behind the same interface. Compare both in the eval table.

### D2.4 Failure predictor (≈ 2.5 h)
- **Target (BGL):** an "alert burst" (at least N alert lines on a rack or globally within a window) starting within the next H minutes, for H ∈ {15, 30, 60}.
- **Features** for each window t, computed only from data before t: error-rate level and slope, EWMA state, counts of the top precursor templates, new-template count, detector scores (z, IForest, DeepLog), number of affected nodes, time since the last burst.
- **Model:** LightGBM, chronological split, class weights.
- **Metrics:** PR-AUC, recall at a fixed false-alarm rate, and **median lead time** (first alarm before the burst starts).
- SHAP drivers attached to each prediction. `predict_failure` tool.

### D2.5 Agents (≈ 1.5 h)
- `correlator` and `predictor` `AgentDefinition`s and prompts, plus the `correlate` and `predict_failure` tools in the in-process server.
- Orchestrator prompt updated to route questions about causes to the Correlator and questions about risk to the Predictor.
- Web UI: `/incidents` result kind with "Investigate incident" actions.
- Trajectory logs feed the stretch learning loop.

**Day 2 checkpoint:** incidents with likely origins and lag chains, failure forecasts with lead time and drivers, DeepLog vs Markov comparison.

---

## Day 3 (provisional): Recommend and present

### D3.1 Runbook knowledge base (≈ 1.5 h)
- `kb/runbook.yaml`: pattern (alert category or template family, component type, metric signature) → candidate actions, rationale and risk. Seed it from the BGL alert categories (KERNDTLB, KERNSTOR, APPSEV, KERNMNTF, KERNTERM, ...) and OpenStack failure modes (instance build or spawn failures, imagecache warnings, power-state sync mismatches).
- `recommend_actions(finding_id)` matches incident features against the KB.

### D3.2 Advisor agent (≈ 1.5 h)
- Takes a verified incident, its SHAP drivers and the KB candidates, and writes ranked recommendations with evidence and confidence. The Verifier checks citations.
- Optional: counterfactuals with DiCE on the failure predictor ("bring X below Y and risk drops from 0.82 to 0.15").
- Optional: contextual bandit ranking over the Advisor's candidates, with feedback buttons in the web UI. Simulated feedback in the demo, labelled as simulated.

### D3.3 Polish, evaluation and demo (rest of day)
- Final evaluation report: parser GA, detector table, predictor PR-AUC and lead time, OpenStack case study.
- Web UI: inline graph view of an incident subgraph, recommendation result kind.
- Demo script: one BGL incident and one OpenStack incident walked through all five stages, ending with a recommendation.
- Optional, labelled synthetic CPU and memory series aligned to known failures, if the demo needs the "resource rising before degradation" scenario.

### Stretch: train our own agent
- SFT a 7–8B open model on verified Claude trajectories.
- GRPO with the reward in ARCHITECTURE §9.
- Compare against Claude on held-out incidents.

---

## Definition of done per stage (maps to the brief)

| Brief stage | Done when |
|---|---|
| 1 Understand logs | Both datasets parsed, GA ≥ 0.9 on samples, templates and metrics queryable through MCP |
| 2 Detect anomalies | At least 4 detectors with evaluation that beats the FATAL baseline, evidence and SHAP on every anomaly |
| 3 Correlate events | Incidents with likely origins built from the graph |
| 4 Predict failures | Failure predictor with measured lead time |
| 5 Recommend actions | Verified recommendations citing evidence |
