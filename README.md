# LogPulse

Predictive incident intelligence: an AI-agent system that turns historical logs into reliability insights. It understands logs, detects anomalies, correlates events, predicts failures and recommends actions.

- System design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Build plan: [docs/PLAN.md](docs/PLAN.md)

## Data

Loghub [BGL](https://github.com/logpai/loghub/tree/master/BGL) (infrastructure) and [OpenStack](https://github.com/logpai/loghub/tree/master/OpenStack) (application), full versions from Zenodo record 8196385.

```bash
bash scripts/download_data.sh   # downloads, verifies MD5, extracts into data/raw/
```

## Run

Needs [uv](https://docs.astral.sh/uv/). Agent runs also need the Claude Code CLI on PATH (see `.env.example`).

```bash
uv sync
uv run logpulse pipeline          # ingest, profile, parse, features, plots (a few minutes)
uv run logpulse validate-parser   # grouping accuracy on the Loghub 2k samples
uv run pytest
```

Each stage also runs on its own (`ingest`, `profile`, `parse`, `features`, `plots`), with `-d bgl|openstack`.

## Outputs

| Path | Contents |
|---|---|
| `data/processed/{events,templates,window_metrics,sessions}/dataset=<name>/` | Parquet tables, queried through `logpulse.store.duck` |
| `data/processed/matrices/dataset=<name>/` | window × template counts and proportions |
| `data/processed/labels/dataset=<name>/` | ground truth, only labelled rows; read by `logpulse.eval` alone |
| `artifacts/reports/` | profiles, template review, parser accuracy, seasonality, trend plots |
