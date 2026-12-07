"""Dataset profile report, built from the ingest output.

Label figures come from the counts the ingest writer took while filling the label sink. They
are for the report and evaluation only and sit under ``eval_only_labels`` in the JSON.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from logpulse.config import LogPulseConfig, config
from logpulse.ingest.writer import interim_path, stats_path
from logpulse.store.duck import connect_raw, fetch_dicts


def build_profile(dataset: str, cfg: LogPulseConfig | None = None) -> dict:
    cfg = cfg or config
    source = interim_path(cfg, dataset)
    if not source.exists():
        raise FileNotFoundError(f"{source} not found; run `logpulse ingest -d {dataset}` first")
    stats = json.loads(stats_path(cfg, dataset).read_text(encoding="utf-8"))

    con = connect_raw()
    con.execute(
        f"CREATE VIEW e AS SELECT * FROM read_parquet('{source.as_posix().replace(chr(39), chr(39) * 2)}')"
    )

    def counts(expression: str, limit: int | None = None, order: str = "n DESC, key") -> list[dict]:
        tail = f" LIMIT {limit}" if limit else ""
        return fetch_dicts(
            con,
            f"SELECT {expression} AS key, count(*) AS n FROM e GROUP BY 1 ORDER BY {order}{tail}",
        )

    first, last, hosts, racks, requests, instances = con.execute(
        "SELECT min(ts), max(ts), count(DISTINCT host), count(DISTINCT rack), "
        "count(DISTINCT request_id), count(DISTINCT instance_id) FROM e"
    ).fetchone()

    profile = {
        "dataset": dataset,
        "lines": stats["lines"],
        "events": stats["events"],
        "time_range": {"start": first.isoformat(), "end": last.isoformat()},
        "distinct": {
            "hosts": hosts,
            "racks": racks,
            "request_ids": requests,
            "instance_ids": instances,
        },
        "services": counts("coalesce(service, 'UNKNOWN')"),
        "levels": counts("coalesce(level, 'UNKNOWN')"),
        "splits": counts("split"),
        "lines_per_month": counts("strftime(ts, '%Y-%m')", order="key"),
        "lines_per_day": counts("strftime(ts, '%Y-%m-%d')", order="key"),
        "lines_per_hour_of_day": counts("hour(ts)", order="key"),
        "top_racks": [r for r in counts("rack", limit=11) if r["key"] is not None][:10],
        "top_hosts": [r for r in counts("host", limit=11) if r["key"] is not None][:10],
        "files": stats["files"],
        "malformed": {
            "total": stats["malformed"],
            "dropped": stats["dropped"],
            "kinds": stats["irregular_kinds"],
            "samples": stats["irregular_samples"],
        },
    }
    con.close()

    labels = stats["eval_only_labels"]
    by_level: Counter[str] = Counter()
    non_alert_by_level: Counter[str] = Counter()
    for row in labels["level_by_label"]:
        by_level[row["level"]] += row["count"]
        if not row["alert"]:
            non_alert_by_level[row["level"]] += row["count"]
    profile["eval_only_labels"] = {
        **labels,
        "label_rate": labels["labelled_events"] / stats["events"] if stats["events"] else 0.0,
        "non_alert_by_level": dict(non_alert_by_level),
        "events_by_level": dict(by_level),
    }
    return profile


def _table(header: tuple[str, ...], rows: list[tuple]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        cells = [f"{c:,}" if isinstance(c, int) else str(c) for c in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_markdown(profile: dict) -> str:
    labels = profile["eval_only_labels"]
    malformed = profile["malformed"]
    distinct = profile["distinct"]

    def pairs(key: str) -> list[tuple]:
        return [(r["key"], r["n"]) for r in profile[key]]

    busiest = sorted(profile["lines_per_day"], key=lambda r: -r["n"])[:10]
    parts = [
        f"# Profile: {profile['dataset']}",
        f"- Lines: {profile['lines']:,} (events kept: {profile['events']:,})\n"
        f"- Time range: {profile['time_range']['start']} to {profile['time_range']['end']}\n"
        f"- Distinct hosts: {distinct['hosts']:,}; racks: {distinct['racks']:,}; "
        f"request IDs: {distinct['request_ids']:,}; instances: {distinct['instance_ids']:,}\n"
        f"- Irregular lines: {malformed['total']:,}, of which dropped: {malformed['dropped']:,}",
        "## Files",
        _table(
            ("file", "lines", "events", "distinct instances"),
            [
                (name, f["lines"], f["events"], f["distinct_instances"])
                for name, f in profile["files"].items()
            ],
        ),
        "## Services",
        _table(("service", "lines"), pairs("services")),
        "## Levels",
        _table(("level", "lines"), pairs("levels")),
        "## Splits",
        _table(("split", "lines"), pairs("splits")),
        "## Lines per month",
        _table(("month", "lines"), pairs("lines_per_month")),
        "## Busiest days",
        _table(("day", "lines"), [(r["key"], r["n"]) for r in busiest]),
        "## Lines per hour of day",
        _table(("hour", "lines"), [(str(r["key"]), r["n"]) for r in profile["lines_per_hour_of_day"]]),
    ]
    if profile["top_racks"]:
        parts += ["## Top racks", _table(("rack", "lines"), pairs("top_racks"))]
    parts += ["## Top hosts", _table(("host", "lines"), pairs("top_hosts"))]
    if malformed["kinds"]:
        parts += ["## Irregular lines", _table(("kind", "lines"), list(malformed["kinds"].items()))]
        for kind, samples in malformed["samples"].items():
            parts += [f"### {kind} (sample)", "```\n" + "\n".join(samples[:5]) + "\n```"]
    parts += [
        "## Labels (evaluation only)",
        f"Labelled events: {labels['labelled_events']:,} ({labels['label_rate']:.2%}). "
        "No tool or agent may read these.",
        _table(("category", "lines"), list(labels["categories"].items())[:15]),
        _table(
            ("level", "lines", "of which not alerts"),
            [
                (level, n, labels["non_alert_by_level"].get(level, 0))
                for level, n in sorted(labels["events_by_level"].items(), key=lambda kv: -kv[1])
            ],
        ),
    ]
    return "\n\n".join(parts) + "\n"


def profile_dataset(dataset: str, cfg: LogPulseConfig | None = None) -> Path:
    cfg = cfg or config
    profile = build_profile(dataset, cfg)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = cfg.reports_dir / f"profile_{dataset}.json"
    json_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    md_path = cfg.reports_dir / f"profile_{dataset}.md"
    md_path.write_text(render_markdown(profile), encoding="utf-8")
    return md_path
