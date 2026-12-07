"""Static trend plots for the checkpoint, written to ``artifacts/reports/``.

The level-versus-alert grid uses the counts taken at ingest, not the label table.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

from logpulse.config import LogPulseConfig, config  # noqa: E402
from logpulse.ingest.writer import stats_path  # noqa: E402
from logpulse.store.duck import connect, query_metrics  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": AXIS,
    "axes.labelcolor": MUTED,
    "axes.titlecolor": INK,
    "axes.titlelocation": "left",
    "axes.titlesize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "font.size": 9,
    "lines.linewidth": 1.6,
    "legend.frameon": False,
}


def _compact(value: float, _position: int | None = None) -> str:
    for limit, suffix in ((1e6, "M"), (1e3, "k")):
        if abs(value) >= limit:
            return f"{value / limit:g}{suffix}"
    return f"{value:g}"


def _save(fig: plt.Figure, cfg: LogPulseConfig, name: str) -> Path:
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.reports_dir / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _series(con, dataset: str, metric: str, size: str, **filters) -> tuple[list, list]:
    rows = query_metrics(con, dataset, metric=metric, window_size=size, **filters)
    return [r["window_start"] for r in rows], [r["value"] for r in rows]


def _break_gaps(times: list, series: list[list], step: timedelta) -> tuple[list, list[list]]:
    """Insert a missing value wherever windows are skipped, so lines don't bridge gaps."""
    out_times: list = []
    out: list[list] = [[] for _ in series]
    for i, moment in enumerate(times):
        if i and moment - times[i - 1] > step:
            out_times.append(times[i - 1] + step)
            for values in out:
                values.append(float("nan"))
        out_times.append(moment)
        for values, source in zip(out, series, strict=True):
            values.append(source[i])
    return out_times, out


def _daily(con, start: datetime | None = None, end: datetime | None = None) -> list[tuple]:
    where, params = ["window_size = '1h'", "scope_type = 'global'", "dataset = 'bgl'"], []
    if start:
        where.append("window_start >= ?")
        params.append(start)
    if end:
        where.append("window_start < ?")
        params.append(end)
    return con.execute(
        "SELECT date_trunc('day', window_start) AS day, sum(n_events), "
        "sum(n_error) / sum(n_events) FROM window_metrics "
        f"WHERE {' AND '.join(where)} GROUP BY 1 ORDER BY 1",
        params,
    ).fetchall()


def bgl_trends(con, cfg: LogPulseConfig) -> Path:
    days, events, error_rate = zip(*_daily(con), strict=True)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True)
    top.bar(days, events, width=0.8, color=BLUE)
    top.set_yscale("log")
    top.yaxis.set_major_formatter(FuncFormatter(_compact))
    top.set_title("BGL: log lines per day (log scale)")
    bottom.plot(days, error_rate, color=BLUE)
    bottom.set_ylim(0, 1)
    bottom.yaxis.set_major_formatter(PercentFormatter(1.0))
    bottom.set_title("Share of lines that are errors, per day")
    split = cfg.bgl_split
    for axis in (top, bottom):
        axis.axvspan(split.train_start, split.train_end, color=MUTED, alpha=0.09, linewidth=0)
    top.text(
        split.train_start, 0.96, "  train period", transform=top.get_xaxis_transform(),
        va="top", color=MUTED,
    )
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    return _save(fig, cfg, "bgl_volume_error_rate.png")


def bgl_june(con, cfg: LogPulseConfig) -> Path:
    window = {"start": datetime(2005, 6, 1, tzinfo=UTC), "end": datetime(2005, 7, 1, tzinfo=UTC)}
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True)
    panels = (
        ("n_events", "BGL, June 2005: log lines per hour (log scale)"),
        ("error_rate", "Share of lines that are errors, per hour"),
    )
    for axis, (metric, title) in zip(axes, panels, strict=True):
        times, values = _series(con, "bgl", metric, "1h", **window)
        axis.bar(times, values, width=1 / 24, align="edge", color=BLUE, linewidth=0)
        axis.set_title(title)
    axes[0].set_yscale("log")
    axes[0].yaxis.set_major_formatter(FuncFormatter(_compact))
    axes[1].set_ylim(0, 1.02)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    return _save(fig, cfg, "bgl_june_2005.png")


def openstack_latency(con, cfg: LogPulseConfig) -> Path:
    # The two captures are days apart (abnormal first), so each gets its own time axis.
    captures = (
        ("normal", "Normal capture (16-17 May 2017)", mdates.HourLocator(byhour=[0, 12], tz=UTC),
         "%d %b %H:%M"),
        ("abnormal", "Abnormal capture (14 May 2017)", mdates.MinuteLocator(byminute=[0], tz=UTC),
         "%H:%M"),
    )
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 3.6), sharey=True, gridspec_kw={"width_ratios": [3, 1.3]}
    )
    for axis, (split, title, locator, time_format) in zip(axes, captures, strict=True):
        rows = con.execute(
            "SELECT window_start, latency_p50, latency_p95 FROM window_metrics "
            "WHERE dataset = 'openstack' AND window_size = '5m' AND scope_type = 'service' "
            "AND scope_id = 'nova-api' AND split = ? ORDER BY 1",
            [split],
        ).fetchall()
        times, p50, p95 = (list(column) for column in zip(*rows, strict=True))
        times, (p50, p95) = _break_gaps(times, [p50, p95], timedelta(minutes=5))
        axis.plot(times, p95, color=ORANGE, label="p95", linewidth=1.1)
        axis.plot(times, p50, color=BLUE, label="p50", linewidth=1.1)
        axis.set_title(title)
        axis.xaxis.set_major_locator(locator)
        axis.xaxis.set_major_formatter(mdates.DateFormatter(time_format, tz=UTC))
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel("nova-api latency, seconds (5 min windows)")
    axes[0].legend(loc="upper left", ncols=2)
    return _save(fig, cfg, "openstack_latency.png")


def bgl_level_vs_label(cfg: LogPulseConfig) -> Path:
    stats = json.loads(stats_path(cfg, "bgl").read_text(encoding="utf-8"))
    counts = {
        (r["level"], r["alert"]): r["count"] for r in stats["eval_only_labels"]["level_by_label"]
    }
    levels = ("FATAL", "FAILURE", "SEVERE", "ERROR", "WARNING", "INFO")
    columns = ((True, "labelled alert"), (False, "not an alert"))
    grid = [[counts.get((level, alert), 0) for alert, _ in columns] for level in levels]
    largest = max(max(row) for row in grid)

    fig, axis = plt.subplots(figsize=(6, 4.2))
    ramp = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#519ced", "#0e3d7e"])
    ramp = ramp.with_extremes(bad="white")
    norm = LogNorm(vmin=1, vmax=largest)
    axis.imshow([[v or float("nan") for v in row] for row in grid], cmap=ramp, norm=norm,
                aspect="auto")
    for y, row in enumerate(grid):
        for x, value in enumerate(row):
            dark = value and norm(value) > 0.6
            axis.text(x, y, f"{value:,}", ha="center", va="center", color="white" if dark else INK)
    axis.set_xticks(range(len(columns)), [name for _, name in columns])
    axis.set_yticks(range(len(levels)), levels)
    axis.xaxis.tick_top()
    axis.tick_params(length=0)
    axis.grid(False)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_title("BGL lines by log level and alert label", pad=28)
    return _save(fig, cfg, "bgl_level_vs_label.png")


def make_plots(datasets: Iterable[str], cfg: LogPulseConfig | None = None) -> list[Path]:
    cfg = cfg or config
    datasets = tuple(datasets)
    con = connect(cfg)
    paths: list[Path] = []
    with plt.rc_context(STYLE):
        if "bgl" in datasets:
            paths += [bgl_trends(con, cfg), bgl_june(con, cfg), bgl_level_vs_label(cfg)]
        if "openstack" in datasets:
            paths.append(openstack_latency(con, cfg))
    con.close()
    return paths
