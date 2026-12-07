"""LogPulse command line. Stage imports are lazy so ``--help`` stays fast."""

from __future__ import annotations

from typing import Annotated

import typer

from logpulse.config import config

app = typer.Typer(help="LogPulse: predictive incident intelligence over logs.", no_args_is_help=True)

DatasetOption = Annotated[
    str, typer.Option("--dataset", "-d", help="bgl, openstack or all (default).")
]


def _datasets(value: str) -> tuple[str, ...]:
    if value == "all":
        return config.datasets
    if value not in config.datasets:
        raise typer.BadParameter(f"unknown dataset {value!r}; use {', '.join(config.datasets)} or all")
    return (value,)


def _placeholder(name: str, step: str) -> None:
    typer.echo(f"'{name}' is not implemented yet (PLAN.md {step}).")
    raise typer.Exit(code=1)


@app.command()
def ingest(dataset: DatasetOption = "all") -> None:
    """Parse raw log lines into interim Parquet and write the label sink."""
    from logpulse.ingest.writer import ingest_dataset

    for name in _datasets(dataset):
        stats = ingest_dataset(name)
        typer.echo(
            f"{name}: {stats['lines']:,} lines, {stats['events']:,} events, "
            f"{stats['malformed']:,} irregular ({stats['dropped']:,} dropped), "
            f"{stats['seconds']:.0f}s"
        )


@app.command()
def profile(dataset: DatasetOption = "all") -> None:
    """Write artifacts/reports/profile_<dataset>.{md,json}."""
    from logpulse.ingest.profile import profile_dataset

    for name in _datasets(dataset):
        typer.echo(f"wrote {profile_dataset(name)}")


@app.command()
def parse(dataset: DatasetOption = "all") -> None:
    """Mine templates and write the events, templates and Drain3 state."""
    from logpulse.parse.templates import parse_dataset

    for name in _datasets(dataset):
        stats = parse_dataset(name)
        typer.echo(
            f"{name}: {stats['events']:,} events, {stats['templates']:,} templates, "
            f"cache hit rate {stats['cache_hit_rate']:.2%}, {stats['seconds']:.0f}s"
        )


@app.command("validate-parser")
def validate_parser(dataset: DatasetOption = "all") -> None:
    """Grouping accuracy against the Loghub 2k samples."""
    from logpulse.parse.validate import validate_datasets

    for result in validate_datasets(_datasets(dataset)):
        typer.echo(
            f"{result['dataset']}: GA {result['grouping_accuracy']:.3f} "
            f"({result['templates_found']} templates vs {result['templates_truth']} in ground truth)"
        )


@app.command()
def features(dataset: DatasetOption = "all") -> None:
    """Event classes, window metrics, matrices, sessions and baselines."""
    from logpulse.features.pipeline import build_features

    for name in _datasets(dataset):
        stats = build_features(name)
        typer.echo(
            f"{name}: {stats['window_rows']:,} window rows, {stats['matrices']} matrices, "
            f"{stats['sessions']:,} sessions, {stats['seconds']:.0f}s"
        )


@app.command()
def plots(dataset: DatasetOption = "all") -> None:
    """Trend plots for the checkpoint, written to artifacts/reports/."""
    from logpulse.features.plots import make_plots

    for path in make_plots(_datasets(dataset)):
        typer.echo(f"wrote {path}")


@app.command()
def detect(
    dataset: DatasetOption = "all",
    window_size: Annotated[str, typer.Option("--window", "-w", help="Window size (1m, 5m, 1h).")] = "5m",
) -> None:
    """Run the anomaly detectors, SHAP explainers, and ensemble ranking (D1.4)."""
    from logpulse.detect.pipeline import run_detection_pipeline

    for name in _datasets(dataset):
        res = run_detection_pipeline(name, config=config, window_size=window_size)
        det_summary = ", ".join(
            f"{det}={len(anoms)}" for det, anoms in sorted(res.per_detector_anomalies.items())
        )
        typer.echo(
            f"{name}: {len(res.ranked_anomalies):,} ranked anomalies ({det_summary or 'no inputs'})"
        )


@app.command()
def graph(dataset: DatasetOption = "all") -> None:
    """Build the knowledge graph and persist it to data/processed/graph.pkl (D1.5)."""
    from logpulse.graph.build import build_graph, graph_summary

    g = build_graph(datasets=_datasets(dataset), config=config, save=True)
    summary = graph_summary(g)
    typer.echo(
        f"graph: {summary['total_nodes']:,} nodes {summary['nodes_by_type']}, "
        f"{summary['total_edges']:,} edges {summary['edges_by_type']} -> {config.graph_path}"
    )


@app.command("eval")
def evaluate(
    dataset: DatasetOption = "all",
    window_size: Annotated[str, typer.Option("--window", "-w", help="BGL window size.")] = "5m",
    scope_type: Annotated[str, typer.Option("--scope", help="BGL scope type (global|rack|service).")] = "global",
    test_only: Annotated[bool, typer.Option("--test-only", help="Evaluate BGL test split only.")] = False,
) -> None:
    """Evaluate detectors against ground-truth labels and write eval_day1.md (D1.6)."""
    from logpulse.eval.report import generate_eval_report

    _ = _datasets(dataset)
    report, md_path = generate_eval_report(
        config=config,
        window_size=window_size,
        scope_type=scope_type,
        test_only=test_only,
        write_files=True,
    )
    typer.echo(
        f"eval: {len(report.bgl_overall)} BGL detector rows, "
        f"{len(report.openstack_rankings)} OpenStack ranking rows -> {md_path}"
    )


@app.command()
def serve() -> None:
    """Start the agent service."""
    _placeholder("serve", "D1.8")


@app.command()
def pipeline(dataset: DatasetOption = "all") -> None:
    """Run the data pipeline: ingest, profile, parse, features, plots."""
    ingest(dataset)
    profile(dataset)
    parse(dataset)
    features(dataset)
    plots(dataset)


if __name__ == "__main__":
    app()
