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
def predict(
    dataset: DatasetOption = "all",
    window_size: Annotated[str, typer.Option("--window", "-w", help="Window size (default 5m).")] = "5m",
    evaluate_labels: Annotated[bool, typer.Option("--eval/--no-eval", help="Evaluate against ground-truth alert bursts.")] = True,
) -> None:
    """Train and run the Failure Predictor (D2.4) across 15m/30m/60m horizons + SHAP drivers."""
    from logpulse.detect.predictor import run_prediction_pipeline
    from logpulse.eval.predictor import generate_predictor_eval_report

    for name in _datasets(dataset):
        res = run_prediction_pipeline(name, config=config, window_size=window_size)
        typer.echo(
            f"{name}: {res.n_rows:,} forecast rows, {res.n_alarms:,} alarms across "
            f"scopes={res.scopes_trained} horizons={list(res.horizons)} -> {res.predictions_path}"
        )
        if evaluate_labels and res.n_rows > 0:
            ev_report, md_path = generate_predictor_eval_report(dataset=name, config=config, write_files=True)
            test_rows = [r for r in ev_report.rows if r.period == "test"]
            for row in test_rows:
                pr_str = f"{row.pr_auc:.3f}" if row.pr_auc is not None else "n/a"
                lt_str = f"{row.median_lead_time_min:.1f}m" if row.median_lead_time_min is not None else "n/a"
                typer.echo(
                    f"  eval[{row.scope_type} H={row.horizon_minutes}m test]: "
                    f"PR-AUC={pr_str} onsets={row.n_onsets_warned}/{row.n_burst_onsets} "
                    f"median_lead={lt_str}"
                )
            if md_path:
                typer.echo(f"  wrote {md_path}")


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


@app.command("eval-faithfulness")
def eval_faithfulness(
    include_intermediate: Annotated[
        bool,
        typer.Option("--include-intermediate", help="Also evaluate intermediate agent text blocks."),
    ] = False,
    with_graph: Annotated[
        bool,
        typer.Option("--with-graph", help="Also load graph.pkl for graph-backed entity/relation checks."),
    ] = False,
) -> None:
    """Run deterministic prose & store faithfulness evaluation over findings and trajectories."""
    from logpulse.eval.faithfulness import generate_faithfulness_eval_report
    from logpulse.graph.build import load_graph

    g = load_graph(config.graph_path) if (with_graph and config.graph_path.exists()) else None
    report, md_path = generate_faithfulness_eval_report(
        config=config,
        graph=g,
        include_intermediate_text=include_intermediate,
        write_files=True,
    )
    score_str = (
        f"{report.overall_faithfulness_score:.1%}"
        if report.overall_faithfulness_score is not None
        else "n/a"
    )
    typer.echo(
        f"eval-faithfulness: {report.n_findings_valid}/{report.n_findings} findings valid, "
        f"{report.n_trajectories_valid}/{report.n_trajectories} trajectories valid "
        f"({report.overall_passed}/{report.overall_checks} checks, {score_str}) -> {md_path}"
    )


@app.command()
def serve(
    host: Annotated[str, typer.Option("--host", help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port.")] = 8000,
    stub: Annotated[bool, typer.Option("--stub", help="Use the two-tool stub MCP server.")] = False,
    max_concurrency: Annotated[int, typer.Option("--max-concurrency", help="Concurrent agent runs (1-2).")] = 2,
) -> None:
    """Start the FastAPI agent service (D1.8.5)."""
    import uvicorn

    from logpulse.api.app import create_app

    fastapi_app = create_app(config=config, max_concurrency=max_concurrency, use_stub=stub)
    uvicorn.run(fastapi_app, host=host, port=port)


@app.command()
def ask(
    prompt: Annotated[str, typer.Argument(help="Question to ask the LogPulse agent.")],
    session_id: Annotated[str | None, typer.Option("--session-id", help="Resume an existing SDK session.")] = None,
    stub: Annotated[bool, typer.Option("--stub", help="Use the two-tool stub MCP server.")] = False,
    max_turns: Annotated[int, typer.Option("--max-turns", help="Max turns for this run.")] = 20,
    max_budget_usd: Annotated[float, typer.Option("--max-budget-usd", help="Max USD budget.")] = 1.50,
    model: Annotated[str | None, typer.Option("--model", help="Override orchestrator model.")] = None,
) -> None:
    """Ask LogPulse a question via the Agent SDK runner and stream events (D1.8.3)."""
    import asyncio

    from rich.console import Console

    from logpulse.agents.runner import create_stub_runner
    from logpulse.mcp_server.sdk_server import create_logpulse_runner

    console = Console()

    async def _run() -> None:
        runner = (
            create_stub_runner(max_turns=max_turns, max_budget_usd=max_budget_usd, model=model)
            if stub
            else create_logpulse_runner(
                config=config,
                max_turns=max_turns,
                max_budget_usd=max_budget_usd,
                model=model,
            )
        )
        async for ev in runner.run(prompt, session_id=session_id):
            if ev.type == "tool_call":
                console.print(f"[cyan]{ev.agent}[/cyan] -> [bold]{ev.tool_name}[/bold]({ev.arguments})")
            elif ev.type == "finding_recorded":
                console.print(f"[green]finding[/green] {ev.finding_id} ({ev.status}): {ev.title or ''}")
            elif ev.type == "text" and ev.text:
                console.print(ev.text)
            elif ev.type == "error":
                console.print(f"[red]error:[/red] {ev.message}")
            elif ev.type == "done":
                cost = f"${ev.total_cost_usd:.4f}" if ev.total_cost_usd is not None else "n/a"
                console.print(
                    f"[dim]done run={ev.run_id} session={ev.session_id} turns={ev.num_turns} cost={cost}[/dim]"
                )

    asyncio.run(_run())


@app.command()
def investigate(
    dataset: DatasetOption = "all",
    max_turns: Annotated[int, typer.Option("--max-turns", help="Max orchestrator turns per dataset.")] = 24,
    max_budget_usd: Annotated[float, typer.Option("--max-budget-usd", help="Max USD budget per dataset.")] = 2.0,
    output: Annotated[str | None, typer.Option("--output", "-o", help="Markdown report path.")] = None,
) -> None:
    """Run Explorer + Verifier on dataset(s) and write docs/findings/day1.md (D1.8.7)."""
    import asyncio
    from pathlib import Path

    from rich.console import Console

    from logpulse.agents.report import build_investigation_prompt, render_day1_findings_report
    from logpulse.mcp_server.sdk_server import create_logpulse_runner
    from logpulse.tools import ToolContext

    console = Console()
    selected = _datasets(dataset)

    async def _run() -> dict[str, str]:
        ctx = ToolContext(config=config)
        runner = create_logpulse_runner(
            config=config,
            ctx=ctx,
            max_turns=max_turns,
            max_budget_usd=max_budget_usd,
        )
        summaries: dict[str, str] = {}
        for ds in selected:
            console.print(f"[bold]Investigating dataset: {ds}[/bold]")
            last_text: list[str] = []
            async for ev in runner.run(build_investigation_prompt(ds)):
                if ev.type == "tool_call":
                    console.print(f"  [cyan]{ev.agent}[/cyan] -> {ev.tool_name}")
                elif ev.type == "finding_recorded":
                    console.print(f"  [green]finding[/green] {ev.finding_id} ({ev.status})")
                elif ev.type == "text" and ev.agent == "orchestrator" and ev.text:
                    last_text.append(ev.text)
                elif ev.type == "done":
                    cost = f"${ev.total_cost_usd:.4f}" if ev.total_cost_usd is not None else "n/a"
                    console.print(
                        f"  [dim]done {ds}: session={ev.session_id} turns={ev.num_turns} cost={cost}[/dim]"
                    )
                    if ev.result and not last_text:
                        last_text.append(ev.result)
            summaries[ds] = "\n\n".join(last_text)
        report_path = render_day1_findings_report(
            datasets=selected,
            orchestrator_summaries=summaries,
            config=config,
            ctx=ctx,
            output_path=Path(output) if output else None,
        )
        console.print(f"[green]wrote {report_path}[/green]")
        ctx.close()
        return summaries

    asyncio.run(_run())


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
