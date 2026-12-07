from typer.testing import CliRunner

from logpulse.cli import app


def test_help_lists_every_stage():
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    for name in ("ingest", "parse", "features", "detect", "graph", "eval", "serve", "pipeline"):
        assert name in result.output


def test_unknown_dataset_is_rejected():
    assert CliRunner().invoke(app, ["ingest", "--dataset", "nope"]).exit_code != 0
