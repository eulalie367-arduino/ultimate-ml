from click.testing import CliRunner

from src.cli.main import cli


def test_cli_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "ultimate-ml" in result.output


def test_providers_command():
    runner = CliRunner()
    result = runner.invoke(cli, ["providers"])
    assert result.exit_code == 0
    assert "claude" in result.output
    assert "gemini" in result.output


def test_claude_group():
    runner = CliRunner()
    result = runner.invoke(cli, ["claude", "--help"])
    assert result.exit_code == 0
    assert "ask" in result.output
    assert "research" in result.output


def test_gemini_group():
    runner = CliRunner()
    result = runner.invoke(cli, ["gemini", "--help"])
    assert result.exit_code == 0
    assert "ask" in result.output


def test_gh_group():
    runner = CliRunner()
    result = runner.invoke(cli, ["gh", "--help"])
    assert result.exit_code == 0
    assert "repos" in result.output
    assert "search" in result.output
    assert "issues" in result.output
    assert "clone" in result.output


def test_pipeline_group():
    runner = CliRunner()
    result = runner.invoke(cli, ["pipeline", "--help"])
    assert result.exit_code == 0
    assert "train" in result.output
    assert "evaluate" in result.output
    assert "serve" in result.output
