from __future__ import annotations

import click
from rich.console import Console
from rich.table import Table

from src.providers.registry import get_github, get_llm, list_providers

console = Console()


@click.group()
@click.version_option(version="0.1.0")
def cli():
    """ultimate-ml: End-to-end ML/AI research platform."""


# ---------------------------------------------------------------------------
# Claude commands
# ---------------------------------------------------------------------------
@cli.group()
def claude():
    """Interact with Claude (Anthropic)."""


@claude.command()
@click.argument("prompt")
@click.option("--model", default="claude-sonnet-4-6", help="Model ID")
@click.option("--stream/--no-stream", default=True, help="Stream output")
@click.option("--max-tokens", default=4096, type=int)
def ask(prompt: str, model: str, stream: bool, max_tokens: int):
    """Send a prompt to Claude."""
    provider = get_llm("claude", model=model)
    if stream:
        for chunk in provider.stream(
            [__import__("src.providers.base", fromlist=["Message"]).Message("user", prompt)],
            max_tokens=max_tokens,
        ):
            console.print(chunk, end="")
        console.print()
    else:
        resp = provider.ask(prompt, max_tokens=max_tokens)
        console.print(resp.text)
        console.print(f"\n[dim]tokens: {resp.usage}[/dim]")


@claude.command("research")
@click.argument("topic")
@click.option("--depth", type=click.Choice(["shallow", "medium", "deep"]), default="medium")
def claude_research(topic: str, depth: str):
    """Use Claude to research an ML topic and produce a structured summary."""
    depth_map = {"shallow": 1024, "medium": 4096, "deep": 8192}
    system_prompt = (
        "You are an ML research assistant. Produce a structured analysis of the topic. "
        "Include: overview, key papers/methods, current SOTA, open problems, and code pointers."
    )
    provider = get_llm("claude")
    from src.providers.base import Message

    messages = [
        Message("user", f"{system_prompt}\n\nTopic: {topic}\nDepth: {depth}"),
    ]
    for chunk in provider.stream(messages, max_tokens=depth_map[depth]):
        console.print(chunk, end="")
    console.print()


# ---------------------------------------------------------------------------
# Gemini commands
# ---------------------------------------------------------------------------
@cli.group()
def gemini():
    """Interact with Gemini (Google)."""


@gemini.command("ask")
@click.argument("prompt")
@click.option("--model", default="gemini-2.5-pro")
@click.option("--stream/--no-stream", default=True)
@click.option("--max-tokens", default=4096, type=int)
def gemini_ask(prompt: str, model: str, stream: bool, max_tokens: int):
    """Send a prompt to Gemini."""
    provider = get_llm("gemini", model=model)
    if stream:
        for chunk in provider.stream(
            [__import__("src.providers.base", fromlist=["Message"]).Message("user", prompt)],
            max_tokens=max_tokens,
        ):
            console.print(chunk, end="")
        console.print()
    else:
        resp = provider.ask(prompt, max_tokens=max_tokens)
        console.print(resp.text)
        console.print(f"\n[dim]tokens: {resp.usage}[/dim]")


@gemini.command("research")
@click.argument("topic")
@click.option("--depth", type=click.Choice(["shallow", "medium", "deep"]), default="medium")
def gemini_research(topic: str, depth: str):
    """Use Gemini to research an ML topic."""
    depth_map = {"shallow": 1024, "medium": 4096, "deep": 8192}
    provider = get_llm("gemini")
    from src.providers.base import Message

    messages = [
        Message("user", (
            "You are an ML research assistant. Produce a structured analysis.\n"
            "Include: overview, key papers/methods, current SOTA, open problems, code pointers.\n\n"
            f"Topic: {topic}\nDepth: {depth}"
        )),
    ]
    for chunk in provider.stream(messages, max_tokens=depth_map[depth]):
        console.print(chunk, end="")
    console.print()


# ---------------------------------------------------------------------------
# GitHub commands
# ---------------------------------------------------------------------------
@cli.group()
def gh():
    """GitHub operations via `gh` CLI."""


@gh.command("repos")
@click.option("--owner", default=None, help="GitHub user/org")
@click.option("--limit", default=20, type=int)
def gh_repos(owner: str | None, limit: int):
    """List repositories."""
    github = get_github()
    repos = github.list_repos(owner=owner, limit=limit)
    table = Table(title="Repositories")
    table.add_column("Name", style="cyan")
    table.add_column("Description")
    table.add_column("Stars", justify="right", style="yellow")
    table.add_column("Language", style="green")
    for r in repos:
        table.add_row(
            r["name"],
            (r.get("description") or "")[:60],
            str(r.get("stargazerCount", 0)),
            (r.get("primaryLanguage") or {}).get("name", ""),
        )
    console.print(table)


@gh.command("search")
@click.argument("query")
@click.option("--limit", default=10, type=int)
def gh_search(query: str, limit: int):
    """Search GitHub repos."""
    github = get_github()
    results = github.search_repos(query, limit=limit)
    table = Table(title=f"Search: {query}")
    table.add_column("Name", style="cyan")
    table.add_column("Description")
    table.add_column("Stars", justify="right", style="yellow")
    for r in results:
        table.add_row(
            r["name"],
            (r.get("description") or "")[:60],
            str(r.get("stargazerCount", 0)),
        )
    console.print(table)


@gh.command("issues")
@click.option("--repo", default=None)
@click.option("--state", type=click.Choice(["open", "closed", "all"]), default="open")
@click.option("--limit", default=20, type=int)
def gh_issues(repo: str | None, state: str, limit: int):
    """List issues."""
    github = get_github()
    issues = github.list_issues(repo=repo, state=state, limit=limit)
    table = Table(title="Issues")
    table.add_column("#", style="cyan", justify="right")
    table.add_column("Title")
    table.add_column("State", style="green")
    for issue in issues:
        table.add_row(str(issue.number), issue.title, issue.state)
    console.print(table)


@gh.command("clone")
@click.argument("repo")
@click.option("--dir", "directory", default=None)
def gh_clone(repo: str, directory: str | None):
    """Clone a repository."""
    github = get_github()
    github.clone(repo, directory)
    console.print(f"[green]Cloned {repo}[/green]")


# ---------------------------------------------------------------------------
# Provider management
# ---------------------------------------------------------------------------
@cli.command("providers")
def providers_cmd():
    """List available LLM providers."""
    table = Table(title="LLM Providers")
    table.add_column("Provider", style="cyan")
    table.add_column("Status", style="green")
    for p in list_providers():
        table.add_row(p, "available")
    table.add_row("github (gh)", "available")
    console.print(table)


# ---------------------------------------------------------------------------
# Pipeline commands (stubs for the ML pipeline)
# ---------------------------------------------------------------------------
@cli.group()
def pipeline():
    """ML pipeline operations."""


@pipeline.command("train")
@click.argument("config", type=click.Path(exists=True))
@click.option("--provider", default="claude", help="LLM to assist with hyperparameter suggestions")
def train(config: str, provider: str):
    """Train a model from a YAML config."""
    import yaml

    with open(config) as f:
        cfg = yaml.safe_load(f)
    console.print(f"[bold]Training[/bold] model: {cfg.get('model', {}).get('type', 'unknown')}")
    console.print(f"Config: {cfg}")
    # TODO: wire up actual TF training loop
    console.print("[yellow]Training pipeline coming soon - scaffold ready[/yellow]")


@pipeline.command("evaluate")
@click.argument("model_path", type=click.Path(exists=True))
@click.option("--dataset", required=True)
def evaluate(model_path: str, dataset: str):
    """Evaluate a saved model."""
    console.print(f"[bold]Evaluating[/bold] {model_path} on {dataset}")
    console.print("[yellow]Evaluation pipeline coming soon - scaffold ready[/yellow]")


@pipeline.command("serve")
@click.argument("model_path", type=click.Path(exists=True))
@click.option("--port", default=8000, type=int)
def serve(model_path: str, port: int):
    """Serve a model via REST API."""
    console.print(f"[bold]Serving[/bold] {model_path} on port {port}")
    console.print("[yellow]Serving pipeline coming soon - scaffold ready[/yellow]")


if __name__ == "__main__":
    cli()
