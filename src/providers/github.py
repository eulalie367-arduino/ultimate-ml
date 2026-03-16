from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from typing import Any


@dataclass
class RepoInfo:
    name: str
    description: str
    url: str
    stars: int
    language: str | None


@dataclass
class Issue:
    number: int
    title: str
    state: str
    body: str


class GitHubProvider:
    """GitHub integration via the `gh` CLI."""

    name = "github"

    @staticmethod
    def _run(args: list[str]) -> str:
        result = subprocess.run(
            ["gh", *args],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()

    def repo_info(self, repo: str | None = None) -> RepoInfo:
        args = ["repo", "view", "--json", "name,description,url,stargazerCount,primaryLanguage"]
        if repo:
            args.insert(2, repo)
        data = json.loads(self._run(args))
        return RepoInfo(
            name=data["name"],
            description=data.get("description", ""),
            url=data["url"],
            stars=data.get("stargazerCount", 0),
            language=(data.get("primaryLanguage") or {}).get("name"),
        )

    def list_issues(self, repo: str | None = None, state: str = "open", limit: int = 20) -> list[Issue]:
        args = ["issue", "list", "--state", state, "--limit", str(limit), "--json", "number,title,state,body"]
        if repo:
            args.extend(["-R", repo])
        data = json.loads(self._run(args))
        return [Issue(**item) for item in data]

    def create_issue(self, title: str, body: str, repo: str | None = None) -> int:
        args = ["issue", "create", "--title", title, "--body", body]
        if repo:
            args.extend(["-R", repo])
        output = self._run(args)
        return int(output.strip().split("/")[-1])

    def list_repos(self, owner: str | None = None, limit: int = 30) -> list[dict[str, Any]]:
        args = ["repo", "list", "--json", "name,description,url,stargazerCount,primaryLanguage", "--limit", str(limit)]
        if owner:
            args.insert(2, owner)
        return json.loads(self._run(args))

    def search_repos(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        args = ["search", "repos", query, "--json", "name,description,url,stargazerCount,primaryLanguage", "--limit", str(limit)]
        return json.loads(self._run(args))

    def clone(self, repo: str, directory: str | None = None) -> str:
        args = ["repo", "clone", repo]
        if directory:
            args.append(directory)
        return self._run(args)
