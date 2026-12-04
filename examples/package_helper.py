"""A small LlamaIndex agent that answers developer questions about Python
packages using two public APIs (PyPI's JSON API and GitHub's REST API).

It is the stand-in "customer agent" for the demo: real model calls, real tool
calls, and real tool failures (misspelled packages, versions that do not
exist, GitHub rate limits).
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.tools import FunctionTool

UA = {"User-Agent": "raindrop-llamaindex-demo"}


def _get(url: str) -> dict:
    headers = dict(UA)
    if "api.github.com" in url and os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise ValueError(f"{e.code} from {url.split('/')[2]}: {e.reason}") from None


def pypi_package(name: str) -> str:
    """Latest release of a PyPI package: version, release date, required Python, summary, and links."""
    d = _get(f"https://pypi.org/pypi/{name}/json")
    info = d["info"]
    files = d.get("urls") or []
    return json.dumps({
        "name": info["name"],
        "version": info["version"],
        "released": files[0]["upload_time"][:10] if files else None,
        "requires_python": info.get("requires_python"),
        "summary": info.get("summary"),
        "license": info.get("license_expression") or info.get("license"),
        "project_urls": info.get("project_urls"),
    })


def pypi_release(name: str, version: str) -> str:
    """One specific release of a PyPI package: upload date, required Python, and whether it was yanked."""
    d = _get(f"https://pypi.org/pypi/{name}/{version}/json")
    files = d.get("urls") or []
    return json.dumps({
        "name": d["info"]["name"],
        "version": d["info"]["version"],
        "released": files[0]["upload_time"][:10] if files else None,
        "requires_python": d["info"].get("requires_python"),
        "yanked": bool(d["info"].get("yanked")),
        "yanked_reason": d["info"].get("yanked_reason"),
    })


def github_repo(owner_repo: str) -> str:
    """A GitHub repository's health: stars, open issues, last push, archived flag, default branch. Pass 'owner/repo'."""
    d = _get(f"https://api.github.com/repos/{owner_repo}")
    return json.dumps({k: d.get(k) for k in (
        "full_name", "stargazers_count", "open_issues_count", "pushed_at", "archived", "default_branch", "license")}
        | {"license": (d.get("license") or {}).get("spdx_id")})


SYSTEM = (
    "You help developers decide whether to adopt or upgrade Python packages. "
    "Use the tools for every fact about a package or repository; never answer from memory. "
    "If a tool fails, say what failed and what you could still check. Keep answers under 120 words."
)


def build_agent(llm) -> FunctionAgent:
    tools = [FunctionTool.from_defaults(f) for f in (pypi_package, pypi_release, github_repo)]
    return FunctionAgent(name="package_helper", description="Answers questions about Python packages",
                         tools=tools, llm=llm, system_prompt=SYSTEM)
