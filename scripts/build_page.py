"""Build docs/index.html from the recorded runs (runs/demo/events.jsonl).

    python scripts/build_page.py [--events runs/demo/events.jsonl] [--out docs/index.html]

No network and no model calls: it only reads the payloads the connector handed
to the Raindrop SDK and fills them into docs/template.html.
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# claude-sonnet-5-5 list price, USD per million tokens
PRICE_IN, PRICE_OUT = 2.0, 10.0

# What the agent did after each failed lookup. Keyed by the failing tool argument;
# a run with no note here gets a plain description built from its data.
NOTES = {
    "reqeusts": "PyPI has no such package. The agent named it as a likely typo of requests, warned that a typo name can be registered later by an attacker, and looked up the real package instead.",
    "9.0.0": "That version doesn't exist. The agent said so, then fetched the actual latest release and answered with it.",
    "leftpad-py": "Not on PyPI. The agent said it couldn't tell what the package does, offered likely spellings, and declined to guess.",
}


def ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build(rows: list[dict]) -> dict:
    runs, errors, tools = [], [], []
    quiet = None
    for i, r in enumerate(rows):
        start = ts(r["timestamp"])
        calls = []
        for c in r.get("tool_calls") or []:
            s, e = ts(c["started_at"]), ts(c["ended_at"])
            calls.append({
                "name": c["name"], "arguments": c.get("arguments"), "status": c.get("status", "ok"),
                "error": c.get("error"), "ms": int((e - s).total_seconds() * 1000),
                "offset_ms": max(0, int((s - start).total_seconds() * 1000)),
            })
            if c["name"] not in tools:
                tools.append(c["name"])
            if c.get("status") == "error":
                args = c.get("arguments") or {}
                key = next((k for k in NOTES if k in json.dumps(args)), None)
                errors.append({
                    "index": i, "convo_id": r.get("convo_id"), "input": r["input"], "tool": c["name"],
                    "error": c.get("error") or "error",
                    "note": NOTES.get(key) or f"The {c['name']} lookup failed. The answer it gave is in the event alongside the error.",
                })
        p = dict(r.get("properties") or {})
        p.pop("framework", None)
        runs.append({
            "convo_id": r.get("convo_id"), "user_id": r.get("user_id"), "model": r.get("model"),
            "timestamp": r["timestamp"], "input": r["input"], "output": r.get("output") or "",
            "duration_ms": int(p.get("duration_ms") or 0), "tool_errors": int(p.get("tool_errors") or 0),
            "tool_calls": calls, "properties": p, "raw": r,
        })
        # a run with no tool error whose answer warns about a lookalike package name
        if quiet is None and not any(c["status"] == "error" for c in calls) and re.search(r"typosquat", r.get("output") or "", re.I):
            m = re.search(r"about the package '?\"?([\w.-]+)|Is (\w+) on PyPI", r["input"])
            quiet = {"index": i, "convo_id": r.get("convo_id"), "term": (m and (m.group(1) or m.group(2))) or r["input"]}

    tin = sum(int((r.get("properties") or {}).get("input_tokens") or 0) for r in rows)
    tout = sum(int((r.get("properties") or {}).get("output_tokens") or 0) for r in rows)
    order = ["pypi_package", "pypi_release", "github_repo"]
    tools.sort(key=lambda t: order.index(t) if t in order else 99)
    return {
        "summary": {
            "runs": len(rows), "events": len(rows),
            "tool_calls": sum(len(r["tool_calls"]) for r in runs),
            "tool_errors": sum(1 for r in runs for c in r["tool_calls"] if c["status"] == "error"),
            "handler_failures": sum(1 for r in rows if (r.get("properties") or {}).get("error")),
            "input_tokens": tin, "output_tokens": tout,
            "cost": tin / 1e6 * PRICE_IN + tout / 1e6 * PRICE_OUT,
        },
        "tools": tools, "runs": runs, "errors": errors, "quiet": quiet,
        "model": rows[0].get("model") if rows else "",
        "run_date": ts(rows[0]["timestamp"]).strftime("%-d %B %Y") if rows else "",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default=str(ROOT / "runs/demo/events.jsonl"))
    ap.add_argument("--template", default=str(ROOT / "docs/template.html"))
    ap.add_argument("--out", default=str(ROOT / "docs/index.html"))
    a = ap.parse_args()
    data = build(load(Path(a.events)))
    html = Path(a.template).read_text()
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    assert "/*DATA*/null" in html
    Path(a.out).write_text(html.replace("/*DATA*/null", blob, 1))
    s = data["summary"]
    print(f"{s['runs']} runs, {s['tool_calls']} tool calls, {s['tool_errors']} errors, ${s['cost']:.3f} -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
