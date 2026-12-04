"""Run the demo agent on the question set, send each run to Raindrop, and keep
a local copy of every event exactly as handed to the SDK.

    ANTHROPIC_API_KEY=... RAINDROP_WRITE_KEY=... python scripts/run_demo.py --out runs/demo
    python scripts/run_demo.py --dry-run   # no Raindrop key: record only
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]

from llama_index.llms.anthropic import Anthropic  # noqa: E402

from package_helper import build_agent  # noqa: E402
from raindrop_llamaindex import instrument, raindrop_context  # noqa: E402


class Tee:
    """Records every track_ai call, then forwards it to Raindrop if a client is given."""

    def __init__(self, path: Path, client=None):
        self.path, self.client = path, client
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = self.path.open("w")

    def track_ai(self, **kw):
        self.f.write(json.dumps(kw, default=lambda o: o.isoformat() if isinstance(o, datetime) else str(o)) + "\n")
        self.f.flush()
        return self.client.track_ai(**kw) if self.client else kw.get("event_id")


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/demo")
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    client = None
    if not a.dry_run:
        from raindrop import Raindrop
        client = Raindrop(api_key=os.environ["RAINDROP_WRITE_KEY"], project_id=os.environ.get("RAINDROP_PROJECT"))
    out = ROOT / a.out
    tee = Tee(out / "events.jsonl", client)
    instrument(tee)

    questions = json.loads((ROOT / "examples" / "questions.json").read_text())
    if a.limit:
        questions = questions[: a.limit]
    agent = build_agent(Anthropic(model=a.model, max_tokens=1024))
    t0 = time.time()
    for i, q in enumerate(questions):
        with raindrop_context(user_id=f"dev_{i % 6 + 1:02d}", convo_id=f"demo-{i + 1:02d}", event="package_question"):
            try:
                await agent.run(user_msg=q)
            except Exception as e:  # the run is still recorded with its error
                print(f"[{i + 1}] run failed: {type(e).__name__}: {e}")
        print(f"[{i + 1}/{len(questions)}] done")
    if client:
        client.shutdown()
    print(f"{len(questions)} runs in {time.time() - t0:.0f}s -> {out / 'events.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
