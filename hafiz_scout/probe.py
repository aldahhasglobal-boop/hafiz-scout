"""Tool-error probe: replays the broken tool call seen in the 17 Dec trace through the REAL agent loop and the REAL Sentry SDK,
with a scripted model instead of qwen3:8b (so the bad call happens every time). It proves, in Sentry, that a tool error now
marks its execute_tool span as failed. Traces carry environment "probe" and model name "replay-17dec" so they are never
mistaken for a model run.  Usage: python3 -m hafiz_scout.probe samples/demo-export"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from . import __version__, tracing
from .__main__ import _load_env
from .agent import run


class ReplayModel:
    """1) list_files with an argument the tool does not have (as qwen3:8b did on 17 Dec), 2) list_files correctly,
    3) scan every file, 4) record a verdict for each file with findings, 5) summarise."""
    model, provider = "replay-17dec", "scripted"

    def __init__(self):
        self.turn = 0

    @staticmethod
    def _tc(i, name, args):
        return {"id": f"r{i}-{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}

    def chat(self, messages, tools):
        self.turn += 1
        u = {"prompt_tokens": 0, "completion_tokens": 0}
        if self.turn == 1:
            return {"content": "", "tool_calls": [self._tc(0, "list_files", {"folder": "demo-export"})], "model": self.model, "usage": u}
        if self.turn == 2:
            return {"content": "", "tool_calls": [self._tc(0, "list_files", {})], "model": self.model, "usage": u}
        last = messages[-1]
        if self.turn == 3:
            files = json.loads(last["content"])["files"]
            return {"content": "", "tool_calls": [self._tc(i, "scan_file", {"path": f["path"]}) for i, f in enumerate(files)], "model": self.model, "usage": u}
        if self.turn == 4:
            calls = []
            for m in messages:
                if m.get("role") == "tool" and m.get("name") == "scan_file":
                    r = json.loads(m["content"])
                    if r.get("findings"):
                        v = "test_or_sample" if r["path"].startswith("qa/") else "real_personal_data"
                        calls.append(self._tc(len(calls), "record_verdict", {"path": r["path"], "verdict": v, "action": "probe"}))
            return {"content": "", "tool_calls": calls, "model": self.model, "usage": u}
        return {"content": "probe complete", "tool_calls": [], "model": self.model, "usage": u}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    folder = Path(argv[0] if argv else "samples/demo-export")
    _load_env(Path(__file__).resolve().parent.parent / ".env")
    traced = tracing.init(environment="probe", release=f"hafiz-scout@{__version__}")
    report = run(folder, ReplayModel())
    print(json.dumps({"probe": "tool-error", "traced": bool(traced), "tool_errors": report.get("tool_errors"),
                      "files_scanned": report["files_scanned"], "fallback_files": report["fallback_files"]}))
    return 0 if report.get("tool_errors") == 1 else 1


if __name__ == "__main__":
    raise SystemExit(main())
