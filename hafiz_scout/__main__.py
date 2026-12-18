"""python3 -m hafiz_scout <folder> [--out DIR] [--model qwen3:8b] [--base http://127.0.0.1:11434/v1]
Reads SENTRY_DSN from the environment or from a .env file next to this package (the DSN is validated and never printed)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from . import __version__, tracing
from .agent import run, write_report
from .llm import OllamaChat


def _load_env(path: Path) -> None:
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


def main() -> int:
    ap = argparse.ArgumentParser(prog="hafiz_scout")
    ap.add_argument("folder")
    ap.add_argument("--out", default="out")
    ap.add_argument("--model", default=os.environ.get("HAFIZ_MODEL", "qwen3:8b"))
    ap.add_argument("--base", default=os.environ.get("HAFIZ_LLM_BASE", "http://127.0.0.1:11434/v1"))
    ap.add_argument("--max-steps", type=int, default=40)
    a = ap.parse_args()
    app_root = Path(__file__).resolve().parent.parent
    _load_env(app_root / ".env")
    _load_env(app_root.parent / ".env")
    traced = tracing.init(environment=os.environ.get("HAFIZ_ENV", "local"), release=f"hafiz-scout@{__version__}")
    report = run(Path(a.folder), OllamaChat(a.base, a.model), max_steps=a.max_steps)
    j, m = write_report(report, Path(a.out))
    print(f"{report['summary']}\nreport: {m}\njson: {j}\ntracing: {'on' if traced else 'off: ' + str(tracing.last_problem)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
