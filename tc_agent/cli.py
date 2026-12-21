"""Command-line entry point for online TC-Agent inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .graph import run_workflow


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TC LangGraph workflow.")
    parser.add_argument("--time", required=True, help="Time such as 20190101_0000 or 2019-01-01 00:00:00")
    parser.add_argument("--basin", action="append", dest="basins", help="Optional basin; repeat for multiple basins.")
    parser.add_argument("--mode", choices=["openai", "local_vl"], default=None, help="LLM mode. Defaults to TC_AGENT_LLM_MODE or openai.")
    parser.add_argument("--output", help="Optional JSON output path.")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON.")
    args = parser.parse_args()

    output = run_workflow(args.time, basins=args.basins, mode=args.mode)
    text = json.dumps(output, ensure_ascii=False, indent=2 if args.pretty else None)
    if args.output:
        path = Path(args.output)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text + "\n", encoding="utf-8")
        except OSError as exc:
            parser.error(f"Cannot write {path}: {exc}")
    print(text)


if __name__ == "__main__":
    main()
