"""Command-line entry point for the public analytic sampler."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .alcubierre import SampleConfig, sample_summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="warp-core-lab")
    subparsers = parser.add_subparsers(dest="command", required=True)
    sample = subparsers.add_parser(
        "sample",
        help="run the bounded analytic Alcubierre reference sampler",
    )
    sample.add_argument("--config", type=Path, required=True)
    sample.add_argument("--output", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command != "sample":
        raise AssertionError("unreachable command")
    raw = json.loads(args.config.read_text(encoding="utf-8"))
    config = SampleConfig(**raw)
    rendered = json.dumps(sample_summary(config), indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(args.output)
    return 0
