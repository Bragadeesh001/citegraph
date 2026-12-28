import argparse
import importlib
from collections.abc import Sequence

import uvicorn

from citegraph import __version__
from citegraph.config import get_settings


def _run_seed_corpus(dry_run: bool) -> int:
    try:
        module = importlib.import_module("citegraph.evals.seed_corpus")
    except ModuleNotFoundError as exc:
        raise SystemExit("seed-corpus is available after Step 12") from exc
    runner = vars(module).get("run_seed_corpus")
    if not callable(runner):
        raise SystemExit("run_seed_corpus entrypoint missing")
    return int(runner(dry_run))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="citegraph", description="CiteGraph CLI")
    parser.add_argument("--version", action="version", version=f"citegraph {__version__}")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("serve", help="Start the CiteGraph API server")
    seed_parser = subparsers.add_parser("seed-corpus", help="Seed the curated corpus")
    seed_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate corpus manifest without writing to the database",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        settings = get_settings()
        uvicorn.run(
            "citegraph.main:app",
            host=settings.api_host,
            port=settings.api_port,
            log_level=settings.log_level.lower(),
        )
        return 0
    if args.command == "seed-corpus":
        return _run_seed_corpus(dry_run=bool(args.dry_run))
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
