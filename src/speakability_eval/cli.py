"""speakeval command line interface."""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .schema import LogValidationError, group_conversations, load_log

NOT_BUILT = "not built yet"


def _validate(args: argparse.Namespace) -> int:
    try:
        messages = load_log(args.log)
    except LogValidationError as exc:
        print(f"{args.log}: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"cannot read {args.log}: {exc.strerror}", file=sys.stderr)
        return 2
    convs = group_conversations(messages)
    print(f"ok: {len(messages)} messages in {len(convs)} conversation(s)")
    return 0


def _not_built(name: str):
    def run(_: argparse.Namespace) -> int:
        print(f"speakeval {name}: {NOT_BUILT}", file=sys.stderr)
        return 3

    return run


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="speakeval", description=__doc__)
    p.add_argument("--version", action="version", version=f"speakeval {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    v = sub.add_parser("validate", help="validate a JSONL log")
    v.add_argument("log")
    v.set_defaults(func=_validate)
    r = sub.add_parser("run", help="score a log (not built yet)")
    r.add_argument("log")
    r.set_defaults(func=_not_built("run"))
    c = sub.add_parser("compare", help="compare two runs (not built yet)")
    c.add_argument("run_a")
    c.add_argument("run_b")
    c.set_defaults(func=_not_built("compare"))
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
