"""speakeval command line interface."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .config import ConfigError, load_config
from .llm import LLMError, make_client
from .runner import format_summary, run_messages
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


def _run(args: argparse.Namespace) -> int:
    try:
        messages = load_log(args.log)
        config = load_config(args.config)
        client = make_client(config.llm, allow_remote=args.allow_remote) if args.judge else None
        report = run_messages(messages, config, source=args.log, client=client)
    except LogValidationError as exc:
        print(f"{args.log}: {exc}", file=sys.stderr)
        return 2
    except (ConfigError, LLMError) as exc:
        print(f"speakeval run: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"cannot read {exc.filename or args.log}: {exc.strerror}", file=sys.stderr)
        return 2
    if args.out:
        try:
            with open(args.out, "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2, ensure_ascii=False)
                fh.write("\n")
        except OSError as exc:
            print(f"cannot write {args.out}: {exc.strerror}", file=sys.stderr)
            return 2
    print(format_summary(report))
    if args.out:
        print(f"Full report: {args.out}")
    return 0 if report["summary"]["passed"] else 1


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
    r = sub.add_parser(
        "run",
        help="score a log with the rule and simulation metrics",
        description="Exit 0 on pass, 1 when below threshold, 2 on bad input. The flagged share "
        "without judges decides unless run.judges_decide_exit is set in the config.",
    )
    r.add_argument("log")
    r.add_argument("--config", help="TOML file selecting metrics, weights and thresholds")
    r.add_argument("--out", help="write the full JSON report here")
    r.add_argument(
        "--judge",
        action="store_true",
        help="also use a language model: the judge metrics (conciseness_judge, "
        "speakability_judge) and the wrong-takeaway check on undetermined cuts (off by default; "
        "endpoint and model come from [llm] in the config, default a local Ollama server)",
    )
    r.add_argument(
        "--allow-remote",
        action="store_true",
        help="with --judge, allow a non-local endpoint; emails, phone numbers and long "
        "identifiers are redacted before sending",
    )
    r.set_defaults(func=_run)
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
