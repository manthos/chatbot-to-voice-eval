"""speakeval command line interface."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .addendum import write_addendum
from .compare import PairingError, compare_messages, format_comparison
from .config import ConfigError, load_config
from .guard_check import build_pairs, format_check, nothing_checked, run_check
from .guard_judge import FactCheckJudge
from .llm import LLMError, make_client
from .replay import format_replay, replay_rows
from .runner import format_summary, run_messages
from .schema import LogValidationError, group_conversations, load_log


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
    if not _write_outputs(args, report):
        return 2
    print(format_summary(report))
    _announce_outputs(args, report)
    return 0 if report["summary"]["passed"] else 1


def _write_outputs(args: argparse.Namespace, report: dict) -> bool:
    """Write the JSON report (--out) and the voice-prompt lines (--addendum)."""
    try:
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2, ensure_ascii=False)
                fh.write("\n")
        if args.addendum:
            write_addendum(args.addendum, report["suggested_voice_prompt"])
    except OSError as exc:
        print(f"cannot write {exc.filename}: {exc.strerror}", file=sys.stderr)
        return False
    return True


def _announce_outputs(args: argparse.Namespace, report: dict) -> None:
    if args.out:
        print(f"Full report: {args.out}")
    if args.addendum:
        n = len(report["suggested_voice_prompt"])
        print(f"Voice-prompt addendum: {args.addendum} ({n} line{'s' if n != 1 else ''})")


def _compare(args: argparse.Namespace) -> int:
    try:
        before = load_log(args.before)
    except LogValidationError as exc:
        print(f"{args.before}: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"cannot read {args.before}: {exc.strerror}", file=sys.stderr)
        return 2
    try:
        after = load_log(args.after)
        config = load_config(args.config)
        factory = (
            (lambda: make_client(config.llm, allow_remote=args.allow_remote))
            if args.judge
            else None
        )
        report = compare_messages(
            before, after, config, sources=(args.before, args.after), client_factory=factory
        )
    except LogValidationError as exc:
        print(f"{args.after}: {exc}", file=sys.stderr)
        return 2
    except (ConfigError, LLMError, PairingError) as exc:
        print(f"speakeval compare: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"cannot read {exc.filename or args.after}: {exc.strerror}", file=sys.stderr)
        return 2
    if not _write_outputs(args, report):
        return 2
    print(format_comparison(report))
    _announce_outputs(args, report)
    return 0


def _export_replay(args: argparse.Namespace) -> int:
    try:
        messages = load_log(args.log)
    except LogValidationError as exc:
        print(f"{args.log}: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"cannot read {args.log}: {exc.strerror}", file=sys.stderr)
        return 2
    rows, skipped = replay_rows(messages)
    if not rows:
        print(f"{args.log}: no conversation has an assistant answer to replay", file=sys.stderr)
        return 2
    text = format_replay(rows)
    if args.out:
        try:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(text)
        except OSError as exc:
            print(f"cannot write {args.out}: {exc.strerror}", file=sys.stderr)
            return 2
        note = f" ({skipped} conversation(s) without an answer left out)" if skipped else ""
        print(
            f"{len(rows)} conversation(s), {sum(len(r['user_messages']) for r in rows)} "
            f"user message(s) written to {args.out}{note}"
        )
    else:
        sys.stdout.write(text)
    return 0


def _guard_check(args: argparse.Namespace) -> int:
    try:
        config = load_config(args.config)
        model = None
        if not args.rules_only:
            model = FactCheckJudge(make_client(config.llm, allow_remote=args.allow_remote))
    except (ConfigError, LLMError) as exc:
        print(f"speakeval guard-check: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"cannot read {exc.filename or args.config}: {exc.strerror}", file=sys.stderr)
        return 2
    report = run_check(build_pairs(), model)
    if args.out:
        try:
            with open(args.out, "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2, ensure_ascii=False)
                fh.write("\n")
        except OSError as exc:
            print(f"cannot write {exc.filename}: {exc.strerror}", file=sys.stderr)
            return 2
    print(format_check(report))
    if args.out:
        print(f"Full report: {args.out}")
    return 2 if nothing_checked(report) else 0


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
    r.add_argument(
        "--addendum",
        metavar="FILE",
        help="write the suggested voice-prompt lines here, one '- line' each, most frequent "
        "first, without near-duplicates",
    )
    r.set_defaults(func=_run)
    c = sub.add_parser(
        "compare",
        help="compare two logs of the same conversations (before and after a change)",
        description="Scores both logs with the same config and judge settings, pairs turns by "
        "conversation id and position (only when the user text matches), and reports the "
        "change in flagged shares, spoken seconds and the newly flagged turns, plus a "
        "correctness guard for facts that disappeared, appeared or changed. Exit 0 when the "
        "comparison ran, 2 on bad input. One run on each side shows no causal effect.",
    )
    c.add_argument("before", help="the log of the agent before the change")
    c.add_argument("after", help="the log of the same conversations after the change")
    c.add_argument("--config", help="TOML file shared by both runs")
    c.add_argument("--out", help="write the full JSON comparison here")
    c.add_argument(
        "--judge",
        action="store_true",
        help="use a language model for both logs (as in run --judge) and for the fact check of "
        "each pair (off by default; endpoint and model come from [llm] in the config)",
    )
    c.add_argument(
        "--allow-remote",
        action="store_true",
        help="with --judge, allow a non-local endpoint; text is redacted before sending",
    )
    c.add_argument(
        "--addendum",
        metavar="FILE",
        help="write the voice-prompt lines still suggested for the after log (one '- line' "
        "each, most frequent first, without near-duplicates)",
    )
    c.set_defaults(func=_compare)
    k = sub.add_parser(
        "guard-check",
        help="check the correctness guard on synthetic pairs whose answer is known",
        description="Runs the guard of `compare` on built-in pairs of answers made so that the "
        "right verdict is known by construction (equivalent rewrites that must pass, real "
        "changes that must be caught) and prints the false alarms, misses and failed calls "
        "of the rules, of the configured model and of both. The model is the one in [llm] of "
        "the config (a local Ollama server by default). Exit 0 when the check ran, 2 on bad "
        "input or when the model checked no pair.",
    )
    k.add_argument("--config", help="TOML file; its [llm] section selects the model")
    k.add_argument("--out", help="write the full JSON result here")
    k.add_argument(
        "--allow-remote",
        action="store_true",
        help="allow a non-local endpoint; text is redacted before sending",
    )
    k.add_argument(
        "--rules-only",
        action="store_true",
        help="check with the rules only: no model, nothing leaves the machine",
    )
    k.set_defaults(func=_guard_check)
    x = sub.add_parser(
        "export-replay",
        help="write the user messages of each conversation, in order, for your own replay script",
        description="One JSON object per conversation: conversation_id and user_messages, "
        "one entry per answered turn (an empty string marks a turn where the assistant "
        "spoke first). Replay them against the changed agent, log the answers in the same "
        "format, then run speakeval compare.",
    )
    x.add_argument("log")
    x.add_argument("--out", help="write the JSONL here (default: standard output)")
    x.set_defaults(func=_export_replay)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
