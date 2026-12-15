"""speakeval command line interface."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__, scoring
from .addendum import write_addendum
from .answers import (
    QuestionError,
    ReplayError,
    compose_system,
    fingerprint,
    format_result,
    load_questions,
)
from .answers import replay as replay_questions
from .chart import ChartError, chart_data, render
from .compare import PairingError, compare_messages, format_comparison
from .config import ConfigError, load_config
from .guard_check import build_pairs, format_check, nothing_checked, run_check
from .guard_judge import FactCheckJudge
from .importer import FORMATS, ImportFormatError, import_file
from .importer import format_result as format_import
from .llm import LLMError, make_client
from .paths import ensure_parent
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
            ensure_parent(args.out)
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
            ensure_parent(args.out)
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
            ensure_parent(args.out)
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


def _import(args: argparse.Namespace) -> int:
    if args.seed is not None and args.sample is None:
        print("speakeval import: --seed needs --sample", file=sys.stderr)
        return 2
    cols = {
        "conversation": args.col_conversation,
        "role": args.col_role,
        "text": args.col_text,
        "timestamp": args.col_timestamp,
    }
    try:
        result = import_file(
            args.input,
            args.out,
            fmt=args.format,
            cols=cols,
            redact=args.redact,
            sample=args.sample,
            seed=scoring.IMPORT_DEFAULT_SEED if args.seed is None else args.seed,
        )
    except ImportFormatError as exc:
        print(exc, file=sys.stderr)
        return 2
    except OSError as exc:
        print(
            f"cannot {'write' if exc.filename == args.out else 'read'} "
            f"{exc.filename or args.input}: {exc.strerror}",
            file=sys.stderr,
        )
        return 2
    print(format_import(result, args.input, args.out))
    return 0


def _read_text(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    except (OSError, UnicodeDecodeError) as exc:
        reason = exc.strerror if isinstance(exc, OSError) else "not UTF-8 text"
        print(f"cannot read {path}: {reason}", file=sys.stderr)
        return None


def _replay(args: argparse.Namespace) -> int:
    try:
        questions = load_questions(args.questions)
        config = load_config(args.config)
    except QuestionError as exc:
        print(f"{args.questions}: {exc}", file=sys.stderr)
        return 2
    except ConfigError as exc:
        print(f"speakeval replay: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"cannot read {exc.filename or args.questions}: {exc.strerror}", file=sys.stderr)
        return 2
    system, knowledge = _read_text(args.system), _read_text(args.knowledge)
    addendum = _read_text(args.addendum) if args.addendum else None
    if system is None or knowledge is None or (args.addendum and addendum is None):
        return 2
    message = compose_system(system, knowledge, addendum)
    try:
        client = make_client(config.llm, allow_remote=args.allow_remote)
    except LLMError as exc:
        print(f"speakeval replay: {exc}", file=sys.stderr)
        return 2
    try:
        result = replay_questions(
            questions,
            message,
            client,
            args.out,
            config_fingerprint=fingerprint(config.llm, message),
            context_tokens=config.llm.context_tokens,
            progress=lambda line: print(line, file=sys.stderr, flush=True),
        )
    except ReplayError as exc:
        print(f"speakeval replay: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"cannot write {exc.filename or args.out}: {exc.strerror}", file=sys.stderr)
        return 2
    print(format_result(result, client, args.out))
    return 0 if result.complete else 1


def _chart(args: argparse.Namespace) -> int:
    try:
        with open(args.report, encoding="utf-8") as fh:
            report = json.load(fh)
    except OSError as exc:
        print(f"cannot read {args.report}: {exc.strerror}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"{args.report}: not valid JSON ({exc})", file=sys.stderr)
        return 2
    try:
        data = chart_data(report, args.answering_model, args.title, args.note)
        render(data, args.out)
    except ChartError as exc:
        print(f"speakeval chart: {exc}", file=sys.stderr)
        return 2
    print(f"Chart: {args.out} ({len(data.rows)} rows, {data.paired_turns} paired turns)")
    return 0


def _positive_int(value: str) -> int:
    try:
        n = int(value)
    except ValueError:
        n = 0
    if n < 1:
        raise argparse.ArgumentTypeError(f"expected a whole number of 1 or more, got {value!r}")
    return n


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="speakeval", description=__doc__)
    p.add_argument("--version", action="version", version=f"speakeval {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    v = sub.add_parser("validate", help="validate a JSONL log")
    v.add_argument("log")
    v.set_defaults(func=_validate)
    i = sub.add_parser(
        "import",
        help="convert a chat log from another format to the canonical JSONL",
        description="Reads an OpenAI-style message list (JSON or JSONL), a plain-text transcript "
        "(User:/Assistant: lines) or a CSV (one message per row) and writes the canonical JSONL "
        "that validate, run and compare read. System, developer and tool messages and messages "
        "with no text are left out and counted; markup in the text is kept. Missing conversation "
        "ids are generated (conv-0001, by position in the input). Exit 0 on success, 2 on bad "
        "input. Nothing leaves the machine.",
    )
    i.add_argument("input", help="the file to convert (UTF-8)")
    i.add_argument("--out", required=True, metavar="FILE", help="the canonical JSONL to write")
    i.add_argument(
        "--format",
        choices=FORMATS,
        default="auto",
        help="auto detects it from the content and says which it found; jsonl is one message "
        "object per line, openai also reads message arrays and conversations with a "
        '"messages" list',
    )
    for name, what in (
        ("conversation", "conversation id"),
        ("role", "role (user/assistant)"),
        ("text", "message text"),
        ("timestamp", "timestamp (optional)"),
    ):
        i.add_argument(
            f"--col-{name}",
            metavar="NAME",
            help=f"csv: the column holding the {what}, by header name or 1-based number "
            "(default: found by the usual names)",
        )
    i.add_argument(
        "--redact",
        action="store_true",
        help="replace emails, phone numbers, long identifiers and card-like numbers with "
        "placeholders before writing, and count them. Heuristic, not a privacy guarantee: "
        "read the output before sharing it",
    )
    i.add_argument(
        "--sample",
        type=_positive_int,
        metavar="N",
        help="keep at most N conversations, chosen by a hash of --seed and the conversation id",
    )
    i.add_argument(
        "--seed",
        type=int,
        metavar="S",
        help=f"seed of --sample (default {scoring.IMPORT_DEFAULT_SEED})",
    )
    i.set_defaults(func=_import)
    r = sub.add_parser(
        "run",
        help="score a log with the rule and simulation metrics",
        description="Scores each assistant turn of a log and flags the turns where a metric scores "
        "under its threshold. Exit 0 when at most max_share_flagged (default 0.25) of the turns "
        "are flagged, 1 when more than that are, 2 on bad input. The flagged share without "
        "judges decides unless run.judges_decide_exit is set in the config.",
    )
    r.add_argument(
        "log",
        help="a JSONL log, one message per line: conversation_id, role (user or assistant), "
        "text (see `speakeval import` for other formats)",
    )
    r.add_argument(
        "--config",
        help="a TOML file with any of the sections run, judge, spoken_duration, "
        "interruption_robustness, llm, metrics, weights, thresholds (all optional; "
        "examples/run.toml lists the keys)",
    )
    r.add_argument("--out", help="write the full JSON report here")
    r.add_argument(
        "--judge",
        action="store_true",
        help="also use a language model: the judge metrics (conciseness_judge, "
        "speakability_judge) and the wrong-takeaway check on undetermined cuts (off by default; "
        "endpoint and model come from [llm] in the config, default a local Ollama server; "
        "only --allow-remote sends text off this machine)",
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
    y = sub.add_parser(
        "replay",
        help="answer saved questions with a model and write the answers as a log",
        description="Sends each user message of the questions file (the format of export-replay) "
        "to the model of [llm] in the config, with the system prompt, the knowledge base and "
        "optionally an addendum as the system message, and writes a canonical log. Cached, "
        "capped by llm.max_calls and resumable: run the same command again to answer what is "
        "missing. Exit 0 when every question is answered, 1 when some are not, 2 on bad input.",
    )
    y.add_argument("questions", help="JSONL of {conversation_id, user_messages}")
    y.add_argument("--system", required=True, metavar="FILE", help="the agent's system prompt")
    y.add_argument("--knowledge", required=True, metavar="FILE", help="the knowledge base text")
    y.add_argument(
        "--addendum",
        metavar="FILE",
        help="lines to add to the system message, used as they are (as written by "
        "`run --addendum`)",
    )
    y.add_argument("--out", required=True, help="the log to write (appended to when resuming)")
    y.add_argument("--config", help="TOML file; its [llm] section selects the answering model")
    y.add_argument(
        "--allow-remote",
        action="store_true",
        help="allow a non-local endpoint; text is redacted before sending",
    )
    y.set_defaults(func=_replay)
    ch = sub.add_parser(
        "chart",
        help="draw the flagged share before and after from a compare report",
        description="Draws the flagged share of paired turns before and after, overall and per "
        "metric, with the paired turns, the answering model, the judge model (or rules only) "
        "and the notice that scores are not validated. Needs the optional dependency: "
        "uv sync --extra chart.",
    )
    ch.add_argument("report", help="JSON written by `speakeval compare --out`")
    ch.add_argument("--out", required=True, help="image to write (.png, .svg or .pdf)")
    ch.add_argument(
        "--answering-model",
        metavar="NAME",
        help="the model that wrote the answers; by default read from the .meta.json files "
        "that `speakeval replay` writes next to its logs",
    )
    ch.add_argument("--title", metavar="TEXT", help="chart title (default: a neutral one)")
    ch.add_argument("--note", metavar="TEXT", help="an extra footnote line under the chart")
    ch.set_defaults(func=_chart)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
