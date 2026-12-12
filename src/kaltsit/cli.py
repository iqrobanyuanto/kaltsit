"""Command-line entry point: argument parsing and object wiring only."""

from __future__ import annotations

import argparse
import logging
import signal
import sys
from dataclasses import replace

from kaltsit import __version__
from kaltsit.brain.providers import build_agent
from kaltsit.config import BRAIN_ENGINES, Config, describe
from kaltsit.errors import KaltsitError

log = logging.getLogger("kaltsit")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kaltsit",
        description="Voice AI agent with a Kaltsit persona.",
    )
    parser.add_argument("--engine", choices=BRAIN_ENGINES, help="override BRAIN_ENGINE")
    parser.add_argument(
        "--config", metavar="PATH", help="optional TOML config (default: ./config.toml if present)"
    )
    parser.add_argument(
        "--text",
        metavar="PROMPT",
        help="one text turn: print the reply and exit (no microphone, no TTS)",
    )
    parser.add_argument("--once", action="store_true", help="exit after one voice turn")
    parser.add_argument(
        "--discord",
        action="store_true",
        help="run the Discord bot (DMs, or DISCORD_CHANNEL_ID) instead of the mic loop",
    )
    parser.add_argument(
        "--strict", action="store_true", help="re-raise turn errors instead of continuing"
    )
    parser.add_argument(
        "--memory-stats",
        action="store_true",
        help="report memory.jsonl size (turns, chars, summary, archive) and exit",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="print the effective configuration (secrets masked) and exit",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def configure_logging(verbose: bool, level: str = "INFO") -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("urllib3", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def memory_report(path) -> str:
    """Human-readable size report for one turn file."""
    from kaltsit.brain.store import TurnStore

    stats = TurnStore(path).stats()
    return (
        f"{path}\n"
        f"  turns         {stats['turns']}\n"
        f"  message chars {stats['message_chars']:,}\n"
        f"  summary chars {stats['summary_chars']:,}\n"
        f"  file          {stats['file_bytes']:,} bytes / {stats['file_chars']:,} chars\n"
        f"  archive       {stats['archive_bytes']:,} bytes\n"
    )


def _install_sigterm_handler() -> None:
    """Treat SIGTERM like Ctrl-C so the mic stream is released."""

    def handler(signum, frame):  # pragma: no cover - signal path
        raise KeyboardInterrupt

    try:
        signal.signal(signal.SIGTERM, handler)
    except ValueError:  # not main thread (e.g. tests)
        pass


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        config = Config.from_env(config_path=args.config)
    except KaltsitError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    if args.print_config:
        print(describe(config), end="")
        return 0

    if args.memory_stats:
        print(memory_report(config.data_dir / "memory.jsonl"), end="")
        return 0

    configure_logging(args.verbose, config.log_level)
    if args.engine:
        config = replace(config, brain=replace(config.brain, engine=args.engine))

    if args.text:
        try:
            agent = build_agent(config)
            reply = agent.respond(args.text, source="chat")
        except KaltsitError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(reply)
        return 0

    if args.discord:
        from kaltsit.discord_bot import run

        try:
            run(config)
        except KaltsitError as exc:
            print(f"discord failed: {exc}", file=sys.stderr)
            return 1
        return 0

    # Heavy imports happen only on the voice path, so --text stays fast.
    from kaltsit.audio.capture import Microphone
    from kaltsit.audio.playback import Speaker
    from kaltsit.pipeline import Pipeline
    from kaltsit.stt import build_stt
    from kaltsit.tts import build_tts

    try:
        pipeline = Pipeline(
            mic=Microphone(config.audio),
            stt=build_stt(config),
            agent=build_agent(config),
            tts=build_tts(config),
            speaker=Speaker(config.audio.output_device),
            config=config,
            strict=args.strict,
        )
    except KaltsitError as exc:
        print(f"startup failed: {exc}", file=sys.stderr)
        return 1

    _install_sigterm_handler()
    if args.once:
        try:
            pipeline.run_once()
        except KeyboardInterrupt:
            pass
        return 0

    pipeline.run()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
