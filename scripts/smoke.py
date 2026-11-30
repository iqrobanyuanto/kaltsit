#!/usr/bin/env python3
"""Text-only smoke test: no microphone, no TTS, no GPU.

    PYTHONPATH=src python3 scripts/smoke.py "hello"
    BRAIN_CLIENT=claude PYTHONPATH=src python3 scripts/smoke.py
"""

from __future__ import annotations

import sys

from kaltsit.brain.providers import build_agent
from kaltsit.config import Config
from kaltsit.errors import KaltsitError


def main(argv: list[str]) -> int:
    prompt = " ".join(argv) or "Introduce yourself in one sentence."
    try:
        config = Config.from_env()
        agent = build_agent(config)
        print(f"provider: {agent.brain.name}")
        print(f"user: {prompt}")
        print(f"kaltsit: {agent.respond(prompt)}")
    except KaltsitError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
