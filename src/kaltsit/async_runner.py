"""A single reusable event loop for the few sync-over-async call sites.

The old code called ``asyncio.run`` once per conversation turn, creating and
destroying a loop each time. This keeps one loop alive for the process.
"""

from __future__ import annotations

import asyncio
import atexit
import threading
from collections.abc import Coroutine
from typing import Any

_loop: asyncio.AbstractEventLoop | None = None
_lock = threading.Lock()


def _get_loop() -> asyncio.AbstractEventLoop:
    global _loop
    with _lock:
        if _loop is None or _loop.is_closed():
            _loop = asyncio.new_event_loop()
            atexit.register(_shutdown)
        return _loop


def _shutdown() -> None:
    global _loop
    with _lock:
        if _loop is not None and not _loop.is_closed():
            _loop.close()
        _loop = None


def run[T](coro: Coroutine[Any, Any, T]) -> T:
    """Run a coroutine to completion on the shared loop (main thread only)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise RuntimeError("kaltsit.async_runner.run() cannot be called from a running event loop")
    return _get_loop().run_until_complete(coro)
