"""Device selection, isolated so torch is only imported when actually needed."""

from __future__ import annotations


def detect_device(preferred: str = "") -> str:
    """Return ``preferred`` if set, else ``cuda:0`` when available, else ``cpu``."""
    if preferred:
        return preferred
    try:
        # Optional: provided by the `local` extra. Pyright can't see it when the
        # extra isn't installed, hence the ignore.
        import torch  # pyright: ignore[reportMissingImports]
    except ImportError:
        return "cpu"
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def is_cuda(device: str) -> bool:
    return device.startswith("cuda")
