"""Progress reporting shared by the CLI (prints a status line) and the server (job status)."""

from __future__ import annotations

import sys
import time
from typing import Callable

Hook = Callable[[str, float, str], None]  # (stage, fraction 0-1, message)
_hook: Hook | None = None


def set_hook(fn: Hook | None) -> None:
    global _hook
    _hook = fn


def report(stage: str, done: float, total: float, t0: float, extra: str = "") -> None:
    frac = done / total if total else 0.0
    el = time.time() - t0
    eta = el / frac * (1 - frac) if frac > 0 else 0
    msg = f"{100 * frac:5.1f}%  elapsed {el / 60:4.1f} min  eta {eta / 60:4.1f} min {extra}"
    if _hook:
        _hook(stage, frac, msg)
    else:
        sys.stderr.write(f"\r  {stage}: {msg} ")
        sys.stderr.flush()


def stage(name: str, message: str = "") -> None:
    if _hook:
        _hook(name, 0.0, message)
    else:
        print(f"{name}: {message}" if message else name)


def done() -> None:
    if not _hook:
        sys.stderr.write("\n")
