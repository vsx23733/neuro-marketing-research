"""Small shared helpers: sorting, timing, logging, pretty printing."""

from __future__ import annotations

import re
import time
from contextlib import contextmanager
from typing import Iterable, List


def natural_sort(items: Iterable[str]) -> List[str]:
    """Sort strings the way a human would: s2 before s10."""

    def convert(text: str):
        return int(text) if text.isdigit() else text.lower()

    def key(s: str):
        return [convert(c) for c in re.split(r"(\d+)", s)]

    return sorted(items, key=key)


@contextmanager
def timer(label: str):
    """with timer("extracting"): ...  -> prints elapsed on exit."""
    t0 = time.perf_counter()
    print(f"[ start ] {label}")
    try:
        yield
    finally:
        dt = time.perf_counter() - t0
        if dt < 60:
            pretty = f"{dt:.1f}s"
        elif dt < 3600:
            pretty = f"{dt / 60:.1f}min"
        else:
            pretty = f"{dt / 3600:.2f}h"
        print(f"[ done  ] {label} -- {pretty}")


def human_bytes(n: int) -> str:
    step = 1024.0
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < step:
            return f"{n:.1f}{unit}"
        n /= step
    return f"{n:.1f}PB"


def banner(text: str, char: str = "=", width: int = 62) -> str:
    return f"\n{char * width}\n {text}\n{char * width}"
