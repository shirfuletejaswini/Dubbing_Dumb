"""Shared helpers: terminal output, stage timing, and ffmpeg wrappers."""

import json
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from rich.console import Console
from rich.table import Table

console = Console()


class StageTimer:
    """Times each pipeline stage and prints a summary table at the end."""

    def __init__(self) -> None:
        self.timings: list[tuple[str, float, bool]] = []
        self._start = time.perf_counter()

    @contextmanager
    def stage(self, number: int, total: int, name: str):
        console.rule(f"[bold cyan]Stage {number}/{total}: {name}")
        t0 = time.perf_counter()
        info = {"cached": False}
        yield info
        elapsed = time.perf_counter() - t0
        self.timings.append((name, elapsed, info["cached"]))
        note = " (cached)" if info["cached"] else ""
        console.print(f"[green]✓ {name} done in {fmt_duration(elapsed)}{note}")

    def summary(self, media_duration: float) -> None:
        total = time.perf_counter() - self._start
        table = Table(title="Processing time")
        table.add_column("Stage")
        table.add_column("Time", justify="right")
        for name, elapsed, cached in self.timings:
            table.add_row(name + (" (cached)" if cached else ""), fmt_duration(elapsed))
        table.add_row("[bold]Total", f"[bold]{fmt_duration(total)}")
        console.print(table)
        if media_duration:
            console.print(
                f"Video length {fmt_duration(media_duration)} → "
                f"processed at {media_duration / total:.2f}× real time"
            )


def fmt_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


def run_ffmpeg(args: list[str]) -> None:
    """Run ffmpeg quietly; raise with its stderr if it fails."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {' '.join(cmd)}\n{result.stderr}")


def media_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    return float(json.loads(out)["format"]["duration"])


def is_done(path: Path, force: bool) -> bool:
    """True if a stage's output already exists and we are allowed to reuse it."""
    return path.exists() and path.stat().st_size > 0 and not force
