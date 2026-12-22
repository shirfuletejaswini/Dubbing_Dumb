"""Automated video dubbing: turn a YouTube video in any language into an English dub.

Usage:
    python dub.py "https://www.youtube.com/watch?v=..."
    python dub.py            # prompts for the URL
"""

import argparse
import os
import sys
from pathlib import Path

from dubber.config import Config
from dubber.pipeline import run
from dubber.utils import console


def parse_args() -> Config:
    p = argparse.ArgumentParser(description="Dub a YouTube video into English.")
    p.add_argument("url", nargs="?", help="YouTube video URL (prompted for if omitted)")
    p.add_argument("-o", "--output", type=Path, help="output .mp4 (default: output/<id>_en.mp4)")
    p.add_argument("--lang", dest="source_lang", help="source language code, e.g. de, fr, hi (default: auto)")
    p.add_argument("--translator", choices=["auto", "nllb", "indictrans2", "whisper"], default="auto")
    p.add_argument("--voice", help="force an edge-tts voice, e.g. en-US-BrianNeural")
    p.add_argument("--whisper-model", default=Config.whisper_model)
    p.add_argument("--no-separation", action="store_true", help="skip Demucs (faster, drops background music)")
    p.add_argument("--work-dir", type=Path, default=Config.work_root)
    p.add_argument("--force", action="store_true", help="recompute every stage, ignoring the cache")
    a = p.parse_args()

    url = a.url or input("YouTube URL: ").strip()
    if not url:
        p.error("a YouTube URL is required")
    return Config(url=url, output=a.output, source_lang=a.source_lang, translator=a.translator,
                  voice=a.voice, whisper_model=a.whisper_model, separate=not a.no_separation,
                  work_root=a.work_dir, force=a.force)


def main() -> int:
    cfg = parse_args()
    try:
        run(cfg)
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopped. Run the same command again to resume.")
        return 130
    except Exception as exc:
        console.print(f"[bold red]Error:[/] {exc}")
        raise
    return 0


if __name__ == "__main__":
    code = main()
    # Hugging Face's download client (hf-xet) can leave native threads that make
    # normal interpreter shutdown wait minutes. Every output is written and closed
    # by now, so flush and exit immediately.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
