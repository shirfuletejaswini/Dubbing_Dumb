"""Stage 1: download the video with yt-dlp and extract audio tracks with ffmpeg."""

from pathlib import Path

import yt_dlp

from dubber.config import Config
from dubber.utils import console, is_done, run_ffmpeg


def get_video_id(url: str) -> str:
    """Resolve the URL to a stable id (used to name the cache folder)."""
    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True}) as ydl:
        info = ydl.extract_info(url, download=False)
    return info["id"]


def download_video(cfg: Config) -> Path:
    """Download the best mp4-compatible video+audio into the work folder."""
    target = cfg.work_dir / "source.mp4"
    if is_done(target, cfg.force):
        return target

    last_pct = {"value": -10}

    def hook(d: dict) -> None:
        if d["status"] == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate")
            if total:
                pct = int(d["downloaded_bytes"] * 100 / total)
                if pct >= last_pct["value"] + 10:  # print every 10%, not every chunk
                    last_pct["value"] = pct
                    console.print(f"  downloading {d.get('info_dict', {}).get('format_id', '')}: {pct}%")
        elif d["status"] == "finished":
            last_pct["value"] = -10

    opts = {
        # Prefer H.264 mp4 + m4a so the video stream can be copied without re-encoding.
        "format": "bv*[ext=mp4][vcodec^=avc1]+ba[ext=m4a]/bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b",
        "merge_output_format": "mp4",
        "outtmpl": str(cfg.work_dir / "source.%(ext)s"),
        "progress_hooks": [hook],
        "quiet": True,
        "noprogress": True,   # our hook prints cleaner 10% steps instead
        "no_warnings": True,
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(cfg.url, download=True)
        console.print(f"  title: [bold]{info.get('title')}[/]")
    if not target.exists():
        raise RuntimeError(f"Download finished but {target} is missing")
    return target


def extract_audio(cfg: Config, video: Path) -> Path:
    """Extract the full-quality stereo soundtrack (input for source separation)."""
    target = cfg.work_dir / "audio_full.wav"
    if not is_done(target, cfg.force):
        run_ffmpeg(["-i", str(video), "-vn", "-ac", "2", "-ar", str(cfg.sample_rate), str(target)])
    return target


def to_whisper_input(src: Path, target: Path, force: bool) -> Path:
    """Whisper expects 16 kHz mono."""
    if not is_done(target, force):
        run_ffmpeg(["-i", str(src), "-ac", "1", "-ar", "16000", str(target)])
    return target
