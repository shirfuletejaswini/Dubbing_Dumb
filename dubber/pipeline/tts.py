"""Stage 5: synthesize English speech per line with edge-tts (free Microsoft neural voices).

Voice choice: the speaker's median pitch picks a male or female voice.
Fitting: if a line comes out longer than its slot, we re-synthesize it faster
using edge-tts's own rate control, which sounds far more natural than
stretching the audio afterwards. ffmpeg's atempo only handles what is left.
"""

import asyncio
import math
from pathlib import Path

import edge_tts
import librosa
import numpy as np

from dubber.config import Config
from dubber.models import Segment
from dubber.utils import console, media_duration


def pick_voice(cfg: Config, vocals: Path, segments: list[Segment]) -> str:
    if cfg.voice:
        return cfg.voice
    f0 = estimate_pitch(vocals, segments)
    voice = cfg.male_voice if f0 < cfg.male_pitch_threshold_hz else cfg.female_voice
    console.print(f"  median speaker pitch ≈ {f0:.0f} Hz → voice [bold]{voice}[/]")
    return voice


def estimate_pitch(vocals: Path, segments: list[Segment], samples: int = 40) -> float:
    """Median F0 over a spread of speech segments (reading only those bits of the file)."""
    if not segments:
        return 0.0
    picks = segments[:: max(1, len(segments) // samples)][:samples]
    pitches = []
    for seg in picks:
        y, sr = librosa.load(str(vocals), sr=16000, mono=True,
                             offset=seg.start, duration=min(seg.duration, 8.0))
        if len(y) < 2048:
            continue
        f0 = librosa.yin(y, fmin=65, fmax=400, sr=sr)
        rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
        n = min(len(f0), len(rms))
        voiced = f0[:n][rms[:n] > np.percentile(rms[:n], 50)]  # loudest half = voiced frames
        pitches.extend(voiced.tolist())
    return float(np.median(pitches)) if pitches else 0.0


def synthesize_all(cfg: Config, segments: list[Segment], voice: str) -> None:
    """Create one mp3 per segment, in parallel. Skips clips that already exist."""
    out_dir = cfg.work_dir / "tts"
    out_dir.mkdir(exist_ok=True)
    asyncio.run(_synthesize_all(cfg, segments, voice, out_dir))


async def _synthesize_all(cfg: Config, segments: list[Segment], voice: str, out_dir: Path) -> None:
    sem = asyncio.Semaphore(cfg.tts_concurrency)
    done = 0
    total = len(segments)

    async def worker(i: int, seg: Segment) -> None:
        nonlocal done
        async with sem:
            await _synthesize_segment(cfg, seg, segments, i, voice, out_dir)
        done += 1
        if done == total or done % 50 == 0:
            console.print(f"  synthesized {done}/{total}")

    await asyncio.gather(*(worker(i, s) for i, s in enumerate(segments)))


def slot_length(segments: list[Segment], i: int, min_gap: float) -> float:
    """Time available for line i: until the next line starts (silence can be borrowed)."""
    seg = segments[i]
    if i + 1 < len(segments):
        return max(seg.duration, segments[i + 1].start - seg.start - min_gap)
    return seg.duration + 1.0


async def _synthesize_segment(cfg: Config, seg: Segment, segments: list[Segment], i: int,
                              voice: str, out_dir: Path) -> None:
    path = out_dir / f"{i:05d}.mp3"
    seg.tts_path = str(path)
    if not seg.translation:
        seg.tts_path, seg.tts_duration = "", 0.0
        return
    if path.exists() and path.stat().st_size > 0 and not cfg.force and seg.tts_duration > 0:
        return

    await _tts(seg.translation, voice, "+0%", path)
    duration = await asyncio.to_thread(media_duration, path)
    slot = slot_length(segments, i, cfg.min_gap)
    if duration > slot * 1.05:
        # Re-synthesize faster; edge-tts rate is a percentage of normal speed.
        rate = min(cfg.tts_max_rate_pct, math.ceil((duration / slot - 1) * 100))
        await _tts(seg.translation, voice, f"+{rate}%", path)
        duration = await asyncio.to_thread(media_duration, path)
    seg.tts_duration = duration


async def _tts(text: str, voice: str, rate: str, path: Path, retries: int = 4) -> None:
    for attempt in range(retries):
        try:
            await edge_tts.Communicate(text, voice, rate=rate).save(str(path))
            return
        except Exception as exc:  # network hiccups / rate limiting
            if attempt == retries - 1:
                raise RuntimeError(f"edge-tts failed for: {text[:60]!r}") from exc
            await asyncio.sleep(2 ** attempt)
