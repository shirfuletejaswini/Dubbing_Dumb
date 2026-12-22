"""Stage 6: decide where each dubbed clip goes and how much to speed it up.

Rules, in order of preference (each one sounds less natural than the one before):
  1. Start the line exactly where the original line started.
  2. If it runs long, let it use the silence before the next line.
  3. If it still doesn't fit, speed it up with atempo (capped at cfg.max_atempo).
  4. If even that isn't enough, let it overrun and push the next line back a little.
     The drift goes away at the next pause.
Short clips are never slowed down; a slowed voice sounds drunk, so silence is better.
"""

from dubber.config import Config
from dubber.models import Segment
from dubber.utils import console


def plan_timing(cfg: Config, segments: list[Segment], total_duration: float) -> None:
    cursor = 0.0
    sped_up = overrun = 0
    max_drift = 0.0
    for i, seg in enumerate(segments):
        if not seg.tts_duration:
            continue
        place = max(seg.start, cursor)
        next_start = segments[i + 1].start if i + 1 < len(segments) else total_duration
        available = max(next_start - place - cfg.min_gap, 0.1)

        tempo = 1.0
        if seg.tts_duration > available:
            tempo = min(cfg.max_atempo, seg.tts_duration / available)
            sped_up += 1
        length = seg.tts_duration / tempo
        if length > available + 0.01:
            overrun += 1

        seg.place_at, seg.tempo = place, tempo
        max_drift = max(max_drift, place - seg.start)
        cursor = place + length + cfg.min_gap

    console.print(f"  {len(segments)} lines: {sped_up} sped up, {overrun} overran their slot, "
                  f"max drift {max_drift:.2f}s")
