"""Stage 3: speech-to-text with Whisper (mlx-whisper, accelerated on Apple Silicon).

Returns timestamped segments in the source language. With the "whisper" translator,
Whisper translates straight to English here instead (task="translate").
"""

import json
from pathlib import Path

import mlx_whisper

from dubber.config import Config
from dubber.models import Segment
from dubber.utils import console, is_done


def transcribe(cfg: Config, audio_16k: Path, task: str = "transcribe") -> tuple[list[Segment], str]:
    """Return (segments, detected_language). Cached as JSON in the work folder."""
    cache = cfg.work_dir / f"whisper_{task}.json"
    if is_done(cache, cfg.force):
        data = json.loads(cache.read_text())
    else:
        model = cfg.whisper_translate_model if task == "translate" else cfg.whisper_model
        console.print(f"  model: {model}  task: {task}  language: {cfg.source_lang or 'auto-detect'}")
        result = mlx_whisper.transcribe(
            str(audio_16k),
            path_or_hf_repo=model,
            task=task,
            language=cfg.source_lang,
            verbose=False,                      # shows a progress bar
            word_timestamps=True,               # needed for hallucination_silence_threshold
            condition_on_previous_text=False,   # stops repetition loops on long videos
            hallucination_silence_threshold=2.0,
        )
        data = {
            "language": result["language"],
            "segments": [
                {k: s[k] for k in ("start", "end", "text", "no_speech_prob", "avg_logprob", "compression_ratio")}
                for s in result["segments"]
            ],
        }
        cache.write_text(json.dumps(data, ensure_ascii=False, indent=1))

    segments = [Segment(start=s["start"], end=s["end"], text=s["text"].strip())
                for s in data["segments"] if _is_real_speech(s)]
    segments = _drop_repeats(segments)
    console.print(f"  language: [bold]{data['language']}[/], {len(segments)} segments kept "
                  f"(of {len(data['segments'])})")
    return segments, data["language"]


def _is_real_speech(s: dict) -> bool:
    """Filter Whisper's typical hallucinations: silence 'speech' and looping text."""
    if not s["text"].strip():
        return False
    if s["no_speech_prob"] > 0.6 and s["avg_logprob"] < -1.0:
        return False
    if s["compression_ratio"] > 2.4:
        return False
    return s["end"] - s["start"] >= 0.2


def _drop_repeats(segments: list[Segment], max_run: int = 2) -> list[Segment]:
    """Drop runs of identical text longer than max_run (e.g. 'Thank you.' x 10)."""
    kept: list[Segment] = []
    run = 0
    for seg in segments:
        run = run + 1 if kept and seg.text == kept[-1].text else 1
        if run <= max_run:
            kept.append(seg)
    return kept
