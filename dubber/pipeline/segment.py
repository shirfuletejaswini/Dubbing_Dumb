"""Merge Whisper's fragments into sentence-sized lines.

Whisper often cuts mid-sentence. Translating fragments gives broken English and
choppy TTS, so we join neighbours that are close in time and don't end a sentence.
"""

from dubber.config import Config
from dubber.models import Segment

SENTENCE_END = (".", "!", "?", "…", "।", "॥", "。", "؟", '"', "»")


def merge_segments(cfg: Config, segments: list[Segment]) -> list[Segment]:
    merged: list[Segment] = []
    for seg in segments:
        if merged and _should_merge(cfg, merged[-1], seg):
            prev = merged[-1]
            prev.end = seg.end
            prev.text = f"{prev.text} {seg.text}"
            prev.translation = f"{prev.translation} {seg.translation}".strip()
        else:
            merged.append(Segment(start=seg.start, end=seg.end, text=seg.text,
                                  translation=seg.translation))
    return merged


def _should_merge(cfg: Config, prev: Segment, seg: Segment) -> bool:
    gap = seg.start - prev.end
    too_long = seg.end - prev.start > cfg.merge_max_duration
    ends_sentence = prev.text.rstrip().endswith(SENTENCE_END)
    return gap < cfg.merge_max_gap and not too_long and not ends_sentence
