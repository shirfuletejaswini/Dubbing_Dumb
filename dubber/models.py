"""Data passed between pipeline stages, plus JSON (de)serialisation for checkpoints."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Segment:
    start: float                 # seconds, in the original video
    end: float
    text: str                    # source-language transcript
    translation: str = ""        # English text
    tts_path: str = ""           # synthesized clip (before time-fitting)
    tts_duration: float = 0.0
    place_at: float = 0.0        # where the clip is placed in the final track
    tempo: float = 1.0           # ffmpeg atempo factor applied when mixing

    @property
    def duration(self) -> float:
        return self.end - self.start


def save_segments(segments: list[Segment], path: Path) -> None:
    path.write_text(json.dumps([asdict(s) for s in segments], ensure_ascii=False, indent=1))


def load_segments(path: Path) -> list[Segment]:
    return [Segment(**d) for d in json.loads(path.read_text())]
