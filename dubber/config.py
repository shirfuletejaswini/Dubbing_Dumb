"""Central configuration for the dubbing pipeline.

Every tunable lives here so the pipeline modules stay free of magic numbers.
"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    url: str
    output: Path | None = None           # final .mp4; defaults to output/<video_id>_en.mp4
    work_root: Path = Path("work")       # per-video cache folder lives under here
    force: bool = False                  # ignore cached stage outputs and recompute

    # --- Transcription (mlx-whisper, runs on the Apple GPU) ---
    whisper_model: str = "mlx-community/whisper-large-v3-turbo"
    # Turbo is not trained for translation, so task="translate" needs the full model.
    whisper_translate_model: str = "mlx-community/whisper-large-v3-mlx"
    source_lang: str | None = None       # ISO code like "de"; None = auto-detect

    # --- Segment merging ---
    merge_max_gap: float = 0.4           # merge segments closer than this (seconds)
    merge_max_duration: float = 12.0     # ...as long as the result stays shorter than this

    # --- Translation ---
    translator: str = "auto"             # auto | nllb | indictrans2 | whisper
    nllb_model: str = "facebook/nllb-200-distilled-600M"
    indictrans2_model: str = "ai4bharat/indictrans2-indic-en-dist-200M"
    translate_batch_size: int = 16

    # --- Source separation (Demucs) ---
    separate: bool = True                # keep music/ambience under the dub
    demucs_model: str = "htdemucs"
    demucs_chunk_seconds: int = 600      # process long audio in chunks to bound RAM
    demucs_pad_seconds: int = 5          # context on each chunk edge, trimmed afterwards

    # --- Speech synthesis (edge-tts) ---
    voice: str | None = None             # force a voice; None = pick by speaker pitch
    male_voice: str = "en-US-AndrewNeural"
    female_voice: str = "en-US-AvaNeural"
    male_pitch_threshold_hz: float = 165.0
    tts_concurrency: int = 8
    tts_max_rate_pct: int = 35           # edge-tts may speak up to +35% faster to fit

    # --- Timing ---
    max_atempo: float = 1.25             # extra ffmpeg speed-up after the TTS rate
    min_gap: float = 0.05                # silence kept between consecutive lines

    # --- Mixing ---
    sample_rate: int = 44100
    background_gain: float = 0.9
    speech_gain: float = 1.0

    video_id: str = field(default="", init=False)

    @property
    def work_dir(self) -> Path:
        return self.work_root / self.video_id
