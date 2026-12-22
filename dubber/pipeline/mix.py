"""Stage 7: build the English speech track, mix it over the background, mux into the video.

The speech track is assembled in a disk-backed numpy buffer (np.memmap), so a
2-hour track doesn't need gigabytes of RAM. The video stream is copied as is
(`-c:v copy`), so the picture is never re-encoded.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from dubber.config import Config
from dubber.models import Segment
from dubber.utils import console, run_ffmpeg


def build_speech_track(cfg: Config, segments: list[Segment], total_duration: float) -> Path:
    sr = cfg.sample_rate
    fitted_dir = cfg.work_dir / "fitted"
    fitted_dir.mkdir(exist_ok=True)
    clips = [s for s in segments if s.tts_duration]

    # Decode + time-stretch every clip in parallel (each is a small ffmpeg process).
    def fit(seg: Segment) -> Path:
        out = fitted_dir / (Path(seg.tts_path).stem + ".wav")
        filters = f"atempo={seg.tempo:.4f}" if abs(seg.tempo - 1) > 1e-3 else "anull"
        run_ffmpeg(["-i", seg.tts_path, "-filter:a", filters, "-ac", "1", "-ar", str(sr), str(out)])
        return out

    with ThreadPoolExecutor(max_workers=8) as pool:
        fitted = list(pool.map(fit, clips))

    n_samples = int((total_duration + 5) * sr)
    buffer_path = cfg.work_dir / "speech.f32"
    track = np.memmap(buffer_path, dtype=np.float32, mode="w+", shape=(n_samples,))
    for seg, path in zip(clips, fitted):
        audio, _ = sf.read(str(path), dtype="float32")
        start = int(seg.place_at * sr)
        end = min(start + len(audio), n_samples)
        track[start:end] += audio[: end - start]

    speech_path = cfg.work_dir / "speech_en.wav"
    track = track[: int(total_duration * sr)]
    with sf.SoundFile(str(speech_path), "w", sr, 1, subtype="PCM_16") as f:
        step = sr * 60
        for i in range(0, len(track), step):  # write in 1-minute blocks
            f.write(np.clip(track[i:i + step] * cfg.speech_gain, -1, 1))
    del track
    buffer_path.unlink(missing_ok=True)
    console.print(f"  assembled {len(clips)} clips into {speech_path.name}")
    return speech_path


def mux(cfg: Config, video: Path, speech: Path, background: Path | None, output: Path) -> None:
    """Mix speech + background and replace the video's audio, copying the video stream."""
    output.parent.mkdir(parents=True, exist_ok=True)
    args = ["-i", str(video), "-i", str(speech)]
    if background:
        args += ["-i", str(background)]
        graph = (f"[1:a]aformat=channel_layouts=stereo[s];"
                 f"[2:a]volume={cfg.background_gain}[b];"
                 f"[s][b]amix=inputs=2:normalize=0:duration=first,alimiter=limit=0.95[out]")
    else:
        graph = "[1:a]aformat=channel_layouts=stereo,alimiter=limit=0.95[out]"
    args += ["-filter_complex", graph, "-map", "0:v:0", "-map", "[out]",
             "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
             "-metadata:s:a:0", "language=eng", "-movflags", "+faststart", str(output)]
    run_ffmpeg(args)


def write_srt(segments: list[Segment], path: Path) -> None:
    """English subtitles timed to where each dubbed line actually plays."""
    def ts(t: float) -> str:
        ms = int(round(t * 1000))
        h, ms = divmod(ms, 3_600_000)
        m, ms = divmod(ms, 60_000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    lines = []
    for n, seg in enumerate((s for s in segments if s.tts_duration), 1):
        end = seg.place_at + seg.tts_duration / seg.tempo
        lines += [str(n), f"{ts(seg.place_at)} --> {ts(end)}", seg.translation, ""]
    path.write_text("\n".join(lines), encoding="utf-8")
