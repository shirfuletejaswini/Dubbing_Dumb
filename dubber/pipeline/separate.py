"""Stage 2: split the soundtrack into vocals and background (music, ambience) with Demucs.

Keeping the background lets the dub keep the original's music and energy, and
transcribing the isolated vocals makes Whisper more accurate.

Long videos are processed in chunks (with padding that is trimmed off afterwards,
so chunk edges don't click) and streamed to disk, so a 2-hour video fits in RAM.
"""

from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model

from dubber.config import Config
from dubber.utils import console, is_done


def _device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def separate_vocals(cfg: Config, audio: Path) -> tuple[Path, Path]:
    vocals_path = cfg.work_dir / "vocals.wav"
    background_path = cfg.work_dir / "background.wav"
    if is_done(vocals_path, cfg.force) and is_done(background_path, cfg.force):
        return vocals_path, background_path

    device = _device()
    model = get_model(cfg.demucs_model)
    model.eval().to(device)
    vocals_idx = model.sources.index("vocals")

    info = sf.info(str(audio))
    sr = info.samplerate
    if sr != model.samplerate:
        raise ValueError(f"Expected {model.samplerate} Hz audio, got {sr} Hz")

    chunk = cfg.demucs_chunk_seconds * sr
    pad = cfg.demucs_pad_seconds * sr
    total = info.frames
    n_chunks = (total + chunk - 1) // chunk
    console.print(f"  Demucs '{cfg.demucs_model}' on {device}, {n_chunks} chunk(s)")

    with sf.SoundFile(str(vocals_path), "w", sr, 2, subtype="PCM_16") as vocals_out, \
         sf.SoundFile(str(background_path), "w", sr, 2, subtype="PCM_16") as bg_out:
        for i in range(n_chunks):
            start = i * chunk
            stop = min(start + chunk, total)
            read_start = max(0, start - pad)
            read_stop = min(total, stop + pad)
            wav, _ = sf.read(str(audio), start=read_start, stop=read_stop,
                             dtype="float32", always_2d=True)
            sources = _separate_chunk(model, wav.T, device)  # (n_sources, 2, frames)

            # Trim the padding back off so chunks butt together cleanly.
            lo = start - read_start
            hi = lo + (stop - start)
            vocals = sources[vocals_idx, :, lo:hi]
            background = sources.sum(axis=0)[:, lo:hi] - vocals
            vocals_out.write(np.clip(vocals.T, -1, 1))
            bg_out.write(np.clip(background.T, -1, 1))
            console.print(f"  separated chunk {i + 1}/{n_chunks}")
    return vocals_path, background_path


def _separate_chunk(model, wav: np.ndarray, device: str) -> np.ndarray:
    tensor = torch.from_numpy(wav)
    ref = tensor.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    tensor = (tensor - mean) / std  # Demucs expects normalised input
    with torch.no_grad():
        try:
            out = apply_model(model, tensor[None], device=device, split=True, overlap=0.25, progress=False)
        except RuntimeError:
            if device == "cpu":
                raise
            # Some ops are not implemented on MPS for every torch version.
            console.print("  [yellow]MPS failed for this chunk, falling back to CPU")
            model.to("cpu")
            out = apply_model(model, tensor[None], device="cpu", split=True, overlap=0.25, progress=False)
    return (out[0] * std + mean).cpu().numpy()
