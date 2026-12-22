# Automated Video Dubbing

Turns a YouTube video in any language (German, French, Hindi, …) into an English-dubbed
version: same video, original music and ambience kept, natural English voice, each line
timed to the original. Fully free and runs locally on an Apple Silicon Mac. The only
network calls are the YouTube download and Microsoft's free edge-tts voices.

```bash
python dub.py "https://www.youtube.com/watch?v=..."
```

Output: `output/<video_id>_en.mp4`, plus English subtitles `output/<video_id>_en.srt`.

## Setup

```bash
brew install python@3.12 ffmpeg
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Models (~4 GB) download automatically on the first run and are cached.

### Options

| Flag | Purpose |
|---|---|
| `--lang de` | Skip language auto-detection |
| `--translator auto\|nllb\|indictrans2\|whisper` | Choose the translation engine (default `auto`) |
| `--voice en-US-BrianNeural` | Force a voice (`edge-tts --list-voices`) |
| `--no-separation` | Skip Demucs: faster, but the background music is dropped |
| `--force` | Recompute every stage, ignoring the cache |
| `-o out.mp4` | Output path |

## Architecture

```
YouTube URL
  │
  ├─ 1. Download     yt-dlp → source.mp4, ffmpeg → 44.1 kHz stereo wav
  ├─ 2. Separate     Demucs htdemucs → vocals.wav + background.wav
  ├─ 3. Transcribe   Whisper large-v3-turbo (mlx, Apple GPU) on the vocals → timestamped lines
  │                  + hallucination filtering + merging fragments into sentences
  ├─ 4. Translate    NLLB-200 (or IndicTrans2 for Indian languages) → English per line
  ├─ 5. Synthesize   edge-tts neural voice, chosen by the speaker's pitch;
  │                  lines too long for their slot are re-spoken faster
  ├─ 6. Time-fit     place each line at its original timestamp, borrow following
  │                  silence, then ffmpeg atempo (≤1.25×) for what is left
  └─ 7. Mix + mux    speech + background → AAC; video stream copied (no re-encode)
```

| File | Responsibility |
|---|---|
| `dub.py` | CLI entry point |
| `dubber/config.py` | Every tunable value, in one place |
| `dubber/models.py` | `Segment`, the data passed between stages, plus JSON checkpoints |
| `dubber/pipeline/__init__.py` | Runs the stages in order, with caching and timing |
| `dubber/pipeline/download.py` | yt-dlp download, audio extraction |
| `dubber/pipeline/separate.py` | Demucs, chunked for long videos |
| `dubber/pipeline/transcribe.py` | Whisper and hallucination filters |
| `dubber/pipeline/segment.py` | Merging fragments into sentence-sized lines |
| `dubber/pipeline/translate.py` | NLLB / IndicTrans2 translators |
| `dubber/pipeline/tts.py` | Voice selection and parallel edge-tts |
| `dubber/pipeline/timing.py` | Where each clip goes and how fast it plays |
| `dubber/pipeline/mix.py` | Assembling the speech track, mixing, muxing, SRT |

## Key decisions

**Separate vocals from background (Demucs).** Swapping out the whole audio track loses
the music and ambience, which carry much of a video's energy. Demucs splits the
soundtrack, so the English voice sits on top of the original background. It also helps
transcription, because Whisper hears clean vocals with no music under them.

**Transcribe and translate as separate steps.** Whisper's built-in `task="translate"` is
quick but often stiff. Getting the source-language transcript first means a dedicated
translation model can work on whole sentences. NLLB-200 covers ~200 languages.
IndicTrans2 is supported for Hindi and other Indian languages, but it is gated on
Hugging Face. To use it, accept its licence, run `hf auth login` and
`pip install IndicTransToolkit`; `auto` mode then switches to it. Whisper-translate is
still available as `--translator whisper`.

**Merge Whisper's fragments into sentences.** Whisper often splits mid-sentence.
Neighbouring segments that are less than 0.4 s apart, don't end a sentence, and stay
under 12 s together are merged, so both the translator and the voice get complete
thoughts.

**Filter hallucinations.** On music or silence Whisper can invent text or loop on
"Thank you." Segments with high no-speech probability, high compression ratio, or runs
of repeats are dropped. `condition_on_previous_text=False` stops repetition loops from
spreading through a long video.

**Timing that sounds natural (in order of preference):**
1. Start each line exactly where the original line started.
2. Let a long line use the silence before the next line.
3. Re-synthesize it faster with edge-tts's own `rate` (up to +35%). This sounds much
   better than stretching the audio afterwards.
4. Use ffmpeg `atempo` for whatever is left (capped at 1.25×).
5. If it still doesn't fit, let it overrun and push the next line back slightly. The
   drift disappears at the next pause.

Short lines are never slowed down, because slowed speech sounds unnatural; silence
fills the gap instead.

**Voice matching.** The median pitch of the original speaker (librosa YIN on sampled
segments) picks a male (`AndrewNeural`) or female (`AvaNeural`) conversational voice.

**Built for 2-hour videos:**
- *Checkpoints:* every stage caches its output in `work/<video_id>/`. If a run crashes
  or is stopped, running the same command resumes from the last finished stage, and
  finished TTS clips are kept.
- *Bounded memory:* Demucs runs in 10-minute chunks with 5 s of padding trimmed off each
  edge (no clicks at chunk joins), streamed to disk. The speech track is assembled in a
  disk-backed `np.memmap`.
- *Speed:* Whisper runs on the Apple GPU via MLX, Demucs and NLLB on MPS, and TTS
  requests run 8 at a time.
- *No video re-encode:* `-c:v copy` keeps the original picture quality and makes muxing
  take seconds.

## Results

| Video | Language | Length | Processing time | Speed |
|---|---|---|---|---|
| [Lina und der sprechende Baum](https://www.youtube.com/watch?v=cjRC-OixQDk) (test) | German | 3m 19s | 0m 40s | 5.0× real time |
| [Die Lüge der Selbstoptimierung (Terra X)](https://www.youtube.com/watch?v=0T4UdYQTfL0) | German | 28m 47s | 7m 25s (5m 48s excluding download) | 3.9× real time |
| [L'histoire complète des civilisations humaines](https://www.youtube.com/watch?v=SCBFBXJlPoo) | French | 2h 08m 29s | 38m 19s (30m 04s excluding download) | 3.4× real time |

Measured on an Apple M5 MacBook with 16 GB RAM and models already cached. The first ever
run also downloads ~4 GB of models.

## Limitations and next steps

- **One voice per video.** There is no speaker diarization yet, so a multi-speaker video
  is dubbed with a single voice. The next step is pyannote.audio diarization, giving
  each speaker their own pitch-matched voice, or Coqui XTTS voice cloning.
- **NLLB translates sentence by sentence**, without wider context, so pronouns or terms
  that depend on earlier sentences can come out wrong.
- **Hinglish / code-switched speech** is transcribed as the dominant language. English
  phrases pass through translation mostly unchanged, which is usually fine.
- **mlx-whisper needs Apple Silicon.** On other machines, swap `transcribe.py` to
  `faster-whisper` (same segment output).
