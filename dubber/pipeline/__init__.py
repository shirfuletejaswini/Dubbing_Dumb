"""The dubbing pipeline: runs each stage in order, caching outputs in work/<video_id>/.

If a run crashes or is stopped, running the same URL again resumes from the last
finished stage.
"""

from pathlib import Path

from dubber.config import Config
from dubber.models import load_segments, save_segments
from dubber.pipeline import download, mix, segment, separate, timing, transcribe, translate, tts
from dubber.utils import StageTimer, console, is_done, media_duration

TOTAL_STAGES = 6


def run(cfg: Config) -> Path:
    timer = StageTimer()
    cfg.video_id = download.get_video_id(cfg.url)
    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    output = cfg.output or Path("output") / f"{cfg.video_id}_en.mp4"
    console.print(f"Video id [bold]{cfg.video_id}[/], work folder {cfg.work_dir}")

    with timer.stage(1, TOTAL_STAGES, "Download") as st:
        st["cached"] = is_done(cfg.work_dir / "audio_full.wav", cfg.force)
        video = download.download_video(cfg)
        audio = download.extract_audio(cfg, video)
        duration = media_duration(video)
        console.print(f"  duration {duration / 60:.1f} min")

    with timer.stage(2, TOTAL_STAGES, "Separate vocals / background") as st:
        if cfg.separate:
            st["cached"] = is_done(cfg.work_dir / "background.wav", cfg.force)
            vocals, background = separate.separate_vocals(cfg, audio)
        else:
            console.print("  skipped (--no-separation)")
            vocals, background = audio, None
        audio_16k = download.to_whisper_input(vocals, cfg.work_dir / "vocals_16k.wav", cfg.force)

    segments_file = cfg.work_dir / "segments.json"
    with timer.stage(3, TOTAL_STAGES, "Transcribe") as st:
        st["cached"] = is_done(segments_file, cfg.force)
        if not st["cached"]:
            task = "translate" if cfg.translator == "whisper" else "transcribe"
            segments, language = transcribe.transcribe(cfg, audio_16k, task=task)
            if task == "translate":
                for s in segments:
                    s.translation = s.text
            segments = segment.merge_segments(cfg, segments)
            console.print(f"  merged into {len(segments)} lines")

    with timer.stage(4, TOTAL_STAGES, "Translate") as st:
        st["cached"] = is_done(segments_file, cfg.force)
        if st["cached"]:
            segments = load_segments(segments_file)
        else:
            if cfg.translator != "whisper":
                name = translate.choose_translator(cfg, language)
                translate.translate_segments(cfg, segments, language, name)
            save_segments(segments, segments_file)
        _preview(segments)

    tts_file = cfg.work_dir / "segments_tts.json"
    with timer.stage(5, TOTAL_STAGES, "Synthesize English speech") as st:
        if is_done(tts_file, cfg.force):
            segments = load_segments(tts_file)  # keeps durations so finished clips are skipped
        voice = tts.pick_voice(cfg, vocals, segments)
        tts.synthesize_all(cfg, segments, voice)
        save_segments(segments, tts_file)

    with timer.stage(6, TOTAL_STAGES, "Time-fit, mix and mux"):
        timing.plan_timing(cfg, segments, duration)
        speech = mix.build_speech_track(cfg, segments, duration)
        mix.mux(cfg, video, speech, background, output)
        mix.write_srt(segments, output.with_suffix(".srt"))

    console.print(f"\n[bold green]Done![/] Dubbed video: [bold]{output}[/]")
    console.print(f"English subtitles: {output.with_suffix('.srt')}")
    timer.summary(duration)
    return output


def _preview(segments, n: int = 3) -> None:
    for s in segments[:n]:
        console.print(f"  [dim]{s.start:7.1f}s[/] {s.text[:70]}\n           → [italic]{s.translation[:70]}")
