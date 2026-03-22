"""SubtitleSync — generate or sync subtitles using WhisperX word-level alignment."""

import argparse
import sys
import tempfile
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="subtitlesync",
        description="Generate accurate subtitles from a video using WhisperX word-level alignment.",
    )
    parser.add_argument("--video",   required=True,  help="Path to video file (.mp4, .mkv, .avi, .mov, .webm)")
    parser.add_argument("--output",  default="synced.srt", help="Output .srt path. Default: synced.srt")
    parser.add_argument("--model",   default="small", choices=["tiny", "base", "small", "medium", "large"],
                        help="Whisper model size. Default: small")
    parser.add_argument("--device",  default=None, choices=["cuda", "cpu"],
                        help="Device to run on. Default: auto-detect")
    parser.add_argument("--lang",    default=None, metavar="LANG",
                        help="Audio language ISO-639-1 code (e.g. 'en'). Default: auto-detect")
    parser.add_argument("--max-words",    type=int,   default=8,   help="Max words per subtitle line. Default: 8")
    parser.add_argument("--max-chars",    type=int,   default=42,  help="Max characters per subtitle line. Default: 42")
    parser.add_argument("--max-duration", type=float, default=4.0, help="Max seconds per subtitle line. Default: 4.0")
    parser.add_argument("--gap",          type=float, default=0.8, help="Silence gap (s) that breaks a line. Default: 0.8")
    return parser.parse_args()


def validate_inputs(video: str) -> None:
    supported = {".mp4", ".mkv", ".avi", ".mov", ".webm"}
    vp = Path(video)
    if not vp.exists():
        sys.exit(f"[error] Video file not found: {video}")
    if vp.suffix.lower() not in supported:
        sys.exit(f"[error] Unsupported video format '{vp.suffix}'. Supported: {supported}")


def main() -> None:
    args = parse_args()
    validate_inputs(args.video)

    from modules.audio_extractor import extract_audio
    from modules.transcriber import transcribe
    from modules.aligner import generate

    print(f"\n{'='*52}")
    print(f"  SubtitleSync  (auto-generate from audio)")
    print(f"  Video    : {args.video}")
    print(f"  Model    : {args.model}")
    print(f"  Device   : {args.device or 'auto-detect'}")
    print(f"  Lang     : {args.lang or 'auto-detect'}")
    print(f"  Output   : {args.output}")
    print(f"  Max words: {args.max_words}  Max chars: {args.max_chars}")
    print(f"  Max dur  : {args.max_duration}s  Gap break: {args.gap}s")
    print(f"{'='*52}\n")

    with tempfile.TemporaryDirectory() as tmp_dir:
        audio_path = str(Path(tmp_dir) / "audio.wav")

        try:
            extract_audio(args.video, audio_path)
        except (EnvironmentError, RuntimeError) as e:
            sys.exit(f"[error] Audio extraction failed: {e}")

        try:
            word_segs = transcribe(
                audio_path,
                model_name=args.model,
                device=args.device,
                language=args.lang,
            )
        except Exception as e:
            sys.exit(f"[error] Transcription failed: {e}")

    if not word_segs:
        sys.exit("[error] No aligned words produced. Check audio/video file.")

    try:
        output = generate(
            word_segs,
            output_path=args.output,
            max_words=args.max_words,
            max_chars=args.max_chars,
            max_duration_s=args.max_duration,
            gap_threshold_s=args.gap,
        )
    except Exception as e:
        sys.exit(f"[error] Subtitle generation failed: {e}")

    print(f"\n[done] '{output}'")


if __name__ == "__main__":
    main()
