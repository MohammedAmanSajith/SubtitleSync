"""Extract audio from video files using ffmpeg."""

import shutil
import subprocess
import sys
from pathlib import Path


def _try_install_ffmpeg() -> bool:
    """Attempt to install ffmpeg automatically. Returns True if successful."""
    if sys.platform == "win32" and shutil.which("winget"):
        print("[audio] Attempting auto-install via winget ...")
        r = subprocess.run(
            ["winget", "install", "--id", "Gyan.FFmpeg", "-e", "--silent"],
            capture_output=True, text=True,
        )
        return r.returncode == 0

    if sys.platform == "darwin" and shutil.which("brew"):
        print("[audio] Attempting auto-install via Homebrew ...")
        r = subprocess.run(["brew", "install", "ffmpeg"], capture_output=True, text=True)
        return r.returncode == 0

    return False


# Project-root directory (one level above this file)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_LOCAL_FFMPEG = _PROJECT_ROOT / "ffmpeg.exe"


def _ffmpeg_bin() -> str:
    """Return the ffmpeg executable path, preferring a local copy."""
    if _LOCAL_FFMPEG.exists():
        return str(_LOCAL_FFMPEG)
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    return ""


def check_ffmpeg() -> None:
    if _ffmpeg_bin():
        return

    print("[audio] ffmpeg not found on PATH or project folder.")
    installed = _try_install_ffmpeg()

    if installed and shutil.which("ffmpeg"):
        print("[audio] ffmpeg installed successfully.")
        return

    raise EnvironmentError(
        "ffmpeg is not installed or not on your PATH.\n"
        "  Quickest fix : drop ffmpeg.exe into the SubtitleSync folder\n"
        "  Download     : https://www.gyan.dev/ffmpeg/builds/ (ffmpeg-release-essentials.zip)\n"
        "  Windows PATH : winget install --id Gyan.FFmpeg -e\n"
        "  macOS        : brew install ffmpeg\n"
        "  Linux        : sudo apt install ffmpeg\n"
        "After installing, restart your terminal and re-run the command."
    )


def extract_audio(video_path: str, output_path: str = "audio.wav") -> str:
    """
    Extract mono 16kHz WAV audio from a video file.

    Args:
        video_path: Path to the input video (.mp4, .mkv, .avi, etc.)
        output_path: Destination path for the extracted WAV file.

    Returns:
        Path to the extracted audio file.
    """
    check_ffmpeg()

    if not Path(video_path).exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    print(f"[audio] Extracting audio from '{video_path}' → '{output_path}' ...")

    cmd = [
        _ffmpeg_bin(), "-y",
        "-i", video_path,
        "-ac", "1",          # mono
        "-ar", "16000",      # 16 kHz
        "-vn",               # no video
        output_path,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{result.stderr}")

    print(f"[audio] Audio saved to '{output_path}'")
    return output_path
