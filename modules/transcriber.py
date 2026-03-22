"""Transcribe audio and produce word-level timestamps using WhisperX."""

from pathlib import Path
from typing import TypedDict

import torch
import whisperx


class WordSegment(TypedDict):
    word: str
    start: float
    end: float


def transcribe(
    audio_path: str,
    model_name: str = "small",
    device: str | None = None,
    language: str | None = None,
    translate: bool = False,
    progress_cb: callable = None,
) -> tuple[list[WordSegment], str]:
    """
    Transcribe audio with WhisperX and return word-level timestamps.

    Args:
        audio_path:   Path to the WAV audio file.
        model_name:   Whisper model size.
        device:       'cuda' or 'cpu'. Auto-detected if None.
        language:     Source language ISO-639-1 code. None = auto-detect.
        translate:    If True, translate output to English.
        progress_cb:  Optional callback(message: str) for progress updates.

    Returns:
        Tuple of (list[WordSegment], detected_language)
    """
    def log(msg: str) -> None:
        print(msg)
        if progress_cb:
            progress_cb(msg)

    if not Path(audio_path).exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    gpu_name = f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""
    log(f"[transcriber] Device: {device.upper()}{gpu_name}")

    compute_type = "float16" if device == "cuda" else "int8"
    task = "translate" if translate else "transcribe"

    # ── Step 1: Transcribe ──────────────────────────────────────────────────
    log(f"[transcriber] Loading WhisperX model '{model_name}' ...")
    model = whisperx.load_model(
        model_name,
        device=device,
        compute_type=compute_type,
        language=language,
        # Improve number recognition: lower threshold catches more speech
        asr_options={
            "word_timestamps": False,
            "no_speech_threshold": 0.3,
            "hallucination_silence_threshold": 0.5,
        },
    )

    log(f"[transcriber] Transcribing audio ...")
    audio = whisperx.load_audio(audio_path)
    result = model.transcribe(audio, batch_size=16 if device == "cuda" else 4, task=task)

    detected_lang = result.get("language", language or "en")
    # For translation, alignment must use English model
    align_lang = "en" if translate else detected_lang
    log(f"[transcriber] Detected language: {detected_lang}" + (" → translating to English" if translate else ""))
    log(f"[transcriber] Got {len(result['segments'])} segments — running word alignment ...")

    # ── Step 2: Word-level alignment ────────────────────────────────────────
    align_model, align_metadata = whisperx.load_align_model(
        language_code=align_lang,
        device=device,
    )
    aligned = whisperx.align(
        result["segments"],
        align_model,
        align_metadata,
        audio,
        device=device,
        return_char_alignments=False,
    )

    # ── Step 3: Flatten to word list ────────────────────────────────────────
    words: list[WordSegment] = []
    for seg in aligned["segments"]:
        for w in seg.get("words", []):
            if "start" in w and "end" in w and w["word"].strip():
                words.append({
                    "word": w["word"].strip(),
                    "start": float(w["start"]),
                    "end": float(w["end"]),
                })

    log(f"[transcriber] Extracted {len(words)} aligned words.")
    return words, detected_lang
