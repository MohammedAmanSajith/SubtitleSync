"""Generate subtitle lines directly from WhisperX word-level segments."""

import pysrt

from modules.transcriber import WordSegment


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ms(seconds: float) -> pysrt.SubRipTime:
    return pysrt.SubRipTime(milliseconds=int(max(0.0, seconds) * 1000))


def _line_too_long(words: list[str], max_chars: int) -> bool:
    return len(" ".join(words)) > max_chars


# ---------------------------------------------------------------------------
# Word grouping → subtitle lines
# ---------------------------------------------------------------------------

def _group_words(
    word_segs: list[WordSegment],
    max_words: int = 8,
    max_chars: int = 42,
    max_duration_s: float = 4.0,
    gap_threshold_s: float = 0.8,
) -> list[tuple[float, float, str]]:
    """
    Group word segments into (start, end, text) subtitle lines.

    A new line is started when ANY of these conditions is met:
    - Word count reaches max_words
    - Character count exceeds max_chars
    - Duration of current group exceeds max_duration_s
    - Silence gap between words exceeds gap_threshold_s (natural sentence break)
    """
    lines: list[tuple[float, float, str]] = []
    group: list[WordSegment] = []

    for i, w in enumerate(word_segs):
        if not group:
            group.append(w)
            continue

        group_start = group[0]["start"]
        group_duration = w["end"] - group_start
        gap = w["start"] - group[-1]["end"]
        words_so_far = [g["word"] for g in group]

        should_break = (
            len(group) >= max_words
            or _line_too_long(words_so_far + [w["word"]], max_chars)
            or group_duration > max_duration_s
            or gap > gap_threshold_s
        )

        if should_break:
            lines.append((
                group[0]["start"],
                group[-1]["end"],
                " ".join(g["word"] for g in group),
            ))
            group = [w]
        else:
            group.append(w)

    # Flush remaining words
    if group:
        lines.append((
            group[0]["start"],
            group[-1]["end"],
            " ".join(g["word"] for g in group),
        ))

    return lines


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def generate(
    word_segs: list[WordSegment],
    output_path: str = "synced.srt",
    max_words: int = 8,
    max_chars: int = 42,
    max_duration_s: float = 4.0,
    gap_threshold_s: float = 0.8,
    progress_cb: callable = None,
) -> str:
    """
    Generate a subtitle file directly from word-level segments.
    No existing .srt needed — subtitles are built from scratch.

    Args:
        word_segs:       Word-level segments from WhisperX.
        output_path:     Where to save the .srt file.
        max_words:       Max words per subtitle line.
        max_chars:       Max characters per subtitle line.
        max_duration_s:  Max seconds a single subtitle stays on screen.
        gap_threshold_s: Silence gap that forces a new subtitle line.

    Returns:
        Path to the saved .srt file.
    """
    def log(msg: str) -> None:
        print(msg)
        if progress_cb:
            progress_cb(msg)

    if not word_segs:
        raise ValueError("word_segs is empty — no words to generate subtitles from.")

    log(f"[generator] Grouping {len(word_segs)} words into subtitle lines ...")

    lines = _group_words(word_segs, max_words, max_chars, max_duration_s, gap_threshold_s)
    log(f"[generator] Created {len(lines)} subtitle lines.")

    subs = pysrt.SubRipFile()
    for i, (start, end, text) in enumerate(lines, start=1):
        item = pysrt.SubRipItem(
            index=i,
            start=_ms(start),
            end=_ms(end),
            text=text,
        )
        subs.append(item)

    subs.save(output_path, encoding="utf-8")
    log(f"[generator] Saved → '{output_path}'")
    return output_path
