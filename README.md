# SubtitleSync

Automatically generate `.srt` subtitle files from any video using local speech recognition (WhisperX). No paid APIs required.

---

## How It Works

1. Extracts audio from the video via **ffmpeg** (mono, 16 kHz WAV).
2. Transcribes the audio with **WhisperX** (runs locally) with word-level timestamps.
3. Groups words into subtitle lines based on word count, character limit, duration, and silence gaps.
4. Saves the result as a `.srt` file.

---

## Requirements

- Python 3.10+
- [ffmpeg](https://ffmpeg.org/download.html) installed and available on your `PATH`
- NVIDIA GPU recommended (CUDA 12.1) — CPU mode also supported

---

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/MohammedAmanSajith/SubtitleSync.git
cd SubtitleSync

# 2. Create and activate a virtual environment
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

# 3. Install PyTorch with CUDA (RTX 30xx / 40xx)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 4. Install WhisperX
pip install git+https://github.com/m-bain/whisperX.git

# 5. Install remaining dependencies
pip install -r requirements.txt
```

> **Note:** WhisperX downloads model weights on first run — requires an internet connection.

> **PyTorch conflict:** WhisperX may overwrite your CUDA PyTorch with a CPU-only build. If that happens, re-run step 3 after step 4.

---

## Usage

### Web App (recommended)

```bash
python app.py
```

Then open [http://localhost:5000](http://localhost:5000) in your browser.

- Drag and drop a video file
- Choose model, device, and language
- Click **Generate** and watch live progress
- Download the `.srt` file when done

### CLI

```bash
python main.py --video movie.mp4
```

#### All Options

| Flag | Default | Description |
|------|---------|-------------|
| `--video` | *(required)* | Path to video file (`.mp4`, `.mkv`, `.avi`, `.mov`, `.webm`) |
| `--output` | `synced.srt` | Output path for the subtitle file |
| `--model` | `small` | Whisper model: `tiny` / `base` / `small` / `medium` / `large` |
| `--device` | auto-detect | `cuda` or `cpu` |
| `--lang` | auto-detect | Language code e.g. `en`, `fr`, `de` |
| `--max-words` | `8` | Max words per subtitle line |
| `--max-chars` | `42` | Max characters per subtitle line |
| `--max-duration` | `4.0` | Max seconds per subtitle line |
| `--gap` | `0.8` | Silence gap (seconds) that forces a line break |

#### Examples

```bash
# Basic usage
python main.py --video movie.mp4

# Force CUDA, English, small model
python main.py --video movie.mp4 --device cuda --lang en --model small

# Custom output path
python main.py --video movie.mp4 --output movie_subtitles.srt

# Looser line grouping
python main.py --video movie.mp4 --max-words 12 --gap 1.2
```

---

## Project Structure

```
SubtitleSync/
├── app.py                     # Flask web app
├── main.py                    # CLI entry point
├── requirements.txt
├── README.md
├── templates/
│   └── index.html             # Web UI
└── modules/
    ├── __init__.py
    ├── audio_extractor.py     # ffmpeg audio extraction
    ├── transcriber.py         # WhisperX transcription + word alignment
    └── aligner.py             # Word grouping → subtitle lines
```

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `ffmpeg not found` | Install ffmpeg and add it to your system PATH |
| Model download fails | Check internet connection on first run |
| Running on CPU (slow) | Install PyTorch with CUDA (see setup step 3) |
| Poor subtitle quality | Try a larger `--model` (e.g. `medium` or `large`) |
| `UnicodeDecodeError` | Ensure video path has no special characters |
