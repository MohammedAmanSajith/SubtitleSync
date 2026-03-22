"""Subtitle Generator — Flask web application."""

import json
import os
import queue
import tempfile
import threading
import uuid
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request, send_file

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024 * 1024  # 4 GB
app.config["REQUEST_TIMEOUT"] = 600  # 10 min for large uploads

UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

SUPPORTED_VIDEO = {".mp4", ".mkv", ".avi", ".mov", ".webm"}

# job_id → {"status": str, "queue": Queue, "output": str | None, "error": str | None}
_jobs: dict[str, dict] = {}


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


# upload_id → list of received chunk indices
_chunks: dict[str, dict] = {}


@app.route("/upload_chunk", methods=["POST"])
def upload_chunk():
    upload_id   = request.form["upload_id"]
    chunk_index = int(request.form["chunk_index"])
    total       = int(request.form["total_chunks"])
    filename    = request.form["filename"]
    chunk_data  = request.files["chunk"].read()

    chunk_path = UPLOAD_DIR / f"{upload_id}.part{chunk_index}"
    chunk_path.write_bytes(chunk_data)

    if upload_id not in _chunks:
        _chunks[upload_id] = {"total": total, "filename": filename, "received": set()}
    _chunks[upload_id]["received"].add(chunk_index)

    return jsonify({"ok": True})


@app.route("/generate", methods=["POST"])
def generate():
    upload_id = request.form.get("upload_id")
    filename  = request.form.get("filename", "video.mp4")

    if not upload_id or upload_id not in _chunks:
        return jsonify({"error": "Upload not found. Please re-upload the file."}), 400

    info = _chunks[upload_id]
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_VIDEO:
        return jsonify({"error": f"Unsupported format '{suffix}'."}), 400

    # Reassemble chunks
    video_path = UPLOAD_DIR / f"{upload_id}{suffix}"
    with open(video_path, "wb") as out:
        for i in range(info["total"]):
            part = UPLOAD_DIR / f"{upload_id}.part{i}"
            out.write(part.read_bytes())
            part.unlink()
    del _chunks[upload_id]

    model      = request.form.get("model", "small")
    device     = request.form.get("device", "auto")
    src_lang   = request.form.get("src_lang", "").strip() or None
    translate  = request.form.get("translate", "false") == "true"
    max_words  = int(request.form.get("max_words", 8))
    gap        = float(request.form.get("gap", 0.8))

    job_id = str(uuid.uuid4())

    q: queue.Queue = queue.Queue()
    _jobs[job_id] = {"status": "running", "queue": q, "output": None, "error": None}

    thread = threading.Thread(
        target=_run_job,
        args=(job_id, str(video_path), model, device, src_lang, translate, max_words, gap),
        daemon=True,
    )
    thread.start()

    return jsonify({"job_id": job_id})


@app.route("/progress/<job_id>")
def progress(job_id: str):
    """Server-Sent Events stream for job progress."""
    if job_id not in _jobs:
        return Response("data: {\"error\": \"Job not found\"}\n\n", mimetype="text/event-stream")

    def stream():
        q = _jobs[job_id]["queue"]
        while True:
            try:
                msg = q.get(timeout=60)
                yield f"data: {json.dumps(msg)}\n\n"
                if msg.get("type") in ("done", "error"):
                    break
            except queue.Empty:
                yield "data: {\"type\": \"ping\"}\n\n"

    return Response(stream(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route("/download/<job_id>")
def download(job_id: str):
    job = _jobs.get(job_id)
    if not job or not job["output"]:
        return jsonify({"error": "File not ready."}), 404
    return send_file(job["output"], as_attachment=True, download_name="subtitles.srt")


# ---------------------------------------------------------------------------
# Background job
# ---------------------------------------------------------------------------

def _run_job(
    job_id: str,
    video_path: str,
    model: str,
    device: str,
    src_lang: str | None,
    translate: bool,
    max_words: int,
    gap: float,
) -> None:
    q = _jobs[job_id]["queue"]

    def cb(msg: str) -> None:
        q.put({"type": "log", "message": msg})

    try:
        from modules.audio_extractor import extract_audio
        from modules.transcriber import transcribe
        from modules.aligner import generate

        with tempfile.TemporaryDirectory() as tmp:
            audio_path = str(Path(tmp) / "audio.wav")

            cb("[audio] Extracting audio from video ...")
            extract_audio(video_path, audio_path)

            resolved_device = None if device == "auto" else device
            word_segs, detected_lang = transcribe(
                audio_path,
                model_name=model,
                device=resolved_device,
                language=src_lang,
                translate=translate,
                progress_cb=cb,
            )

        output_path = str(OUTPUT_DIR / f"{job_id}.srt")
        generate(
            word_segs,
            output_path=output_path,
            max_words=max_words,
            gap_threshold_s=gap,
            progress_cb=cb,
        )

        _jobs[job_id]["output"] = output_path
        _jobs[job_id]["status"] = "done"
        q.put({"type": "done", "detected_lang": detected_lang, "job_id": job_id})

    except Exception as e:
        _jobs[job_id]["status"] = "error"
        _jobs[job_id]["error"] = str(e)
        q.put({"type": "error", "message": str(e)})

    finally:
        # Clean up uploaded video
        try:
            Path(video_path).unlink(missing_ok=True)
        except Exception:
            pass


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000, threaded=True)
