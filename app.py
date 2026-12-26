import json
import threading
import uuid
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template, request, send_file
from werkzeug.utils import secure_filename

from analyzer import (
    analyze_youtube_reference,
    build_slots_for_duration,
    generate_standalone_python_script,
)
from video_engine import extract_youtube_audio, render_project

load_dotenv()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB max upload per render

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = BASE_DIR / "workspace"
WORKSPACE_DIR.mkdir(exist_ok=True)

JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


def update_job(job_id: str, **fields):
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(fields)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    payload = request.get_json(silent=True) or {}
    youtube_url = (payload.get("youtube_url") or "").strip()
    custom_instructions = (payload.get("custom_instructions") or "").strip()
    target_duration = int(payload.get("target_duration") or 45)
    audio_settings = payload.get("audio_settings") or {}

    if not youtube_url:
        return jsonify({"error": "Please enter a valid YouTube URL."}), 400

    try:
        analysis = analyze_youtube_reference(youtube_url, custom_instructions)
        slots = build_slots_for_duration(analysis, target_duration)
        script_code = generate_standalone_python_script(analysis, slots, audio_settings)
        return jsonify({
            "analysis": analysis,
            "slots": slots,
            "required_count": len(slots),
            "total_duration": round(sum(s["duration_sec"] for s in slots), 2),
            "python_script": script_code,
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/recalculate", methods=["POST"])
def api_recalculate():
    payload = request.get_json(silent=True) or {}
    analysis = payload.get("analysis")
    target_duration = int(payload.get("target_duration") or 45)
    audio_settings = payload.get("audio_settings") or {}

    if not analysis:
        return jsonify({"error": "Missing analysis blueprint."}), 400

    slots = build_slots_for_duration(analysis, target_duration)
    script_code = generate_standalone_python_script(analysis, slots, audio_settings)
    return jsonify({
        "slots": slots,
        "required_count": len(slots),
        "total_duration": round(sum(s["duration_sec"] for s in slots), 2),
        "python_script": script_code,
    })


@app.route("/api/export-script", methods=["POST"])
def api_export_script():
    payload = request.get_json(silent=True) or {}
    blueprint = payload.get("blueprint") or {}
    slots = payload.get("slots") or []
    audio_settings = payload.get("audio_settings") or {}
    code = generate_standalone_python_script(blueprint, slots, audio_settings)
    return Response(
        code,
        mimetype="text/x-python",
        headers={"Content-Disposition": "attachment; filename=custom_reel_editor.py"},
    )


def _background_render_worker(
    job_id: str,
    job_dir: Path,
    slot_files: list[dict],
    blueprint: dict,
    audio_mode: str,
    custom_audio_path: str | None,
    youtube_url: str,
    custom_music_url: str,
    audio_start_sec: float,
    audio_volume: float,
    audio_fade_out_sec: float,
):
    try:
        audio_path = custom_audio_path

        if audio_mode == "youtube" and youtube_url:
            update_job(job_id, progress=8, message="Extracting music from reference YouTube video...")
            audio_path = extract_youtube_audio(youtube_url, str(job_dir), prefix="ref_audio")
        elif audio_mode == "youtube_custom" and custom_music_url:
            update_job(job_id, progress=8, message="Downloading song from your custom YouTube link...")
            audio_path = extract_youtube_audio(custom_music_url, str(job_dir), prefix="custom_yt_audio")
        elif audio_mode == "none":
            audio_path = None

        output_path = str(job_dir / "final_reel.mp4")

        def on_progress(pct: int, msg: str):
            update_job(job_id, progress=pct, message=msg)

        render_project(
            slot_files=slot_files,
            blueprint=blueprint,
            output_path=output_path,
            audio_path=audio_path,
            audio_start_sec=audio_start_sec,
            audio_volume=audio_volume,
            audio_fade_out_sec=audio_fade_out_sec,
            progress_cb=on_progress,
        )

        update_job(
            job_id,
            status="completed",
            progress=100,
            message="Video rendered successfully!",
            video_url=f"/api/video/{job_id}",
            download_url=f"/api/download/{job_id}",
        )
    except Exception as exc:
        update_job(
            job_id,
            status="failed",
            message=f"Render failed: {exc}",
            error=str(exc),
        )


@app.route("/api/render", methods=["POST"])
def api_render():
    raw_config = request.form.get("config")
    if not raw_config:
        return jsonify({"error": "Missing render configuration."}), 400

    try:
        config = json.loads(raw_config)
    except json.JSONDecodeError:
        return jsonify({"error": "Invalid JSON configuration."}), 400

    blueprint = config.get("blueprint") or {}
    slots_meta = config.get("slots") or []
    audio_mode = config.get("audio_mode", "upload")
    youtube_url = (config.get("youtube_url") or "").strip()
    custom_music_url = (config.get("custom_music_url") or "").strip()
    audio_start_sec = float(config.get("audio_start_sec") or 0.0)
    audio_volume = float(config.get("audio_volume") or 1.0)
    audio_fade_out_sec = float(config.get("audio_fade_out_sec") or 0.0)

    if audio_mode == "youtube_custom" and not custom_music_url:
        return jsonify({"error": "Please paste a YouTube song URL or pick another music option."}), 400

    if audio_mode == "upload":
        audio_check = request.files.get("audio_file")
        if not audio_check or not audio_check.filename:
            return jsonify({"error": "Please upload an MP3/WAV/M4A song file, or choose another music option."}), 400

    job_id = uuid.uuid4().hex[:10]
    job_dir = WORKSPACE_DIR / job_id
    media_dir = job_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    slot_files = []
    for slot in sorted(slots_meta, key=lambda s: int(s["slot_number"])):
        slot_num = int(slot["slot_number"])
        file_key = f"slot_{slot_num}"
        uploaded = request.files.get(file_key)
        if uploaded and uploaded.filename:
            safe_name = secure_filename(uploaded.filename)
            saved_path = media_dir / f"{slot_num:03d}_{safe_name}"
            uploaded.save(saved_path)
            slot_files.append({
                "slot_number": slot_num,
                "duration_sec": float(slot["duration_sec"]),
                "file_path": str(saved_path),
            })

    if not slot_files:
        return jsonify({"error": "Upload at least 1 photo or video before rendering."}), 400

    custom_audio_path = None
    if audio_mode == "upload":
        audio_upload = request.files.get("audio_file")
        if audio_upload and audio_upload.filename:
            safe_audio = secure_filename(audio_upload.filename)
            audio_target = job_dir / f"custom_{safe_audio}"
            audio_upload.save(audio_target)
            custom_audio_path = str(audio_target)

    with JOBS_LOCK:
        JOBS[job_id] = {
            "status": "processing",
            "progress": 5,
            "message": "Queued media and audio files...",
            "video_url": None,
            "download_url": None,
            "error": None,
        }

    worker = threading.Thread(
        target=_background_render_worker,
        args=(
            job_id,
            job_dir,
            slot_files,
            blueprint,
            audio_mode,
            custom_audio_path,
            youtube_url,
            custom_music_url,
            audio_start_sec,
            audio_volume,
            audio_fade_out_sec,
        ),
        daemon=True,
    )
    worker.start()

    return jsonify({"job_id": job_id})


@app.route("/api/status/<job_id>")
def api_status(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        return jsonify({"error": "Job not found."}), 404
    return jsonify(job)


@app.route("/api/video/<job_id>")
def api_video(job_id: str):
    path = WORKSPACE_DIR / job_id / "final_reel.mp4"
    if not path.exists():
        return jsonify({"error": "Rendered video not found."}), 404
    return send_file(path, mimetype="video/mp4")


@app.route("/api/download/<job_id>")
def api_download(job_id: str):
    path = WORKSPACE_DIR / job_id / "final_reel.mp4"
    if not path.exists():
        return jsonify({"error": "Rendered video not found."}), 404
    return send_file(
        path,
        mimetype="video/mp4",
        as_attachment=True,
        download_name=f"reel_studio_{job_id}.mp4",
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True, threaded=True)