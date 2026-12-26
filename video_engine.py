import os
from typing import Callable, Optional

import imageio_ffmpeg
import numpy as np
import yt_dlp
from moviepy import (
    AudioFileClip,
    CompositeVideoClip,
    ImageClip,
    TextClip,
    VideoFileClip,
    afx,
    concatenate_videoclips,
    vfx,
)
from PIL import Image, ImageOps

from analyzer import normalize_youtube_url

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".webm")


def resolve_font(use_hindi: bool = False) -> Optional[str]:
    """Auto-detect a compatible Windows/Linux/macOS font file for Pillow/MoviePy."""
    hindi_fonts = [
        "C:/Windows/Fonts/Nirmala.ttc",
        "C:/Windows/Fonts/Nirmala.ttf",
        "C:/Windows/Fonts/mangalb.ttf",
        "C:/Windows/Fonts/mangal.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf",
        "/System/Library/Fonts/Kohinoor.ttc",
    ]
    latin_fonts = [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/calibrib.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ]
    candidates = (hindi_fonts + latin_fonts) if use_hindi else (latin_fonts + hindi_fonts)
    return next((f for f in candidates if os.path.exists(f)), None)


def contains_devanagari(text: str) -> bool:
    return any("\u0900" <= ch <= "\u097F" for ch in text)


def extract_youtube_audio(youtube_url: str, output_dir: str, prefix: str = "yt_audio") -> str:
    """Download and extract MP3 audio from any public YouTube video/Shorts URL."""
    clean_url = normalize_youtube_url(youtube_url)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    out_template = os.path.join(output_dir, f"{prefix}.%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": out_template,
        "ffmpeg_location": ffmpeg_exe,
        "quiet": True,
        "no_warnings": True,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([clean_url])

    mp3_path = os.path.join(output_dir, f"{prefix}.mp3")
    if not os.path.exists(mp3_path):
        raise FileNotFoundError(
            "Could not extract audio from the YouTube URL. Try uploading an MP3 file instead."
        )
    return mp3_path


def make_color_filter(mood: str):
    def _transform(frame: np.ndarray) -> np.ndarray:
        arr = frame.astype(np.float32)
        if mood == "warm":
            arr[:, :, 0] *= 1.08
            arr[:, :, 1] *= 1.02
            arr[:, :, 2] *= 0.92
        elif mood == "cinematic_dark":
            arr = (arr - 128.0) * 1.12 + 118.0
            arr[:, :, 2] *= 1.04
        elif mood == "vibrant":
            arr = (arr - 128.0) * 1.10 + 128.0
        return np.clip(arr, 0, 255).astype(np.uint8)

    return _transform


def fit_to_frame(clip, target_w: int, target_h: int):
    target_ratio = target_w / target_h
    clip_ratio = clip.w / clip.h
    if clip_ratio > target_ratio:
        clip = clip.resized(height=target_h)
    else:
        clip = clip.resized(width=target_w)
    return clip.cropped(
        x_center=clip.w / 2,
        y_center=clip.h / 2,
        width=target_w,
        height=target_h,
    )


def render_project(
    slot_files: list[dict],
    blueprint: dict,
    output_path: str,
    audio_path: Optional[str] = None,
    audio_start_sec: float = 0.0,
    audio_volume: float = 1.0,
    audio_fade_out_sec: float = 1.5,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> str:
    """Render the edited video from numbered slot files, AI blueprint, and audio settings."""
    def report(pct: int, msg: str):
        if progress_cb:
            progress_cb(pct, msg)

    aspect = blueprint.get("aspect_ratio", "9:16")
    target_w, target_h = (1080, 1920) if aspect == "9:16" else (1920, 1080)
    fps = int(blueprint.get("fps", 30))
    transition = blueprint.get("transition_style", "hard_cut")
    color_mood = blueprint.get("color_mood", "natural")
    overlay = blueprint.get("title_overlay", {})

    loaded_clips = []
    audio_clip = None
    final_video = None

    try:
        total_items = len(slot_files)
        if total_items == 0:
            raise ValueError("No media files were uploaded to render.")

        color_fn = make_color_filter(color_mood) if color_mood != "natural" else None

        for idx, item in enumerate(slot_files):
            path = item["file_path"]
            duration = max(0.5, float(item["duration_sec"]))
            ext = os.path.splitext(path)[1].lower()

            pct = 15 + int((idx / total_items) * 45)
            report(pct, f"Processing slot #{item['slot_number']:02d} ({idx + 1}/{total_items})...")

            if ext in IMAGE_EXTS:
                with Image.open(path) as img:
                    oriented = ImageOps.exif_transpose(img).convert("RGB")
                    frame_arr = np.array(oriented)
                clip = ImageClip(frame_arr).with_duration(duration)
            elif ext in VIDEO_EXTS:
                clip = VideoFileClip(path).without_audio()
                if clip.duration > duration:
                    clip = clip.subclipped(0, duration)
            else:
                raise ValueError(f"Unsupported file format: {ext}")

            clip = fit_to_frame(clip, target_w, target_h)

            if color_fn is not None:
                clip = clip.image_transform(color_fn)

            if transition == "crossfade" and idx > 0 and clip.duration >= 0.6:
                clip = clip.with_effects([vfx.CrossFadeIn(0.2)])

            loaded_clips.append(clip)

        report(65, "Stitching clips and syncing transitions...")
        padding = -0.2 if transition == "crossfade" else 0
        base_video = concatenate_videoclips(loaded_clips, method="compose", padding=padding)
        layers = [base_video]

        overlay_text = (overlay.get("text") or "").strip()
        if overlay.get("enabled") and overlay_text:
            report(72, "Adding title overlay...")
            use_hindi = bool(overlay.get("is_hindi")) or contains_devanagari(overlay_text)
            font_path = resolve_font(use_hindi=use_hindi)
            font_size = int(overlay.get("font_size", 110))
            y_pos = int(overlay.get("y_position", 180))

            txt_kwargs = {
                "text": overlay_text,
                "font_size": font_size,
                "color": "white",
                "margin": (24, 24),
            }
            if font_path:
                txt_kwargs["font"] = font_path

            title_clip = (
                TextClip(**txt_kwargs)
                .with_duration(base_video.duration)
                .with_position(("center", y_pos))
            )
            layers.append(title_clip)

        final_video = CompositeVideoClip(layers)

        if audio_path and os.path.exists(audio_path):
            report(78, "Trimming and syncing background music...")
            audio_clip = AudioFileClip(audio_path)

            start_sec = max(0.0, min(float(audio_start_sec), max(0.0, audio_clip.duration - 0.5)))
            if start_sec > 0:
                audio_clip = audio_clip.subclipped(start_sec, audio_clip.duration)

            if audio_clip.duration >= final_video.duration:
                audio_clip = audio_clip.subclipped(0, final_video.duration)
            else:
                audio_clip = audio_clip.with_effects([afx.AudioLoop(duration=final_video.duration)])

            vol = max(0.05, min(2.0, float(audio_volume)))
            if abs(vol - 1.0) > 0.01:
                audio_clip = audio_clip.with_volume_scaled(vol)

            fade_out = max(0.0, float(audio_fade_out_sec))
            if fade_out > 0 and final_video.duration > fade_out:
                audio_clip = audio_clip.with_effects([afx.AudioFadeOut(fade_out)])

            final_video = final_video.with_audio(audio_clip)

        report(82, "Encoding final MP4 video (this may take 30–90 seconds)...")
        final_video.write_videofile(
            output_path,
            fps=fps,
            codec="libx264",
            audio_codec="aac",
            preset="medium",
            threads=4,
            logger=None,
        )

        report(100, "Done! Your video is ready to preview and download.")
        return output_path

    finally:
        if final_video is not None:
            final_video.close()
        if audio_clip is not None:
            audio_clip.close()
        for c in loaded_clips:
            try:
                c.close()
            except Exception:
                pass