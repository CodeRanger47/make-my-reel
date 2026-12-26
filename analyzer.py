import os
import time
from typing import Literal
from urllib.parse import parse_qs, urlparse

from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

FALLBACK_MODELS = [
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-helium",
    "gemini-3.5-flash-lite",
]


class ShotCue(BaseModel):
    duration_sec: float = Field(description="Duration of this cut in seconds, between 0.6 and 3.5")
    shot_idea: str = Field(description="Short visual direction, e.g. 'Metro transit shot' or 'Vocal drop monument reveal'")
    recommended_media: Literal["video", "photo", "either"] = Field(description="Whether video or photo fits this slot best")


class TitleOverlay(BaseModel):
    enabled: bool = Field(description="Whether the reference video uses a persistent title text overlay")
    text: str = Field(description="Suggested overlay title text based on reference or user notes")
    font_size: int = Field(description="Recommended font size in pixels, typically 70 to 130")
    y_position: int = Field(description="Vertical pixel position from top on a 1920px height frame, typically 150 to 260")
    is_hindi: bool = Field(description="True if the overlay text contains Hindi/Devanagari script")


class StyleAnalysis(BaseModel):
    style_name: str = Field(description="Short catchy name for this editing style, e.g. 'Fast Heritage Travel Montage'")
    vibe_summary: str = Field(description="2-sentence breakdown of the pacing, transitions, and visual rhythm of the reference video")
    aspect_ratio: Literal["9:16", "16:9"] = Field(description="Vertical 9:16 for Shorts/Reels or 16:9 for landscape")
    fps: int = Field(description="Target frames per second, typically 30")
    beat_drop_sec: float = Field(description="Timestamp in seconds where the main vocal or beat drop hits")
    avg_clip_duration: float = Field(description="Average cut length in seconds")
    transition_style: Literal["hard_cut", "crossfade"] = Field(description="Primary cut style used in the reference")
    color_mood: Literal["natural", "warm", "cinematic_dark", "vibrant"] = Field(description="Overall color tone of the reference video")
    title_overlay: TitleOverlay
    intro_cues: list[ShotCue] = Field(description="3 to 7 opening cuts leading up to the beat drop")
    main_cues: list[ShotCue] = Field(description="6 to 10 repeating main-section cuts starting right at the beat drop")


def normalize_youtube_url(url: str) -> str:
    """Convert YouTube Shorts or youtu.be links into standard watch?v= URLs."""
    url = url.strip()
    parsed = urlparse(url)
    host = parsed.netloc.lower()

    if "youtu.be" in host:
        video_id = parsed.path.lstrip("/").split("/")[0]
        if video_id:
            return f"https://www.youtube.com/watch?v={video_id}"

    if "youtube.com" in host:
        if "/shorts/" in parsed.path:
            video_id = parsed.path.split("/shorts/")[1].split("/")[0]
            if video_id:
                return f"https://www.youtube.com/watch?v={video_id}"
        query_id = parse_qs(parsed.query).get("v", [None])[0]
        if query_id:
            return f"https://www.youtube.com/watch?v={query_id}"

    return url


def _is_retryable_api_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if code in (429, 500, 503, 504):
        return True
    msg = str(exc).upper()
    return any(tok in msg for tok in ("503", "UNAVAILABLE", "HIGH DEMAND", "429", "RESOURCE_EXHAUSTED"))


def analyze_youtube_reference(youtube_url: str, custom_instructions: str = "") -> dict:
    """Send a public YouTube URL to Gemini with automatic retry and model fallback."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing. Add it to your .env file.")

    primary_model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()
    models_to_try = [primary_model] + [m for m in FALLBACK_MODELS if m != primary_model]
    clean_url = normalize_youtube_url(youtube_url)

    prompt = (
        "Analyze this YouTube video strictly as a professional video editor creating a reusable "
        "editing template for a user's personal photos and video clips.\n"
        "Identify:\n"
        "1. The exact pacing and cut durations during the intro build-up (intro_cues) leading right up to the vocal/beat drop.\n"
        "2. The exact timestamp (beat_drop_sec) of the main beat or vocal drop.\n"
        "3. The rhythmic cut pattern after the drop (main_cues), keeping each duration between 0.7 and 2.5 seconds.\n"
        "4. Whether there is a persistent text overlay, its style, and color grading mood.\n"
        "5. Give practical, concrete shot ideas for each cue so a user knows what clip/photo to place in each numbered slot.\n"
    )

    if custom_instructions.strip():
        prompt += f"\nIMPORTANT USER OVERRIDES (prioritize these over the reference where requested):\n{custom_instructions.strip()}\n"

    client = genai.Client(api_key=api_key)
    last_error = None

    for model_id in models_to_try:
        for attempt in range(1, 3):
            try:
                print(f"[Analyzer] Trying {model_id} (attempt {attempt}/2)...")
                response = client.models.generate_content(
                    model=model_id,
                    contents=[
                        types.Part(file_data=types.FileData(file_uri=clean_url)),
                        prompt,
                    ],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=StyleAnalysis,
                    ),
                )
                parsed = StyleAnalysis.model_validate_json(response.text)
                data = parsed.model_dump()
                data["normalized_url"] = clean_url
                data["model_used"] = model_id
                print(f"[Analyzer] Success using {model_id}")
                return data
            except errors.APIError as exc:
                last_error = exc
                if _is_retryable_api_error(exc):
                    print(f"[Analyzer] {model_id} busy/unavailable ({getattr(exc, 'code', 'err')}). Retrying/falling back...")
                    if attempt == 1:
                        time.sleep(2)
                        continue
                    break
                print(f"[Analyzer] {model_id} returned error: {exc}. Trying next fallback model...")
                break
            except Exception as exc:
                last_error = exc
                print(f"[Analyzer] Unexpected error on {model_id}: {exc}")
                break

    raise RuntimeError(
        f"All Gemini models are currently busy or returned an error. Wait 30 seconds and try again. Last error: {last_error}"
    )


def build_slots_for_duration(analysis: dict, target_duration: int) -> list[dict]:
    """Scale the AI intro + main rhythm patterns to fill the user's requested video duration."""
    target_duration = max(10, min(120, int(target_duration)))
    intro_cues = analysis.get("intro_cues") or [
        {"duration_sec": 1.4, "shot_idea": "Opening travel / transit shot", "recommended_media": "video"}
    ]
    main_cues = analysis.get("main_cues") or [
        {"duration_sec": 1.2, "shot_idea": "Highlight landmark or candid moment", "recommended_media": "either"}
    ]

    slots = []
    elapsed = 0.0
    slot_num = 1

    for cue in intro_cues:
        dur = round(max(0.6, min(3.5, float(cue["duration_sec"]))), 2)
        if elapsed + dur > target_duration:
            break
        slots.append({
            "slot_number": slot_num,
            "duration_sec": dur,
            "start_sec": round(elapsed, 2),
            "shot_idea": cue["shot_idea"],
            "recommended_media": cue["recommended_media"],
            "is_beat_drop": False,
        })
        elapsed += dur
        slot_num += 1

    idx = 0
    first_main = True
    while elapsed < target_duration - 0.55:
        cue = main_cues[idx % len(main_cues)]
        dur = round(max(0.6, min(3.5, float(cue["duration_sec"]))), 2)
        remaining = round(target_duration - elapsed, 2)

        if remaining < dur:
            if remaining < 0.6 and slots:
                slots[-1]["duration_sec"] = round(slots[-1]["duration_sec"] + remaining, 2)
                elapsed += remaining
                break
            dur = remaining

        slots.append({
            "slot_number": slot_num,
            "duration_sec": dur,
            "start_sec": round(elapsed, 2),
            "shot_idea": cue["shot_idea"],
            "recommended_media": cue["recommended_media"],
            "is_beat_drop": first_main,
        })
        elapsed += dur
        slot_num += 1
        idx += 1
        first_main = False

    return slots


def generate_standalone_python_script(
    blueprint: dict,
    slots: list[dict],
    audio_settings: dict | None = None,
) -> str:
    """Generate a clean, customized MoviePy v2 script reflecting the AI blueprint, slots, and music settings."""
    audio_settings = audio_settings or {}
    width, height = (1080, 1920) if blueprint.get("aspect_ratio", "9:16") == "9:16" else (1920, 1080)
    fps = int(blueprint.get("fps", 30))
    durations = [s["duration_sec"] for s in slots]
    overlay = blueprint.get("title_overlay", {})
    overlay_enabled = bool(overlay.get("enabled", False)) and bool(overlay.get("text", "").strip())
    overlay_text = overlay.get("text", "").replace('"', '\\"')
    font_size = int(overlay.get("font_size", 110))
    y_pos = int(overlay.get("y_position", 180))
    transition = blueprint.get("transition_style", "hard_cut")
    color_mood = blueprint.get("color_mood", "natural")

    audio_start_sec = float(audio_settings.get("audio_start_sec", 0.0))
    audio_volume = float(audio_settings.get("audio_volume", 1.0))
    audio_fade_out = float(audio_settings.get("audio_fade_out_sec", 1.5))

    return f'''import os
import numpy as np
from PIL import Image, ImageOps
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

# --- AI-CUSTOMIZED CONFIGURATION ---
MEDIA_FOLDER = "media"          # Place {len(slots)} numbered files here (01_..., 02_...)
AUDIO_FILE = "song.mp3"         # Your background music track
OUTPUT_FILE = "edited_reel.mp4"

WIDTH, HEIGHT = {width}, {height}
FPS = {fps}
TRANSITION_STYLE = "{transition}"
COLOR_MOOD = "{color_mood}"
CLIP_DURATIONS = {durations}

# Music Settings
AUDIO_START_SEC = {audio_start_sec}
AUDIO_VOLUME = {audio_volume}
AUDIO_FADE_OUT_SEC = {audio_fade_out}

# Text Overlay Settings
OVERLAY_ENABLED = {overlay_enabled}
OVERLAY_TEXT = "{overlay_text}"
OVERLAY_FONT_SIZE = {font_size}
OVERLAY_Y_POS = {y_pos}

FONT_OPTIONS = [
    "C:/Windows/Fonts/Nirmala.ttc",
    "C:/Windows/Fonts/Nirmala.ttf",
    "C:/Windows/Fonts/mangalb.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]
FONT_PATH = next((f for f in FONT_OPTIONS if os.path.exists(f)), None)

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi")


def apply_color_mood(frame):
    arr = frame.astype(np.float32)
    if COLOR_MOOD == "warm":
        arr[:, :, 0] *= 1.08
        arr[:, :, 1] *= 1.02
        arr[:, :, 2] *= 0.92
    elif COLOR_MOOD == "cinematic_dark":
        arr = (arr - 128.0) * 1.12 + 118.0
        arr[:, :, 2] *= 1.04
    elif COLOR_MOOD == "vibrant":
        arr = (arr - 128.0) * 1.10 + 128.0
    return np.clip(arr, 0, 255).astype(np.uint8)


def fit_to_frame(clip):
    target_ratio = WIDTH / HEIGHT
    clip_ratio = clip.w / clip.h
    clip = clip.resized(height=HEIGHT) if clip_ratio > target_ratio else clip.resized(width=WIDTH)
    return clip.cropped(x_center=clip.w / 2, y_center=clip.h / 2, width=WIDTH, height=HEIGHT)


def build_video():
    files = sorted(f for f in os.listdir(MEDIA_FOLDER) if f.lower().endswith(IMAGE_EXTS + VIDEO_EXTS))
    clips = []

    for idx, filename in enumerate(files):
        path = os.path.join(MEDIA_FOLDER, filename)
        duration = CLIP_DURATIONS[idx] if idx < len(CLIP_DURATIONS) else 1.2

        if filename.lower().endswith(IMAGE_EXTS):
            img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
            clip = ImageClip(np.array(img)).with_duration(duration)
        else:
            clip = VideoFileClip(path).without_audio()
            if clip.duration > duration:
                clip = clip.subclipped(0, duration)

        clip = fit_to_frame(clip)
        if COLOR_MOOD != "natural":
            clip = clip.image_transform(apply_color_mood)
        if TRANSITION_STYLE == "crossfade" and idx > 0 and clip.duration >= 0.6:
            clip = clip.with_effects([vfx.CrossFadeIn(0.2)])
        clips.append(clip)

    padding = -0.2 if TRANSITION_STYLE == "crossfade" else 0
    base = concatenate_videoclips(clips, method="compose", padding=padding)
    layers = [base]

    if OVERLAY_ENABLED and OVERLAY_TEXT:
        txt_kwargs = dict(text=OVERLAY_TEXT, font_size=OVERLAY_FONT_SIZE, color="white", margin=(20, 20))
        if FONT_PATH:
            txt_kwargs["font"] = FONT_PATH
        title = TextClip(**txt_kwargs).with_duration(base.duration).with_position(("center", OVERLAY_Y_POS))
        layers.append(title)

    final = CompositeVideoClip(layers)

    if os.path.exists(AUDIO_FILE):
        audio = AudioFileClip(AUDIO_FILE)
        start_sec = max(0.0, min(AUDIO_START_SEC, max(0.0, audio.duration - 0.5)))
        if start_sec > 0:
            audio = audio.subclipped(start_sec, audio.duration)

        if audio.duration >= final.duration:
            audio = audio.subclipped(0, final.duration)
        else:
            audio = audio.with_effects([afx.AudioLoop(duration=final.duration)])

        if AUDIO_VOLUME != 1.0:
            audio = audio.with_volume_scaled(AUDIO_VOLUME)
        if AUDIO_FADE_OUT_SEC > 0 and final.duration > AUDIO_FADE_OUT_SEC:
            audio = audio.with_effects([afx.AudioFadeOut(AUDIO_FADE_OUT_SEC)])

        final = final.with_audio(audio)

    final.write_videofile(OUTPUT_FILE, fps=FPS, codec="libx264", audio_codec="aac", threads=4)
    final.close()
    for c in clips:
        c.close()


if __name__ == "__main__":
    build_video()
'''