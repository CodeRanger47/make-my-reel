
# MakeMyReel

AI-powered local web studio that turns any YouTube video or Short into a reusable editing template for your own photos, video clips, and music.

## Features

- **Reference Style Extraction:** Paste a public YouTube URL and Gemini analyzes its pacing, beat-drop timestamp, cut durations, color mood, transitions, and title overlays (with automatic retry and model fallback).
- **Dynamic Duration & Slot Calculator:** Choose a target video length (15s–90s) to calculate the exact number of media clips needed and generate shot cues.
- **Music & Audio Studio:** Upload MP3/WAV/M4A files with an inline previewer, extract audio from the reference YouTube video, pull audio from a separate YouTube link, or export muted—complete with start-time trim, volume scaling, and smooth fade-out controls.
- **Numbered Media Uploader:** Drag-and-drop files into ordered slots (`#01` → `#N`) or bulk auto-fill, with live previews and beat-drop slot highlighting.
- **Automated MoviePy Rendering:** Auto-fixes smartphone EXIF photo orientation, center-crops to `9:16` or `16:9` without distortion, supports English & Hindi (Devanagari) text overlays, renders in the background with live progress, and exports a downloadable MP4.
- **Standalone Python Export:** Inspect or download a customized MoviePy `.py` script matching your current blueprint at any time.

## Tech Stack

- **Backend:** Python, Flask, Threading
- **AI Analysis:** Google GenAI SDK (`google-genai`), Pydantic
- **Video & Audio:** MoviePy v2, Pillow, NumPy, `yt-dlp`, bundled FFmpeg (`imageio-ffmpeg`)
- **Frontend:** HTML, Vanilla JS, Tailwind CSS

## Project Structure

```text
make_my_reel/
├── app.py              # Flask routes, job tracking, background render worker
├── analyzer.py         # Gemini video analysis, slot scaling, .py script export
├── video_engine.py     # MoviePy v2 rendering pipeline & YouTube audio extraction
├── requirements.txt    # Python dependencies
├── .env                # Local API key & model config (git-ignored)
└── templates/
    └── index.html      # 5-step studio UI
```
