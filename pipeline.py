import asyncio
import json
import os
import subprocess
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import edge_tts
import requests
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

WORK_DIR = Path("build")
POSTED_FILE = Path("posted.json")
TRENDS_RSS = "https://trends.google.com/trending/rss?geo=US"


def get_fresh_trend() -> dict:
    posted = json.loads(POSTED_FILE.read_text()) if POSTED_FILE.exists() else []
    resp = requests.get(TRENDS_RSS, timeout=20)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)

    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        desc = (item.findtext("description") or "").strip()
        if title and title.lower() not in {t.lower() for t in posted}:
            return {"title": title, "context": desc}
    raise RuntimeError("No unposted trending topics found in RSS feed.")


def generate_storyboard(trend: dict) -> dict:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    prompt = f"""
    Create a 35-to-45-second informative animated YouTube Short / TikTok script explaining this trending topic:
    Topic: {trend['title']}
    Context: {trend['context']}

    Return valid JSON with this exact structure:
    {{
      "video_title": "Catchy title under 70 chars #Shorts",
      "description": "2-sentence summary with 3 relevant hashtags #Shorts",
      "art_style": "2D vector flat animation style, bold clean outlines, vibrant studio lighting, dark slate background",
      "scenes": [
        {{
          "narration": "1 punchy spoken sentence (12-18 words).",
          "visual_subject": "Specific visual metaphor or animated character action illustrating this sentence"
        }}
      ]
    }}
    Include 6 scenes. Start scene 1 with an immediate curiosity hook.
    """
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return json.loads(response.text)


def format_srt_time(seconds: float) -> str:
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


async def synthesize_voice_and_srt(full_text: str, mp3_path: Path, srt_path: Path) -> None:
    communicate = edge_tts.Communicate(full_text, voice="en-US-ChristopherNeural", rate="+5%")
    words = []

    with mp3_path.open("wb") as audio_file:
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_file.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                start = chunk["offset"] / 1e7
                end = (chunk["offset"] + chunk["duration"]) / 1e7
                words.append((start, end, chunk["text"]))

    # Group every 3 words into dynamic short-form captions
    srt_blocks = []
    for idx in range(0, len(words), 3):
        group = words[idx : idx + 3]
        start_ts = format_srt_time(group[0][0])
        end_ts = format_srt_time(group[-1][1])
        caption = " ".join(w[2] for w in group).upper()
        srt_blocks.append(f"{len(srt_blocks) + 1}\n{start_ts} --> {end_ts}\n{caption}\n")

    srt_path.write_text("\n".join(srt_blocks), encoding="utf-8")


def generate_scene_frames(storyboard: dict) -> list[Path]:
    frame_paths = []
    style = storyboard["art_style"]

    for i, scene in enumerate(storyboard["scenes"]):
        full_prompt = f"{style}, {scene['visual_subject']}, vertical 9:16 composition, no text"
        encoded = urllib.parse.quote(full_prompt)
        url = f"https://image.pollinations.ai/prompt/{encoded}?width=1080&height=1920&nologo=true&seed={100 + i}"
        img_path = WORK_DIR / f"scene_{i}.jpg"

        for attempt in range(3):
            r = requests.get(url, timeout=60)
            if r.status_code == 200 and len(r.content) > 5000:
                img_path.write_bytes(r.content)
                frame_paths.append(img_path)
                break
        else:
            raise RuntimeError(f"Failed to generate image for scene {i}")

    return frame_paths


def get_audio_duration(mp3_path: Path) -> float:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(mp3_path)
    ]
    return float(subprocess.check_output(cmd).decode().strip())


def render_video(storyboard: dict, frames: list[Path], mp3_path: Path, srt_path: Path, out_mp4: Path) -> None:
    total_duration = get_audio_duration(mp3_path) + 0.5
    scenes = storyboard["scenes"]
    total_chars = sum(len(s["narration"]) for s in scenes)

    clip_paths = []
    for i, (frame, scene) in enumerate(zip(frames, scenes)):
        dur = max(2.5, total_duration * (len(scene["narration"]) / total_chars))
        fps = 30
        total_frames = int(dur * fps)
        clip_path = WORK_DIR / f"clip_{i}.mp4"

        # Smooth Ken Burns zoom-in on each animated illustration
        vf = (
            f"scale=2160:3840,"
            f"zoompan=z='min(zoom+0.0012,1.15)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d={total_frames}:s=1080x1920:fps={fps}"
        )
        subprocess.run(
            ["ffmpeg", "-y", "-loop", "1", "-i", str(frame), "-vf", vf, "-t", str(dur), "-pix_fmt", "yuv420p", str(clip_path)],
            check=True,
        )
        clip_paths.append(clip_path)

    concat_file = WORK_DIR / "concat.txt"
    concat_file.write_text("\n".join(f"file '{p.name}'" for p in clip_paths))

    raw_video = WORK_DIR / "raw.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file), "-c", "copy", str(raw_video)],
        check=True,
    )

    # Combine video + voiceover + burned-in bold captions
    sub_style = "FontName=Arial,FontSize=18,Bold=1,PrimaryColour=&H0000FFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=2,Alignment=2,MarginV=85"
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(raw_video), "-i", str(mp3_path),
            "-vf", f"subtitles={srt_path.as_posix()}:force_style='{sub_style}'",
            "-c:v", "libx264", "-preset", "fast", "-crf", "22",
            "-c:a", "aac", "-b:a", "192k", "-shortest", str(out_mp4),
        ],
        check=True,
    )


def upload_youtube(mp4_path: Path, title: str, description: str) -> str:
    creds = Credentials(
        token=None,
        refresh_token=os.environ["YOUTUBE_REFRESH_TOKEN"],
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["YOUTUBE_CLIENT_ID"],
        client_secret=os.environ["YOUTUBE_CLIENT_SECRET"],
    )
    youtube = build("youtube", "v3", credentials=creds)
    body = {
        "snippet": {
            "title": title[:100],
            "description": description,
            "categoryId": "27",  # Education
        },
        "status": {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(str(mp4_path), mimetype="video/mp4", resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = request.execute()
    return f"https://youtube.com/shorts/{response['id']}"


def upload_tiktok(mp4_path: Path, title: str) -> None:
    token = os.environ.get("TIKTOK_ACCESS_TOKEN")
    if not token:
        return

    video_size = mp4_path.stat().st_size
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json; charset=UTF-8"}

    # Uses inbox/video/init for unaudited apps (sends to TikTok app drafts);
    # change to /v2/post/publish/video/init/ once Direct Post audit is approved.
    init_resp = requests.post(
        "https://open.tiktokapis.com/v2/post/publish/inbox/video/init/",
        headers=headers,
        json={
            "source_info": {
                "source": "FILE_UPLOAD",
                "video_size": video_size,
                "chunk_size": video_size,
                "total_chunk_count": 1,
            }
        },
        timeout=30,
    )
    init_resp.raise_for_status()
    upload_url = init_resp.json()["data"]["upload_url"]

    with mp4_path.open("rb") as f:
        put_resp = requests.put(
            upload_url,
            headers={
                "Content-Range": f"bytes 0-{video_size - 1}/{video_size}",
                "Content-Type": "video/mp4",
            },
            data=f.read(),
            timeout=120,
        )
        put_resp.raise_for_status()


def main() -> None:
    WORK_DIR.mkdir(exist_ok=True)
    trend = get_fresh_trend()
    print(f"Selected trend: {trend['title']}")

    storyboard = generate_storyboard(trend)
    full_narration = " ".join(s["narration"] for s in storyboard["scenes"])

    mp3_path = WORK_DIR / "voice.mp3"
    srt_path = WORK_DIR / "captions.srt"
    out_mp4 = WORK_DIR / "final_short.mp4"

    asyncio.run(synthesize_voice_and_srt(full_narration, mp3_path, srt_path))
    frames = generate_scene_frames(storyboard)
    render_video(storyboard, frames, mp3_path, srt_path, out_mp4)

    yt_url = upload_youtube(out_mp4, storyboard["video_title"], storyboard["description"])
    print(f"Published to YouTube Shorts: {yt_url}")

    upload_tiktok(out_mp4, storyboard["video_title"])
    print("Dispatched to TikTok.")

    posted = json.loads(POSTED_FILE.read_text()) if POSTED_FILE.exists() else []
    posted.append(trend["title"])
    POSTED_FILE.write_text(json.dumps(posted[-200:], indent=2))


if __name__ == "__main__":
    main()
