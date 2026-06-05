"""
Shared video utilities for SOTA-backbone feature extraction.

Decodes frames straight from an ffmpeg pipe (streaming, memory-safe, no extra
Python deps) at a target fps and fixed resolution, so we can run DINOv3 /
V-JEPA 2 over full 45-min SoccerNet halves. Also helpers to enumerate game video
files and to synthesise a tiny test clip for the credential-free self-test.
"""
import os, subprocess, json
import numpy as np
from SoccerNet.utils import getListGames

DATA_ROOT = os.environ.get("SN_DATA", "/home/ubuntu/SoccerNet")


def ffprobe_meta(path):
    """Return (duration_seconds, fps) for a video."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=avg_frame_rate:format=duration",
         "-of", "json", path], capture_output=True, text=True).stdout
    j = json.loads(out)
    dur = float(j.get("format", {}).get("duration", 0.0))
    fr = j["streams"][0]["avg_frame_rate"]
    num, den = fr.split("/")
    fps = float(num) / float(den) if float(den) else 0.0
    return dur, fps


def decode_frames(path, fps, width, height):
    """Stream RGB frames from `path` resampled to `fps` at (width,height).
    Yields uint8 arrays [height, width, 3]. Memory-safe (one frame at a time)."""
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path,
           "-vf", f"fps={fps},scale={width}:{height}",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10**8)
    n = width * height * 3
    try:
        while True:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(height, width, 3)
    finally:
        proc.stdout.close()
        proc.wait()


def decode_all(path, fps, width, height):
    """Decode a whole video to a uint8 array [N, height, width, 3]."""
    frames = list(decode_frames(path, fps, width, height))
    return np.stack(frames) if frames else np.zeros((0, height, width, 3), np.uint8)


def wh_for_height(height, aspect=16 / 9):
    """Even (width,height) preserving aspect for fixed-byte ffmpeg decode."""
    w = int(round(height * aspect))
    return w + (w % 2), height + (height % 2)


def games_with_video(split, video_name, feature_name):
    """Games in `split` that have <half>_<video_name> and still lack the output feature."""
    todo = []
    for g in getListGames(split):
        halves = [h for h in (1, 2)
                  if os.path.exists(os.path.join(DATA_ROOT, g, f"{h}_{video_name}"))
                  and not os.path.exists(os.path.join(DATA_ROOT, g, f"{h}_{feature_name}"))]
        if halves:
            todo.append((g, halves))
    return todo


def make_synthetic_video(path, seconds=20, width=456, height=256, rate=25):
    """Create a small moving-pattern test video (no creds needed) for self-tests."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi",
         "-i", f"testsrc=duration={seconds}:size={width}x{height}:rate={rate}",
         "-pix_fmt", "yuv420p", path], check=True)
    return path
