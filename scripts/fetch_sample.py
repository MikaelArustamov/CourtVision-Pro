#!/usr/bin/env python3
"""Find and cut a stable, uncut wide-angle basketball broadcast segment."""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scenedetect import AdaptiveDetector, ContentDetector, SceneManager, open_video
from yt_dlp import YoutubeDL
from yt_dlp.utils import download_range_func

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class WindowScore:
    start: float
    duration: float
    score: float
    court_ratio: float
    histogram_change: float
    camera_motion: float


def probe_video(path: Path) -> dict:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate:format=duration",
            "-of", "json", str(path),
        ],
        check=True, capture_output=True, text=True,
    )
    return json.loads(result.stdout)


def video_duration(path: Path) -> float:
    return float(probe_video(path)["format"]["duration"])


def scene_ranges(path: Path) -> list[tuple[float, float]]:
    duration = video_duration(path)
    manager = SceneManager()
    manager.add_detector(AdaptiveDetector(min_scene_len=2))
    manager.add_detector(ContentDetector(threshold=40.0, min_scene_len=2))
    manager.detect_scenes(open_video(str(path)), show_progress=False)
    scenes = manager.get_scene_list()
    if not scenes:
        return [(0.0, duration)]
    return [(scene[0].get_seconds(), scene[1].get_seconds()) for scene in scenes]


def frame_metrics(frame: cv2.Mat) -> tuple[np.ndarray, float, float, np.ndarray]:
    small = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    wood = cv2.inRange(hsv, np.array([4, 28, 45]), np.array([38, 225, 250]))
    court_ratio = float(cv2.countNonZero(wood) / wood.size)
    hist = cv2.calcHist([small], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
    cv2.normalize(hist, hist)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 70, 170)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 55, minLineLength=65, maxLineGap=12)
    line_score = min(len(lines) if lines is not None else 0, 60) / 60.0
    return hist, court_ratio, line_score, gray.astype(np.float32)


def score_range(path: Path, start: float, end: float, duration: float) -> WindowScore | None:
    if end - start < duration:
        return None
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    metrics = []
    timestamp = start
    while timestamp < end:
        capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
        ok, frame = capture.read()
        if ok:
            metrics.append((timestamp, *frame_metrics(frame)))
        timestamp += 0.5
    capture.release()
    if len(metrics) < duration:
        return None

    candidates = []
    step = 0.5
    for offset in np.arange(start, end - duration + 0.01, 1.0):
        selected = [m for m in metrics if offset <= m[0] < offset + duration]
        if len(selected) < duration * 1.5:
            continue
        court = np.mean([m[2] for m in selected])
        lines = np.mean([m[3] for m in selected])
        hist_changes, motions = [], []
        for previous, current in zip(selected, selected[1:]):
            hist_changes.append(1.0 - cv2.compareHist(previous[1], current[1], cv2.HISTCMP_CORREL))
            try:
                shift, response = cv2.phaseCorrelate(previous[4], current[4])
                motions.append(min(math.hypot(*shift), 30.0) if response > 0.08 else 15.0)
            except cv2.error:
                motions.append(15.0)
        hist_change = float(np.clip(np.mean(hist_changes), 0, 1)) if hist_changes else 1.0
        motion = float(np.mean(motions)) if motions else 30.0
        stability = 1.0 - min(motion / 15.0, 1.0)
        score = 3.2 * court + 0.65 * lines + 1.5 * stability - 1.8 * hist_change
        candidates.append(WindowScore(offset, duration, score, court, hist_change, motion))
    return max(candidates, key=lambda item: item.score, default=None)


def select_window(path: Path, duration: float) -> WindowScore:
    ranges = scene_ranges(path)
    scored = [score_range(path, start, end, duration) for start, end in ranges]
    valid = [item for item in scored if item is not None]
    if not valid:
        raise RuntimeError(f"No continuous scene of at least {duration:g}s was found in {path}")
    best = max(valid, key=lambda item: item.score)
    print(
        f"Selected {best.start:.1f}-{best.start + best.duration:.1f}s "
        f"(court={best.court_ratio:.2f}, motion={best.camera_motion:.2f}, score={best.score:.2f})"
    )
    return best


def validate_source(source: Path) -> dict:
    stream = probe_video(source)["streams"][0]
    if not ((stream["width"] >= 2560 and stream["height"] >= 1440 and Fraction(stream["r_frame_rate"]) >= 29.9)
            or (stream["width"] >= 1920 and stream["height"] >= 1080 and Fraction(stream["r_frame_rate"]) >= 59.9)):
        raise ValueError(f"2160p, 1440p or 1080p60 required, got {stream}")
    return stream


def deflash(source, destination):
    """Suppress isolated photographer flashes only when the same view resumes."""
    capture = cv2.VideoCapture(str(source))
    fps = capture.get(5)
    w,h = int(capture.get(3)),int(capture.get(4))
    level = []
    while True:
        ok,im = capture.read()
        if not ok: break
        level.append(float(im[::16,::16].mean()))
    capture.release()
    flagged = {i for i,x in enumerate(level) if 5<=i<len(level)-5 and
               x > np.percentile(level[i-5:i+6],25)+9}
    print("Exposure outliers", sorted(flagged))
    capture = cv2.VideoCapture(str(source))
    cmd = ["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s",f"{w}x{h}",
           "-r",f"{fps:.9f}","-i","pipe:0","-i",str(source),"-map","0:v","-map","1:a?",
           "-c:v","libx264","-crf","14","-preset","fast","-pix_fmt","yuv420p","-c:a","copy",str(destination)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    pending = []
    previous = None
    for i in range(len(level)):
        ok,im = capture.read()
        if not ok: raise IOError("Bad source frame")
        if i in flagged:
            pending.append(im)
            continue
        if pending:
            a,b = [cv2.resize(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY),(480,270)) for x in (previous,im)]
            continuous = cv2.absdiff(a,b).mean()<28 and abs(a.mean()-b.mean())<5
            if continuous and len(pending)<=4:
                # Bidirectional flow preserves the timing of the original frames.
                dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
                flows = [cv2.resize(dis.calc(u,v,None),(w,h))*[w/480,h/270] for u,v in ((a,b),(b,a))]
                grid = np.stack(np.meshgrid(np.arange(w),np.arange(h)),axis=-1).astype(np.float32)
                for j in range(len(pending)):
                    t = (j+1)/(len(pending)+1)
                    before = cv2.remap(previous,np.float32(grid-flows[0]*t),None,cv2.INTER_LINEAR,borderMode=1)
                    after = cv2.remap(im,np.float32(grid-flows[1]*(1-t)),None,cv2.INTER_LINEAR,borderMode=1)
                    pending[j] = cv2.addWeighted(before,1-t,after,t,0)
            for frame in pending:
                proc.stdin.write(frame.tobytes())
            pending.clear()
        proc.stdin.write(im.tobytes())
        previous=im
    proc.stdin.close()
    capture.release()
    if proc.wait(): raise IOError("Exposure correction failed")


def broadcast_rate(source):
    rate=float(Fraction(validate_source(source)["r_frame_rate"]))
    return min(("30000/1001","30","60000/1001","60"),key=lambda f:abs(float(Fraction(f))-rate))


def cut_clip(source: Path, output: Path, start: float, duration: float) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f"{output.stem}.tmp{output.suffix}")
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "warning", "-y",
            "-ss", f"{start:.3f}", "-i", str(source), "-t", f"{duration:.3f}",
            "-r", broadcast_rate(source), "-map", "0:v:0", "-map", "0:a:0?", "-c:v", "libx264",
            "-preset", "fast", "-crf", "15", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(temporary),
        ],
        check=True,
    )
    validate_source(temporary)
    if len(scene_ranges(temporary)) > 1:
        corrected = temporary.with_suffix(".deflash.mp4")
        deflash(temporary,corrected)
        corrected.replace(temporary)
    if abs(video_duration(temporary) - duration) > .10 or len(scene_ranges(temporary)) != 1:
        temporary.unlink()
        raise ValueError("Selected clip is incomplete or contains scene cuts")
    print("PySceneDetect verified zero cuts")
    temporary.replace(output)
    metadata = probe_video(output)
    stream = metadata["streams"][0]
    print(f"Saved {output} — {stream['width']}x{stream['height']}, {stream['r_frame_rate']} fps")
    return output


def find_download(work_dir: Path, video_id: str) -> Path:
    files = sorted(work_dir.glob(f"{video_id}*.mp4"))
    if not files:
        files = sorted(work_dir.glob(f"{video_id}*"))
    files = [file for file in files if file.is_file() and file.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}]
    if not files:
        raise RuntimeError("yt-dlp finished without producing a video file")
    return max(files, key=lambda file: file.stat().st_size)


def download_source(url: str, work_dir: Path, search_limit: int) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    common = {
        "quiet": True, "no_warnings": True, "noplaylist": True,
        "retries": 5, "fragment_retries": 5, "extractor_retries": 5,
        "socket_timeout": 60, "retry_sleep_functions": {"http": lambda n: min(2 ** n, 20)},
    }
    with YoutubeDL({**common, "extract_flat": False}) as ydl:
        if url.startswith("ytsearch"):
            info = ydl.extract_info(url, download=False)
            entries = list(info.get("entries", []))
        else:
            entries = [ydl.extract_info(url, download=False)]
    candidates = [entry for entry in entries if entry and float(entry.get("duration") or 0) >= 30]
    candidates.sort(
        key=lambda entry: (
            max(((f.get("height") or 0, f.get("tbr") or 0) for f in entry.get("formats", [])
                 if (f.get("fps") or 0) >= (29.9 if (f.get("height") or 0)>=1440 else 59.9)),default=(0,0)),
            entry.get("view_count") or 0,
        ),
        reverse=True,
    )
    if not candidates:
        raise RuntimeError("No downloadable videos longer than 30 seconds were found")

    errors = []
    for entry in candidates[:search_limit]:
        video_id = entry["id"]
        duration = float(entry.get("duration") or 180)
        section_start = 0.0
        section_end = min(duration, section_start + 155.0)
        options = {
            **common,
            "format": (
                "bestvideo[height>=2160][fps>=29.9]+bestaudio/"
                "bestvideo[height>=1440][fps>=29.9]+bestaudio/bestvideo[height=1080][fps>=59.9]+bestaudio"
            ),
            "format_sort": ["res", "br", "fps"],
            "outtmpl": str(work_dir / f"{video_id}.%(ext)s"),
            "merge_output_format": "mp4",
            "download_ranges": download_range_func(None, [(section_start, section_end)]),
            "force_keyframes_at_cuts": True,
            "postprocessors": [{"key": "FFmpegVideoRemuxer", "preferedformat": "mp4"}],
        }
        print(f"Trying: {entry.get('title', video_id)}")
        try:
            with YoutubeDL(options) as ydl:
                ydl.download([entry["webpage_url"]])
            return find_download(work_dir, video_id)
        except Exception as exc:  # Try the next search result when a host or format fails.
            errors.append(f"{video_id}: {exc}")
            print(f"Candidate failed: {exc}", file=sys.stderr)
    raise RuntimeError("All video candidates failed:\n" + "\n".join(errors))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help="YouTube URL (or ytsearch query) to download")
    parser.add_argument("--file", type=Path, help="Use an existing local video")
    parser.add_argument("--query", help="Search instead of fetching the reviewed NBA Europe possession")
    parser.add_argument("--output", type=Path, default=ROOT / "assets/sample_nba_4k.mp4")
    parser.add_argument("--duration", type=float, default=18.55, help="Segment length, 18-22 seconds")
    parser.add_argument("--search-limit", type=int, default=4)
    parser.add_argument("--start", type=float, help="Chosen start time within the source, in seconds")
    parser.add_argument("--keep-source", action="store_true")
    args = parser.parse_args()
    if not 18 <= args.duration <= 22:
        parser.error("--duration must be between 18 and 22 seconds")
    if args.file and args.url:
        parser.error("Use only one of --file and --url")
    if not shutil_which("ffmpeg") or not shutil_which("ffprobe"):
        parser.error("ffmpeg and ffprobe must be installed and on PATH")

    work_dir = ROOT / "assets/downloads"
    if args.output.resolve()==(ROOT/"assets/sample_nba_4k.mp4").resolve() and args.output.exists():
        import hashlib
        calibration=ROOT/"assets/calibration_4k.json"
        if calibration.exists() and hashlib.sha256(args.output.read_bytes()).hexdigest()==json.loads(calibration.read_text()).get("sha256"):
            if args.file or args.url or args.query or args.start is not None or args.duration!=18.55:
                parser.error("Choose a separate --output to preserve the reviewed sample")
            validate_source(args.output)
            if len(scene_ranges(args.output))!=1:
                raise ValueError("Scene change in cached sample")
            print("Verified the existing reviewed possession")
            return
    source = args.file.resolve() if args.file else None
    downloaded = False
    if source is None:
        query = args.url
        if not query and args.query:
            query = f"ytsearch{max(args.search_limit * 2, 6)}:{args.query}"
        if not query:
            query = "https://www.youtube.com/watch?v=lKr7_8V75cs"
            if args.start is None:
                args.start = 125.10
        source = download_source(query, work_dir, args.search_limit)
        downloaded = True
    if not source.exists():
        parser.error(f"Input does not exist: {source}")

    validate_source(source)
    if args.start is None:
        print("Automatic windows require visual confirmation of the ten players and made basket.")
    start = select_window(source, args.duration).start if args.start is None else args.start
    if start < 0 or start + args.duration > video_duration(source) + .04:
        parser.error("Selected range is outside the source")
    cut_clip(source, args.output.resolve(), start, args.duration)
    if downloaded and not args.keep_source:
        source.unlink(missing_ok=True)


def shutil_which(command: str) -> str | None:
    import shutil
    return shutil.which(command)


if __name__ == "__main__":
    main()
