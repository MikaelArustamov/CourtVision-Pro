#!/usr/bin/env python3
"""CourtVision Pro — end-to-end basketball intelligence and broadcast graphics."""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.detector import BallTrajectoryInterpolator, ObjectDetector, ball_region, recover_ball, hardwood_ball
from src.homography import COURT_LENGTH, COURT_WIDTH, HomographyMapper
from src.renderer import BroadcastRenderer
from src.schema import FrameAnalytics, FrameResult, Player
from src.tactics import TacticsEngine, action_pass
from src.team_classifier import TeamClassifier
from src.tracker import PlayerTracker, stabilize_tracks, reconcile_review

ROOT = Path(__file__).resolve().parent


def load_config(path: Path) -> dict:
    with path.open() as handle:
        return yaml.safe_load(handle)


def select_device(config: dict) -> None:
    if config["model"].get("device", "auto") != "auto":
        return
    import torch
    if torch.cuda.is_available():
        config["model"]["device"] = "cuda"
    elif torch.backends.mps.is_available():
        config["model"]["device"] = "mps"
    else:
        config["model"]["device"] = "cpu"


def deduplicate_player_tracks(frames: list[FrameResult]) -> None:
    for frame in frames:
        strongest: dict[int, Player] = {}
        for player in frame.players:
            area = float((player.bbox[2] - player.bbox[0]) * (player.bbox[3] - player.bbox[1]))
            score = area * max(player.confidence, 0.01)
            incumbent = strongest.get(player.track_id)
            if incumbent is None:
                strongest[player.track_id] = player
                continue
            incumbent_area = float((incumbent.bbox[2] - incumbent.bbox[0]) * (incumbent.bbox[3] - incumbent.bbox[1]))
            if score > incumbent_area * max(incumbent.confidence, 0.01):
                strongest[player.track_id] = player
        frame.players = list(strongest.values())


def compact_player_tracks(frames: list[FrameResult], tracker: PlayerTracker, min_frames: int = 1, max_tracks: int = 100) -> None:
    appearances: dict[int, list[tuple[int, float]]] = {}
    for frame in frames:
        for player in frame.players:
            area = float((player.bbox[2] - player.bbox[0]) * (player.bbox[3] - player.bbox[1]))
            appearances.setdefault(player.track_id, []).append((frame.index, area))
    ranked = sorted(
        appearances,
        key=lambda track_id: (len(appearances[track_id]), np.median([item[1] for item in appearances[track_id]])),
        reverse=True,
    )
    eligible = [track_id for track_id in ranked if len(appearances[track_id]) >= min_frames][:max_tracks]
    eligible.sort(key=lambda track_id: min(item[0] for item in appearances[track_id]))
    mapping = {old_id: new_id for new_id, old_id in enumerate(eligible, start=1)}
    for frame in frames:
        frame.players = [player for player in frame.players if player.track_id in mapping]
        for player in frame.players:
            player.track_id = mapping[player.track_id]
        deduplicate_player_tracks([frame])
        frame.players = sorted(
            frame.players,
            key=lambda player: float((player.bbox[2] - player.bbox[0]) * (player.bbox[3] - player.bbox[1])),
            reverse=True,
        )[:12]
    tracker.histories = {mapping[old_id]: history for old_id, history in tracker.histories.items() if old_id in mapping}


def analyze(input_path: Path, config: dict, max_frames: int | None = None) -> tuple[list[FrameResult], float, tuple[int, int]]:
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or config["video"].get("fps", 30)
    available = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    total = min(available, max_frames) if max_frames else available
    ok, first = capture.read()
    if not ok:
        raise RuntimeError(f"No frames could be decoded from {input_path}")
    source_shape = first.shape[:2]
    select_device(config)
    print(f"Analyzing {total} frames @ {fps:.2f} fps with {config['model']['weights']} on {config['model']['device']}")
    detector = ObjectDetector(config["model"])
    tracker = PlayerTracker(config["tracking"], fps)
    classifier = TeamClassifier(config["teams"])
    mapper = HomographyMapper(config["court"], source_shape, ROOT / config["court"]["calibration"])
    mapper.prepare(input_path, total, fps)
    review = None
    if config["tracking"].get("review"):
        review = json.loads((ROOT/config["tracking"]["review"]).read_text())
    frames: list[FrameResult] = []
    ball_observations = {}
    started = time.monotonic()
    index = 0
    while ok and (max_frames is None or index < max_frames):
        detections, ball, hoop = detector.detect(first)
        method = "yolo"
        if review:
            region = ball_region(review, index, source_shape[1])
            ball = recover_ball(detector, first, region, ball)
            if index in review["ball_reject"]:
                ball = None
            if ball is None and index not in review["ball_reject"] and not any(a<=index<=b for a,b in review["colour_reject"]):
                radius = np.clip(10+region[1]/120,12,16)
                ball = hardwood_ball(first, region, radius)
                method = "colour"
        players = tracker.update(detections, index)

        matrix = mapper.update(first, force=index % 5 == 0, index=index)
        for player in players:
            point = mapper.project(player.foot, matrix)
            player.court = point.astype(np.float32)
        players = [p for p in players if 0 < p.court[0] < COURT_LENGTH and 0 < p.court[1] < COURT_WIDTH]
        classifier.update(first, players)
        if ball is not None:
            ball_observations[index] = ball
        frames.append(FrameResult(index, index / fps, players, None, hoop, matrix.copy(), FrameAnalytics()))
        frames[-1].metadata["ball_method"] = method if ball else None
        index += 1
        if index % 15 == 0 or index == total:
            elapsed = time.monotonic() - started
            print(f"  perception {index:4d}/{total}  |  {index / max(elapsed, 1e-6):4.1f} fps", flush=True)
        if index < total or max_frames is None:
            ok, first = capture.read()
        else:
            break
    capture.release()

    if not review:
        tracker.finalize(frames)
    stitched = tracker.stitch(frames, classifier.samples)
    classifier.remap_tracks(tracker.id_mapping)
    classifier.finalize(frames)
    compact_player_tracks(
        frames, tracker,
        min_frames=config["tracking"].get("min_track_frames", 4),
        max_tracks=config["tracking"].get("max_tracks", 32),
    )
    print(f"Track consolidation: {stitched} fragments reconnected")
    balls = BallTrajectoryInterpolator(config["tracking"].get("max_ball_gap", 12)).interpolate(ball_observations, len(frames))
    for frame in frames:
        frame.ball = balls.get(frame.index)
        for player in frame.players:
            point = mapper.project(player.foot, frame.homography)
            player.court = point.astype(np.float32)
        if frame.ball is not None:
            point = mapper.project(frame.ball.center, frame.homography)
            frame.ball.court = point.astype(np.float32)
    if review:
        reconcile_review(frames,review,source_shape[1])
    else:
        for frame in frames:
            frame.players = [p for p in frame.players if p.team in (0,1) and
                             0 < p.court[0] < COURT_LENGTH and 0 < p.court[1] < COURT_WIDTH]
    stabilize_tracks(frames, fps, config["analytics"].get("max_speed_kmh", 25))
    tactics = TacticsEngine(config["analytics"], fps)
    for frame in frames:
        frame.analytics = tactics.process(frame, emit_events=False)
    # Suppress fleeting recommendations in both views and the event log.
    from itertools import groupby
    for target, group in groupby(frames, key=lambda f: f.analytics.recommendation and f.analytics.recommendation.target_id):
        run = list(group)
        if target is not None and len(run) < round(.2*fps):
            for frame in run:
                frame.analytics.recommendation = None
    for frame in frames:
        frame.analytics.events = tactics.events(frame, frame.analytics)
    action_pass(frames,review,fps,source_shape)
    if review and "shot" in review and total==available and not frames[-1].metadata.get("made"):
        raise ValueError("Shot observations did not confirm the reviewed make. Check release and rim windows.")
    print(f"Analysis complete: {len(frames)} frames, {len({p.track_id for f in frames for p in f.players})} output tracks, {len(ball_observations)} ball detections")
    return frames, fps, source_shape


def render(input_path: Path, output_path: Path, results: list[FrameResult], fps: float, source_shape: tuple[int, int], config: dict, layout: str) -> None:
    capture = cv2.VideoCapture(str(input_path))
    renderer = BroadcastRenderer(config, layout, fps, source_shape)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f"{output_path.stem}.rendering{output_path.suffix}")
    source_count=len(results)
    pivot=results[-1].metadata.get("slow_start")
    indices=list(range(source_count))
    audio=["-map","1:a:0?"]
    if pivot and pivot<source_count:
        indices=indices[:pivot:2]+indices[pivot:]
        split=pivot/fps
        fps/=2
        audio=["-filter_complex",f"[1:a]asplit=2[a][b];[a]atrim=end={split},asetpts=PTS-STARTPTS[c];"
               f"[b]atrim=start={split},asetpts=PTS-STARTPTS,atempo=0.5[d];"
               f"[c][d]concat=n=2:v=0:a=1,apad,afade=t=in:d=0.05,afade=t=out:st={len(indices)/fps-.3}:d=0.3[out]",
               "-map","[out]"]
    else:
        audio+=["-af",f"afade=t=in:d=0.05,afade=t=out:st={max(0,len(results)/fps-.25)}:d=0.25"]
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "warning", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{renderer.width}x{renderer.height}",
        "-r", str(Fraction(fps).limit_denominator(1001)), "-i", "pipe:0", "-i", str(input_path),
        "-map", "0:v:0", *audio, "-c:v", "libx264",
        "-preset", config["video"].get("preset", "medium"), "-crf", str(config["video"].get("crf", 18)),
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
        "-t", f"{len(indices)/fps:.6f}", "-movflags", "+faststart", str(temporary),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    started = time.monotonic()
    try:
        previous=-1
        for index, source_index in enumerate(indices):
            for skipped in range(previous+1,source_index):
                capture.grab()
                renderer.event_log.extend(results[skipped].analytics.events)
            result=results[source_index]
            previous=source_index
            ok, frame = capture.read()
            if not ok:
                raise IOError(f"Decode failed at {index}")
            result.metadata["duration_frames"] = len(results)
            rendered = renderer.render(frame, result)
            if index == 0:
                opening = rendered.copy()
            remaining = (len(indices) - 1 - index) / fps
            if remaining < .35:
                t = 1 - remaining/.35
                weight = t*t*(3-2*t)
                # Dissolve the broadcast, but fade changing HUD glyphs through
                # a clean plate so two timestamps or IDs never stack.
                x,y,w,h = renderer.broadcast_box
                roi = np.s_[y:y+h,x:x+w]
                broadcast = cv2.addWeighted(rendered[roi],1-weight,opening[roi],weight,0)
                active = rendered if t<.5 else opening
                plate = cv2.cvtColor(np.asarray(renderer.background),cv2.COLOR_RGB2BGR)
                plate[:106,:675] = opening[:106,:675]
                cx,cy,cw,ch = renderer.court_card
                plate[cy:cy+64,cx:cx+cw] = opening[cy:cy+64,cx:cx+cw]
                bx,by,bw,bh = renderer.court_box
                plate[by:by+bh,bx:bx+bw] = cv2.cvtColor(cv2.resize(np.asarray(renderer.court_cache.crop((2*bx,2*by,2*(bx+bw),2*(by+bh)))),(bw,bh),interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2BGR)
                u = min(1,abs(t-.5)*3)
                opacity = u*u*(3-2*u)
                rendered = cv2.addWeighted(active,opacity,plate,1-opacity,0)
                if "possession" in result.metadata:
                    score = np.s_[int(.82*h):int(.93*h),int(.728*w):int(.96*w)]
                    if "shell" in result.metadata:
                        score=np.s_[int(.868*h):,int(.23*w):int(.77*w)]
                    broadcast[score] = active[roi][score]
                rendered[roi] = broadcast
            process.stdin.write(rendered.tobytes())
            if (index + 1) % 15 == 0 or index + 1 == len(indices):
                elapsed = time.monotonic() - started
                print(f"  render     {index + 1:4d}/{len(indices)}  |  {(index + 1) / max(elapsed, 1e-6):4.1f} fps", flush=True)
    finally:
        capture.release()
        if process.stdin:
            process.stdin.close()
    return_code = process.wait()
    if return_code:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg encoder failed with exit code {return_code}")
    temporary.replace(output_path)
    print(f"Showcase saved to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--auto-fetch", action="store_true", help="Automatically search and cut a clean NBA sample")
    parser.add_argument("--input", type=Path, help="Input broadcast clip")
    parser.add_argument("--output", type=Path, default=ROOT / "output/demo_showcase.mp4")
    parser.add_argument("--layout", choices=["vertical", "horizontal"], default="horizontal")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--model", help="Override YOLO weights, e.g. yolo11x.pt")
    parser.add_argument("--device", help="Inference device: auto, mps, cuda, or cpu")
    parser.add_argument("--max-frames", type=int, help="Limit processing for a quick pipeline check")
    parser.add_argument("--save-analysis", type=Path, help="Save analyzed tracks for reproducible rendering")
    parser.add_argument("--reuse-analysis", type=Path, help="Skip inference and load a saved analysis")
    parser.add_argument("--analysis-only", action="store_true")
    args = parser.parse_args()
    if args.auto_fetch and args.input:
        parser.error("Use --auto-fetch or --input, not both")
    input_path = args.input or ROOT / "assets/sample_nba_4k.mp4"
    if args.auto_fetch or (not args.input and not input_path.exists() and not args.reuse_analysis):
        if not input_path.exists() and not args.auto_fetch:
            print("No input clip found; acquiring the sample automatically.")
        subprocess.run([
            sys.executable, str(ROOT / "scripts/fetch_sample.py"), "--output", str(input_path),
        ], check=True, cwd=ROOT)
    if not input_path.exists():
        parser.error(f"Input does not exist: {input_path}")
    config = load_config(args.config)
    if args.model:
        config["model"]["weights"] = args.model
    if args.device:
        config["model"]["device"] = args.device
    digest = hashlib.sha256(input_path.read_bytes())
    calibration = ROOT/config["court"]["calibration"]
    if config["tracking"].get("review") and (not calibration.exists() or
            json.loads(calibration.read_text()).get("sha256") != digest.hexdigest()):
        print("Different source: disabling sample review, graphics labels, and sample calibration.")
        config["tracking"].pop("review")
        config["tracking"]["coast_frames"] = 12
        config["court"]["calibration"] = str(input_path.with_suffix(".calibration.json"))
        config["analytics"].pop("attacks_right", None)
        config["render"].pop("team_names", None)
    for section in ("tracking", "court", "model", "teams", "analytics"):
        digest.update(json.dumps(config[section], sort_keys=True).encode())
    calibration = ROOT/config["court"]["calibration"]
    if calibration.exists():
        digest.update(calibration.read_bytes())
    if config["tracking"].get("review"):
        digest.update((ROOT/config["tracking"]["review"]).read_bytes())
    fingerprint = digest.hexdigest()
    if args.reuse_analysis:
        with args.reuse_analysis.open("rb") as handle:
            payload = pickle.load(handle)
        if payload.get("fingerprint") != fingerprint:
            parser.error("Stale analysis. Recompute for the current input and calibration.")
        results, fps, source_shape = payload["results"], payload["fps"], payload["source_shape"]
        if args.max_frames:
            results = results[:args.max_frames]
    else:
        results, fps, source_shape = analyze(input_path, config, args.max_frames)
    if not results:
        parser.error("No frames were analyzed")
    if args.save_analysis:
        args.save_analysis.parent.mkdir(parents=True, exist_ok=True)
        with args.save_analysis.open("wb") as handle:
            pickle.dump({"fingerprint": fingerprint, "results": results, "fps": fps, "source_shape": source_shape}, handle)
        print(f"Analysis saved to {args.save_analysis}")
    if not args.analysis_only:
        render(input_path, args.output, results, fps, source_shape, config, args.layout)


if __name__ == "__main__":
    main()
