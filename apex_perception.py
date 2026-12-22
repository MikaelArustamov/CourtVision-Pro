"""Local YOLO11-seg / pose passes for the reviewed single-camera possession."""

import hashlib
import json
import pickle
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter

SOURCE = Path("assets/sample_nba_4k.mp4")
TRACKS = Path("output/demo_analysis.pkl")
MASKS = Path("output/seg_masks_cache.npz")
POSE = Path("output/pose_cache.npz")
FLOW = Path("output/apex_flow.npz")
FIRST, LAST = 562, 1111
POSE_IN, POSE_OUT = 908, 1000
CATCH, RELEASE, MAKE = 923, 971, 1052


def load_tracks():
    calibration = json.loads(Path("assets/calibration_4k.json").read_text())
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != calibration["sha256"]:
        raise ValueError("The reviewed source is required")
    with TRACKS.open("rb") as stream:
        data = pickle.load(stream)
    frames = data["results"]
    if len(frames) != LAST + 1 or frames[MAKE].metadata.get("shot_start") != RELEASE:
        raise ValueError("Expected the reviewed v2 analysis")
    return frames


def read_frames(start, end):
    cap = cv2.VideoCapture(str(SOURCE))
    cap.set(1, start)
    try:
        for i in range(start, end + 1):
            ok, frame = cap.read()
            if not ok:
                raise OSError(f"Frame {i} missing")
            yield i, frame
    finally:
        cap.release()


def project(h, xy):
    return cv2.perspectiveTransform(np.float32(xy).reshape(1, -1, 2), np.linalg.inv(h))[
        0
    ]


def write_cache(path, **data):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp, signature=hashlib.sha256(TRACKS.read_bytes()).hexdigest(), **data
    )
    tmp.replace(path)


def camera_metrics(frames):
    # Residual of the actual cached H pair on independent LK correspondences.
    previous = None
    results = []
    for i, frame in read_frames(FIRST - 1, LAST):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if previous is not None:
            prev = frames[i - 1]
            mask = np.zeros_like(gray)
            court = project(
                prev.homography,
                [[14.325, 0], [28.65, 0], [28.65, 15.24], [14.325, 15.24]],
            )
            cv2.fillConvexPoly(mask, np.int32(court), 255)
            mask[908:] = 0
            for p in prev.players:
                x, y, r, b = np.int32(p.bbox)
                cv2.rectangle(mask, (x - 15, y - 18), (r + 15, b + 15), 0, -1)
            pts = cv2.goodFeaturesToTrack(previous, 800, 0.003, 11, mask=mask)
            to, status, err = cv2.calcOpticalFlowPyrLK(
                previous, gray, pts, None, winSize=(23, 23), maxLevel=3
            )
            valid = ((status == 1) & (err < 22)).ravel()
            predict = cv2.perspectiveTransform(
                pts, np.linalg.inv(frames[i].homography) @ prev.homography
            )
            delta = np.linalg.norm((predict - to)[valid, 0], axis=1)
            # A 3 px gate rejects moving foreground. Median uses all valid LK points.
            if len(delta) < 12:
                raise ValueError(f"Insufficient court features at {i}")
            results.append((np.sum(delta < 3), np.median(delta), len(delta)))
        previous = gray
    write_cache(FLOW, metrics=results)
    print("Median inliers and error", np.median(results, axis=0))


def segment(model, device, frames):
    packed = []
    coverage = []
    counts = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for i, frame in read_frames(FIRST, LAST):
        # Include full bodies at far sideline and officials at near sideline.
        pred = model.predict(
            frame[135:1015],
            imgsz=1536,
            conf=0.15,
            classes=[0, 32],
            device=device,
            retina_masks=True,
            verbose=False,
        )[0]
        mask = np.zeros((1080, 1920), np.uint8)
        if pred.masks is None:
            raise ValueError(f"No segmentation on {i}")
        boxes = pred.boxes.data.cpu().numpy()
        keep = []
        for j, (x, y, r, b, confidence, cls) in enumerate(boxes):
            # Test feet against the court with a margin for officials, jumps and
            # partial bodies. Ball masks also cover airborne detections.
            foot = cv2.perspectiveTransform(
                np.float32([[[(r + x) / 2, b + 135]]]), frames[i].homography
            )[0, 0]
            if cls == 32 or (
                b - y > 74 and 11 < foot[0] < 31 and -2.2 < foot[1] < 18.5
            ):
                keep.append(j)
        if keep:
            mask[135:1015] = pred.masks.data[keep].amax(0).byte().cpu().numpy()
        cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, dst=mask)
        hits = []
        for p in frames[i].players:
            x, y = np.rint(p.foot).astype(int)
            # Lower-body support within a 64 x 72 px patch around tracked feet.
            hits.append(
                mask[max(0, y - 60) : y + 12, max(0, x - 32) : x + 32].sum() > 150
            )
        coverage.append(hits)
        counts.append(len(keep))
        packed.append(np.packbits(mask, axis=1))
        if i % 25 == 0:
            print(i, len(keep), sum(hits), flush=True)
    write_cache(MASKS, packed=packed, coverage=coverage, instances=counts)
    print("Seg support", np.mean(coverage))


def pose(model, device, frames):
    observations = np.zeros((POSE_OUT - POSE_IN + 1, 2, 17, 3), np.float32)
    for i, frame in read_frames(POSE_IN, POSE_OUT):
        people = {p.track_id: p for p in frames[i].players}
        for actor, identity in enumerate([2, 10]):
            player = people[identity]
            x, y = np.rint(player.foot).astype(int)
            left, top = max(0, x - 158), max(0, y - 358)
            roi = frame[top : y + 52, left : x + 158]
            pred = model.predict(
                roi, imgsz=640, device=device, conf=0.15, verbose=False
            )[0]
            if len(pred.boxes) == 0:
                continue
            boxes = pred.boxes.xyxy.cpu().numpy()
            # Use foot location and bbox overlap to avoid swapping at the contest.
            global_boxes = boxes + [left, top, left, top]
            center = (global_boxes[:, :2] + global_boxes[:, 2:]) / 2
            target = (player.bbox[:2] + player.bbox[2:]) / 2
            score = np.linalg.norm((center - target) * [1, 0.5], axis=1) + 0.33 * abs(
                global_boxes[:, 3] - y
            )
            j = score.argmin()
            if score[j] > 120:
                continue
            pts = pred.keypoints.data[j].cpu().numpy().copy()
            pts[:, :2] += [left, top]
            observations[i - POSE_IN, actor] = pts
        if i % 10 == 0:
            print(i, flush=True)
    write_cache(POSE, raw=observations)
    print(
        "Body joint coverage", np.mean(observations[:, :, 5:, 2] >= 0.35, axis=(0, 2))
    )


def smooth_pose(raw):
    result = raw.copy()
    t = np.arange(len(raw))
    for actor in range(2):
        for k in range(5, 17):
            sample = raw[:, actor, k]
            valid = np.where(sample[:, 2] >= 0.35)[0]
            if not len(valid):
                continue
            distance = np.min(abs(t[:, None] - valid), axis=1)
            for axis in range(2):
                path = np.interp(t, valid, sample[valid, axis])
                smooth = savgol_filter(path, 9, 2)
                result[:, actor, k, axis] = gaussian_filter1d(smooth, 0.85)
            result[:, actor, k, 2] = distance <= 2
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["seg", "pose", "flow"])
    args = parser.parse_args()
    tracks = load_tracks()
    if args.task == "flow":
        camera_metrics(tracks)
    else:
        import torch
        from ultralytics import YOLO

        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
        print(device, flush=True)
        net = YOLO(f"yolo11l-{args.task}.pt")
        (pose if args.task == "pose" else segment)(net, device, tracks)
