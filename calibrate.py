#!/usr/bin/env python3
"""Four-click broadcast-to-court calibration."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.homography import COURT_CORNERS, AutoCourtLineDetector, save_calibration

ROOT = Path(__file__).resolve().parent


def court_diagram(size: tuple[int, int], next_point: int) -> np.ndarray:
    width, height = size
    image = np.full((height, width, 3), (22, 15, 9), dtype=np.uint8)
    margin = 55
    left, top, right, bottom = margin, 110, width - margin, height - 70
    sx, sy = (right - left) / 28.65, (bottom - top) / 15.24

    def point(x, y):
        return int(left + x * sx), int(top + y * sy)

    color = (160, 205, 225)
    cv2.rectangle(image, point(0, 0), point(28.65, 15.24), color, 2, cv2.LINE_AA)
    cv2.line(image, point(14.325, 0), point(14.325, 15.24), color, 2, cv2.LINE_AA)
    cv2.circle(image, point(14.325, 7.62), int(1.83 * sx), color, 2, cv2.LINE_AA)
    for index, destination in enumerate(COURT_CORNERS):
        x, y = point(*destination)
        active = index == next_point
        cv2.circle(image, (x, y), 17 if active else 10, (255, 240, 0) if active else color, 2 if active else -1, cv2.LINE_AA)
        cv2.putText(image, str(index + 1), (x - 6, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(image, "COURT TARGET ORDER", (35, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(image, "Click the highlighted corner on the broadcast", (35, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 210, 225), 1, cv2.LINE_AA)
    return image


def interactive(frame: np.ndarray, output: Path, reference_time: float = 0.0) -> np.ndarray:
    height, width = frame.shape[:2]
    video_width = 1120
    video_height = int(video_width * height / width)
    video = cv2.resize(frame, (video_width, video_height))
    panel_width, panel_height = 520, max(720, video_height)
    points = []
    mouse = (-1, -1)

    def on_mouse(event, x, y, flags, userdata):
        nonlocal mouse
        mouse = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN and 0 <= x < video_width and 0 <= y < video_height and len(points) < 4:
            points.append([x * width / video_width, y * height / video_height])

    window = "CourtVision Pro / 4-Point Calibration"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)
    while True:
        canvas = np.full((panel_height, video_width + panel_width, 3), (12, 8, 5), dtype=np.uint8)
        view = video.copy()
        for index, source in enumerate(points):
            x, y = int(source[0] * video_width / width), int(source[1] * video_height / height)
            cv2.circle(view, (x, y), 13, (255, 240, 0), 2, cv2.LINE_AA)
            cv2.putText(view, str(index + 1), (x - 6, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        if 0 <= mouse[0] < video_width and 0 <= mouse[1] < video_height:
            cv2.drawMarker(view, mouse, (255, 240, 0), cv2.MARKER_CROSS, 24, 1, cv2.LINE_AA)
        canvas[:video_height, :video_width] = view
        diagram = court_diagram((panel_width, panel_height), len(points))
        canvas[:, video_width:] = diagram
        cv2.putText(canvas, f"POINT {min(len(points) + 1, 4)} / 4", (28, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 240, 0), 2, cv2.LINE_AA)
        cv2.putText(canvas, "U: undo    R: reset    S / ENTER: save    ESC: quit", (28, panel_height - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 215, 225), 1, cv2.LINE_AA)
        cv2.imshow(window, canvas)
        key = cv2.waitKey(16) & 0xFF
        if key == 27:
            cv2.destroyAllWindows()
            raise SystemExit("Calibration cancelled")
        if key in {ord("u"), ord("U")} and points:
            points.pop()
        if key in {ord("r"), ord("R")}:
            points.clear()
        if key in {13, 10, ord("s"), ord("S")} and len(points) == 4:
            break
    cv2.destroyAllWindows()
    source = np.asarray(points, dtype=np.float32)
    save_calibration(output, source, COURT_CORNERS, frame.shape[:2], reference_time)
    return source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "assets/sample_nba.mp4")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--time", type=float, default=0.0, help="Frame timestamp in seconds")
    parser.add_argument("--auto", action="store_true", help="Save the automatic line-detector estimate")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    output = args.output or args.config.parent / config["court"]["calibration"]
    capture = cv2.VideoCapture(str(args.input))
    capture.set(cv2.CAP_PROP_POS_MSEC, args.time * 1000)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        parser.error(f"Could not read a frame from {args.input}")
    if args.auto:
        points = AutoCourtLineDetector().detect(frame)
        if points is None:
            parser.error("Automatic detection was not confident; run without --auto for four-click calibration")
        save_calibration(output, points, COURT_CORNERS, frame.shape[:2], args.time)
    else:
        points = interactive(frame, output, args.time)
    matrix = cv2.getPerspectiveTransform(points.astype(np.float32), COURT_CORNERS)
    print(f"Saved calibration to {output}\nHomography:\n{matrix}")


if __name__ == "__main__":
    main()
