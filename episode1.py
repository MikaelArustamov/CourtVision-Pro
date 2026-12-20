"""Render How the shot opened from the reviewed v2 cache. Run from project root."""

import hashlib
import json
import pickle
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SOURCE = Path("assets/sample_nba_4k.mp4")
CACHE = Path("output/demo_analysis.pkl")
INK = (6, 15, 29)
WHITE = (246, 251, 255)
MUTED = (168, 191, 212)
MINT = (73, 255, 195)
RED = (255, 72, 99)
GOLD = (255, 203, 66)
CYAN = (58, 219, 255)
PASS, CATCH, RELEASE, MAKE = 889, 923, 971, 1052
# Output frames at 30000/1001 fps. Hold the passing window and catch.
BEATS = [
    (0, 792),
    (60, 876),
    (79, 886),
    (100, 889),
    (151, 923),
    (180, 923),
    (234, 952),
    (253, 971),
    (334, 1052),
    (393, 1111),
]
COUNT = 420


@lru_cache(None)
def font(size, mono=False):
    name = "JetBrainsMono" if mono else "Inter"
    face = ImageFont.truetype(f"assets/fonts/{name}.ttf", size * 2)
    face.set_variation_by_axes([650] if mono else [28, 750])
    return face


def text(draw, x, y, label, size, color=WHITE, anchor="lm", mono=False):
    face = font(size, mono)
    pos = (round(x * 2), round(y * 2))
    bounds = draw.textbbox(pos, label, font=face, anchor=anchor)
    if bounds[0] < 0 or bounds[2] > 2160:
        raise ValueError(f"Text too wide: {label}")
    draw.text(pos, label, color, font=face, anchor=anchor)


def pill(draw, x, y, label, color, size=25):
    half = draw.textlength(label, font=font(size)) / 4 + 19
    x = np.clip(x, half + 14, 1066 - half)
    height = size * 0.79 + 7
    draw.rounded_rectangle(
        ((x - half) * 2, (y - height) * 2, (x + half) * 2, (y + height) * 2),
        radius=20,
        fill=color,
    )
    text(draw, x, y, label, size, INK, "mm")


def path(image, points, color, width=6, closed=False):
    if len(points) > 1:
        cv2.polylines(image, [np.int32(points)], closed, color, width, cv2.LINE_AA)


def glow(image, light):
    small = cv2.resize(light, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    halo = cv2.GaussianBlur(small, (15, 15), 3)
    lit = cv2.addWeighted(image, 1, cv2.resize(halo, image.shape[1::-1]), 0.85, 0)
    cv2.copyTo(light, cv2.cvtColor(light, cv2.COLOR_RGB2GRAY), lit)
    return lit


class Possession:
    def __init__(self):
        calibration = json.loads(Path("assets/calibration_4k.json").read_text())
        if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != calibration["sha256"]:
            raise ValueError("Episode 1 requires the reviewed v2 possession.")
        with CACHE.open("rb") as stream:
            data = pickle.load(stream)
        self.frames = data["results"]
        if len(self.frames) != 1112 or not self.frames[MAKE].metadata.get("made"):
            raise ValueError("Expected the completed Episode 1 cache.")
        self.xy = np.array(
            [
                [p.court for p in sorted(f.players, key=lambda p: p.track_id)]
                for f in self.frames
            ]
        )
        self.gap = np.linalg.norm(self.xy[:, 1] - self.xy[:, 9], axis=1)
        # The pass is airborne. Use measured image centres on the broadcast.
        # For the diagram use the same timing along the passer-to-catch line.
        self.pass_xy = np.stack([f.ball.center for f in self.frames[PASS : CATCH + 1]])
        self.pass_map = np.linspace(
            self.xy[PASS, 0], self.xy[CATCH, 1], len(self.pass_xy)
        )
        print("Gap at catch and release (metres)", self.gap[[CATCH, RELEASE]])

    def broadcast(self, frame, i, recap=False):
        f = self.frames[i]
        m = f.metadata
        push = np.clip((i - 858) / 85, 0, 1)
        push = push**2 * (3 - 2 * push)
        width = 1552 - 112 * push
        scale = 2160 / width
        left = 102 * push
        affine = np.array([[scale, 0, -left * scale], [0, scale, 0], [0, 0, 1.0]])
        view = cv2.warpAffine(frame, affine[:2], (2160, 1280), flags=cv2.INTER_CUBIC)
        view = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
        light = np.zeros_like(view)
        matrix = affine @ np.linalg.inv(f.homography)

        def project(xy):
            return cv2.perspectiveTransform(np.float32(xy).reshape(1, -1, 2), matrix)[0]

        def screen(xy):
            return (xy - [left, 0]) * scale

        def ring(k, color, radius):
            angles = np.linspace(0, 2 * np.pi, 80)
            circle = self.xy[i, k] + radius * np.c_[np.cos(angles), np.sin(angles)]
            path(view, project(circle), INK, 15, True)
            path(light, project(circle), color, 8, True)

        if i < RELEASE:
            hull = m["shell"]
            poly = project(hull)
            layer = view.copy()
            cv2.fillConvexPoly(layer, np.int32(poly), RED)
            view = cv2.addWeighted(layer, 0.13, view, 0.87, 0)
            path(view, poly, (223, 77, 102), 5, True)
            if 853 <= i <= CATCH:
                # Select the hull edge facing the middle of the pass.
                midpoint = self.pass_map[len(self.pass_map) // 2]
                edges = np.roll(hull, -1, axis=0) - hull
                t = np.clip(
                    ((midpoint - hull) * edges).sum(1) / (edges**2).sum(1), 0, 1
                )
                k = np.linalg.norm(
                    hull + t[:, None] * edges - midpoint, axis=1
                ).argmin()
                edge = poly[[k, (k + 1) % len(poly)]]
                path(light, edge, RED, 14)
                path(light, edge, (255, 205, 204), 4)
            if i < CATCH:
                for k in (5, 6):
                    ring(k, RED, 0.43)
            ring(1, MINT, 0.57)
        if PASS < i <= 948:
            trace = screen(self.pass_xy[: i - PASS + 1])
            path(light, trace, MINT, 15)
            path(light, trace, WHITE, 5)
            cv2.circle(light, tuple(np.int32(trace[-1])), 16, MINT, 5, cv2.LINE_AA)
        if 914 <= i <= 1002:
            trail = project(self.xy[max(910, i - 31) : i + 1, 9])
            path(view, trail, (138, 27, 61), 17)
            for j in range(1, len(trail)):
                path(light, trail[j - 1 : j + 1], RED, 6 + int(16 * j / len(trail)))
            ring(9, RED, 0.46)
        if i >= RELEASE:
            curve = screen(m["curve"])
            end = round(min(1, (i - RELEASE) / 79) * (len(curve) - 1))
            if i < 1072 or recap:
                path(light, curve[: end + 1], GOLD, 14)
                path(light, curve[: end + 1], (255, 252, 209), 5)
                if i < MAKE:
                    cv2.circle(
                        light, tuple(np.int32(curve[end])), 19, GOLD, 6, cv2.LINE_AA
                    )
            if i >= MAKE:
                rim = tuple(np.int32(screen(m["rim"])))
                for offset in (0, 14):
                    u = (i - MAKE - offset) / 42
                    if 0 <= u < 1:
                        r = int(48 + 108 * u)
                        cv2.ellipse(
                            light,
                            rim,
                            (r, r // 2),
                            0,
                            0,
                            360,
                            GOLD,
                            round(13 - 10 * u),
                            cv2.LINE_AA,
                        )
        image = Image.fromarray(glow(view, light))
        draw = ImageDraw.Draw(image)
        feet = project(self.xy[i]) / 2
        if 850 <= i < PASS:
            pill(draw, feet[1, 0], feet[1, 1] - 173, "OPEN WING", MINT)
        elif CATCH <= i < RELEASE:
            pill(draw, feet[9, 0], feet[9, 1] - 190, "CLOSEOUT", RED)
        elif i >= MAKE:
            x, y = screen(m["rim"]) / 2
            pill(draw, x - 218, y + 58, "MAKE · +3 PTS", GOLD, 41)
        return image

    def board(self, i):
        board = np.full((1500, 2160, 3), INK, np.uint8)
        light = np.zeros_like(board)

        def loc(xy):
            return (np.array(xy) - [14.325, 0]) * 89 + [795, 66]

        def line(points):
            path(board, loc(points), (55, 85, 105), 4)

        line([[14.325, 0], [28.65, 0], [28.65, 15.24], [14.325, 15.24], [14.325, 0]])
        line([[28.65, 5.18], [22.86, 5.18], [22.86, 10.06], [28.65, 10.06]])
        hoop = np.array([27.075, 7.62])
        angle = np.linspace(-1.18, 1.18, 120)
        arc = hoop + 7.24 * np.c_[-np.cos(angle), np.sin(angle)]
        line(np.vstack(([28.65, arc[0, 1]], arc, [28.65, arc[-1, 1]])))
        for center, radius in [(hoop, 0.24), ([22.86, 7.62], 1.83)]:
            cv2.circle(
                board,
                tuple(np.int32(loc(center))),
                int(radius * 89),
                (68, 106, 126),
                4,
                16,
            )
        f = self.frames[i]
        hull = loc(f.metadata["shell"])
        layer = board.copy()
        cv2.fillConvexPoly(layer, np.int32(hull), RED)
        board = cv2.addWeighted(layer, 0.14, board, 0.86, 0)
        path(board, hull, (173, 60, 90), 4, True)
        if i > PASS:
            path(light, loc(self.pass_map[: i - PASS + 1]), MINT, 12)
        if i >= CATCH:
            path(light, loc(self.xy[CATCH : min(i, RELEASE) + 1, 9]), RED, 14)
        if i >= RELEASE:
            xyz = f.metadata["flight_xyz"]
            n = round(min(1, (i - RELEASE) / 79) * (len(xyz) - 1))
            path(light, loc(xyz[: n + 1, :2]), GOLD, 9)
        if i >= MAKE:
            for point, color in [
                (self.xy[CATCH, 1], MINT),
                (self.xy[RELEASE, 9], RED),
                (hoop, GOLD),
            ]:
                cv2.circle(light, tuple(np.int32(loc(point))), 44, color, 6, 16)
        board = glow(board, light)
        for k, point in enumerate(loc(self.xy[i])):
            color = CYAN if k < 5 else RED
            if k == 1:
                color = MINT
            center = tuple(np.int32(point))
            cv2.circle(board, center, 26, INK, -1, 16)
            cv2.circle(board, center, 22, color, -1 if k in (1, 9) else 6, 16)
        return Image.fromarray(board)

    def compose(self, frame, i, slide=0):
        canvas = Image.new("RGB", (2160, 2700 if slide else 3840), INK)
        canvas.paste(self.broadcast(frame, i, slide == 3), (0, 500))
        draw = ImageDraw.Draw(canvas)
        text(draw, 44, 56, "COURTVISION", 28, MINT, mono=True)
        text(draw, 1036, 56, "HOW THE SHOT OPENED   /   EP 01", 22, MUTED, "rm", True)
        title = (
            ("The double-team", "The closeout", "The make")[slide - 1]
            if slide
            else (
                "Watch the defense rotate."
                if i < 876
                else "Two on the ball."
                if i < PASS
                else "The wing opens."
                if i < CATCH
                else "Can he close the gap?"
                if i < RELEASE
                else "The shot is away."
                if i < MAKE
                else "Three for New York."
            )
        )
        text(draw, 40, 162, title, 82 if len(title) < 22 else 76)
        draw.rectangle((0, 492, 2159, 499), fill=GOLD if i >= RELEASE else MINT)
        current = self.gap[np.clip(i, CATCH, RELEASE)]
        caught = self.gap[CATCH]
        if slide:
            tag, headline, sub = [
                (
                    "01   /   PASSING WINDOW",
                    "Two defenders commit.",
                    "The wing is open behind them.",
                ),
                (
                    "02   /   DEFENDER GAP",
                    f"{caught:.1f} m at the catch.",
                    "The defender races out to the wing.",
                ),
                (
                    "03   /   DEFENDER GAP",
                    f"{current:.1f} m at release.",
                    "He cuts the gap in half. The three still falls.",
                ),
            ][slide - 1]
            color = (MINT, RED, GOLD)[slide - 1]
            text(draw, 46, 966, tag, 29, color, mono=True)
            text(draw, 42, 1072, headline, 80)
            text(draw, 46, 1174, sub, 43)
            draw.line((92, 2496, 2068, 2496), (47, 76, 97), 3)
            text(
                draw,
                46,
                1297,
                "NYK  /  SAS     ·     FOURTH QUARTER",
                23,
                MUTED,
                mono=True,
            )
            text(draw, 1034, 1297, f"0{slide}   /   03", 23, color, "rm", True)
        else:
            canvas.paste(self.board(i), (0, 2200))
            if i < CATCH:
                heading = "PASS TRACE" if i >= PASS else "HALF COURT"
                stat = "Wing" if i >= PASS else "5 v 5"
                detail = "Kick-out" if i >= PASS else "Live spacing"
            else:
                heading = "DEFENDER GAP"
                stat = f"{current:.1f} m"
                detail = (
                    "At release"
                    if i >= RELEASE
                    else "At catch"
                    if i == CATCH
                    else "Closing"
                )
            color = GOLD if i >= RELEASE else MINT
            text(draw, 44, 995, "NEW YORK", 37, CYAN)
            text(draw, 1036, 995, "SAN ANTONIO", 37, RED, "rm")
            draw.line((88, 2140, 2072, 2140), (42, 70, 93), 3)
            text(draw, 44, 1170, heading, 29, MUTED, mono=True)
            text(draw, 40, 1280, stat, 99, color)
            text(draw, 44, 1380, detail, 39)
            if i > CATCH:
                text(draw, 44, 1462, f"Catch  {caught:.1f} m", 30, MUTED, mono=True)
                draw.line((90, 3020, 635, 3020), (42, 70, 93), 14)
                draw.line(
                    (90, 3020, 90 + 545 * min(1, current / caught), 3020), color, 14
                )
            for j, (label, tint) in enumerate(
                [("Pass", MINT), ("Closeout", RED), ("Shot", GOLD)]
            ):
                y = 1620 + 62 * j
                draw.line((90, y * 2, 164, y * 2), tint, 10)
                text(draw, 102, y, label, 32)
            draw.line((84, 3750, 2076, 3750), (42, 70, 93), 6)
            draw.line((84, 3750, 84 + 1992 * (i - 792) / 319, 3750), color, 6)
        return cv2.resize(
            np.asarray(canvas), (1080, canvas.height // 2), interpolation=cv2.INTER_AREA
        )


def soundtrack(folder):
    """Short original cues follow the edit even through analysis holds."""
    import wave

    rate = 48000
    signal = np.zeros(round(COUNT * 1001 / 30000 * rate))
    rng = np.random.default_rng(11)

    def cue(beat, frequency, length, volume, sweep=0, air=0):
        start = round(beat * 1001 / 30000 * rate)
        t = np.arange(round(length * rate)) / rate
        phase = 2 * np.pi * (frequency * t + sweep * t * t / 2)
        envelope = np.minimum(1, t / 0.009) * np.exp(-5 * t / length)
        noise = np.convolve(rng.standard_normal(len(t)), np.ones(12) / 12, "same")
        tone = np.sin(phase) + 0.28 * np.sin(phase * 2) + air * noise
        signal[start : start + len(t)] += volume * envelope * tone

    for beat in range(0, 390, 30):
        cue(beat, 82.41, 0.65, 0.115, -24)
        cue(beat + 15, 164.81, 0.17, 0.035, air=2)
    cue(60, 329.63, 0.55, 0.12)
    cue(100, 220, 0.9, 0.09, 420, 1)
    cue(151, 440, 0.5, 0.14)
    cue(253, 329.63, 1.5, 0.12, 180)
    for j, note in enumerate([329.63, 493.88, 659.26, 830.61]):
        cue(334 + 3 * j, note, 1.8, 0.16)
    target = folder / "episode.wav"
    with wave.open(str(target), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "NONE"))
        stream.writeframes(np.int16(np.clip(signal, -1, 1) * 30000).tobytes())
    return target


def render(directory):
    play = Possession()
    directory.mkdir(exist_ok=True, parents=True)
    capture = cv2.VideoCapture(str(SOURCE))
    capture.set(1, 792)
    schedule = np.rint(np.interp(np.arange(COUNT), *zip(*BEATS))).astype(int)
    seconds = COUNT * 1001 / 30000
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        folder = Path(temp)
        video = folder / "demo_linkedin_ep1.mp4"
        cmd = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1080x1920",
            "-r",
            "30000/1001",
            "-i",
            "pipe:0",
            "-i",
            str(soundtrack(folder)),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "13",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-t",
            str(seconds),
            str(video),
        ]
        previous = 791
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for index, i in enumerate(schedule):
                if i != previous:
                    for _ in range(previous + 1, i):
                        capture.grab()
                    ok, frame = capture.read()
                    if not ok:
                        raise OSError(f"Cannot read source frame {i}")
                    rendered = play.compose(frame, i)
                    previous = i
                if index == 0:
                    opening = rendered.copy()
                remain = (COUNT - index - 1) * 1001 / 30000
                output = rendered
                if remain < 0.35:
                    t = 1 - remain / 0.35
                    weight = t * t * (3 - 2 * t)
                    output = cv2.addWeighted(rendered, 1 - weight, opening, weight, 0)
                    # Change typography through a blank plate at the midpoint.
                    for rows in (slice(0, 250), slice(890, None)):
                        active = rendered if t < 0.5 else opening
                        output[rows] = cv2.convertScaleAbs(
                            active[rows], alpha=abs(2 * weight - 1)
                        )
                proc.stdin.write(output.tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Video encode failed")
        for slide, i in enumerate([885, 943, 1056], 1):
            capture.set(1, i)
            ok, frame = capture.read()
            if not ok:
                raise OSError(i)
            Image.fromarray(play.compose(frame, i, slide)).save(
                folder / f"ep1_slide_{slide}.png"
            )
        capture.release()
        for item in [video, *folder.glob("*.png")]:
            item.replace(directory / item.name)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    render(parser.parse_args().output_dir)
