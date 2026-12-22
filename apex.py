"""CourtVision Pro v3. Render silent Apex masters using reviewed local caches."""

import argparse
import hashlib
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from apex_perception import (
    CATCH,
    FIRST,
    FLOW,
    LAST,
    MAKE,
    MASKS,
    POSE,
    POSE_IN,
    RELEASE,
    SOURCE,
    TRACKS,
    load_tracks,
    project,
    smooth_pose,
)
from src.tactics import clip_half_plane, polygon_area

FPS = 60000 / 1001
COUNT = 947
PASS = 889
INK = (7, 11, 18)
WHITE = (238, 248, 255)
DIM = (157, 181, 208)
ICE = (48, 228, 255)
RED = (255, 75, 97)
MINT = (76, 255, 187)
GOLD = (255, 199, 65)
BONES = [
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (12, 14),
    (13, 15),
    (14, 16),
]
angles = np.linspace(0, 2 * np.pi, 81)
UNIT = np.c_[np.cos(angles), np.sin(angles)]


def timing(n):
    # Full speed, ease to half speed, then hold the two measured instants.
    if n < 336:
        return 575 + n
    if n < 352:
        t = n - 336
        return round(911 + t - t * t / 64)
    if n < 455:
        return CATCH
    if n < 551:
        return CATCH + (n - 455) // 2
    if n < 619:
        return RELEASE
    return min(LAST, RELEASE + (n - 619) // 2)


@lru_cache(None)
def font(size, mono=True):
    face = ImageFont.truetype(
        "assets/fonts/" + ("JetBrainsMono" if mono else "Inter") + ".ttf", 2 * size
    )
    face.set_variation_by_axes([620] if mono else [28, 735])
    return face


class HUD:
    def __init__(self, image):
        self.image = image
        self.draw = ImageDraw.Draw(image, "RGBA")
        self.labels = []

    def rect(self, box, fill, r=0, border=None):
        self.draw.rounded_rectangle(
            tuple(2 * x for x in box), radius=2 * r, fill=fill, outline=border, width=2
        )

    def label(self, x, y, s, size, color=WHITE, anchor="lm", mono=True):
        pos = (round(2 * x), round(2 * y))
        face = font(size, mono)
        bounds = self.draw.textbbox(pos, s, font=face, anchor=anchor)
        a, b, c, d = bounds
        if min(a, b) < 0 or c > self.image.width or d > self.image.height:
            raise ValueError(f"Clipped {s}: {bounds}")
        for (l, t, r, u), other in self.labels:
            if min(r, c) > max(l, a) and min(u, d) > max(t, b):
                raise ValueError(f"Overlapping {s} and {other}")
        self.labels.append((bounds, s))
        self.draw.text(pos, s, font=face, anchor=anchor, fill=color)

    def pill(self, x, y, s, size, color, solid=False):
        half = self.draw.textlength(s, font=font(size, False)) / 4 + 14
        x = np.clip(x, half + 14, self.image.width / 2 - half - 14)
        h = size * 0.82 + 4
        self.rect(
            (x - half, y - h, x + half, y + h),
            color if solid else (*INK, 221),
            9,
            color,
        )
        self.label(x, y, s, size, INK if solid else color, "mm", False)


def line(im, xy, color, thick, closed=False):
    if len(xy) > 1:
        cv2.polylines(im, [np.int32(xy)], closed, color, thick, cv2.LINE_AA)


def illuminate(base, light, amount=0.85):
    small = cv2.resize(light, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    halo = cv2.resize(cv2.GaussianBlur(small, (11, 11), 2.3), base.shape[1::-1])
    cv2.addWeighted(base, 1, halo, amount, 0, base)
    cv2.copyTo(light, cv2.cvtColor(light, cv2.COLOR_RGB2GRAY), base)


def camera_path(xy):
    # Keep the complete 5v5 silhouette before tightening around the shooter.
    lo = np.maximum(0, xy[:, :, 0].min(axis=1) - 93)
    hi = np.minimum(1920, np.maximum(1470, xy[:, :, 0].max(axis=1) + 90))
    centers = (lo + hi) / 2
    for series in (centers, centers[::-1]):
        for j in range(1, len(series)):
            series[j] = series[j - 1] * 0.89 + series[j] * 0.11
    width = np.maximum(1080 * 1080 / 840, 2 * np.maximum(centers - lo, hi - centers))
    width = gaussian_filter1d(maximum_filter1d(width, 31), 8)
    return np.c_[np.clip(centers - width / 2, 0, 1920 - width), width]


def cache(file):
    data = np.load(file)
    if str(data["signature"]) != hashlib.sha256(TRACKS.read_bytes()).hexdigest():
        raise ValueError(f"Rebuild {file} for this analysis.")
    return data


class Replay:
    def __init__(self):
        self.frames = load_tracks()
        self.board = lru_cache(maxsize=4)(self.board)
        self.xy = np.stack([[p.court for p in f.players] for f in self.frames])
        self.camera = camera_path(
            np.stack([[p.foot for p in f.players] for f in self.frames])
        )
        self.masks = cache(MASKS)["packed"]
        self.metrics = cache(FLOW)["metrics"]
        self.raw = cache(POSE)["raw"]
        self.pose = smooth_pose(self.raw)
        self.gap = np.linalg.norm(self.xy[:, 1] - self.xy[:, 9], axis=1)
        self.speed = -gaussian_filter1d(self.gap, 5, order=1) * FPS * 3.6
        self.pass_start = self.xy[PASS, 0]
        self.pass_end = self.xy[CATCH, 1]
        self.distance = np.linalg.norm(self.pass_end - self.pass_start)
        # Measure progress from the ball centres. Project that timing onto the
        # hardwood segment instead of treating the airborne ball as a floor point.
        obs = np.stack([f.ball.center for f in self.frames[PASS : CATCH + 1]])
        direction = obs[-1] - obs[0]
        progress = (obs - obs[0]) @ direction / (direction @ direction)
        progress = np.maximum.accumulate(np.clip(progress, 0, 1))
        self.pass_path = (
            self.pass_start + (self.pass_end - self.pass_start) * progress[:, None]
        )

    def elbow(self, i):
        joints = self.pose[min(i, RELEASE) - POSE_IN, 0, [6, 8, 10]]
        if not all(joints[:, 2]):
            return None
        arm, forearm = joints[[0, 2], :2] - joints[1, :2]
        if min(np.linalg.norm(arm), np.linalg.norm(forearm)) < 10:
            return None
        return np.degrees(
            np.arctan2(abs(arm[0] * forearm[1] - arm[1] * forearm[0]), arm @ forearm)
        )

    def mask(self, i):
        k = i - FIRST
        raw = np.unpackbits(self.masks[k], axis=1)
        near = np.unpackbits(
            self.masks[max(k - 1, 0)] | self.masks[min(k + 1, LAST - FIRST)], axis=1
        )
        matte = cv2.max(raw * 255, near * 178)
        ball = self.frames[i].ball
        if ball is not None:
            cv2.circle(matte, tuple(np.int32(ball.center)), 17, 255, -1)
        matte = cv2.dilate(matte, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        # Fade the scan in the strip where the front row hides the sideline.
        if i < timing(78):
            ramp = np.linspace(0, 255, 48, dtype=np.uint8)[:, None]
            matte[802:850] = np.maximum(matte[802:850], ramp)
            matte[850:] = 255
        matte[924:] = 255
        return cv2.GaussianBlur(matte, (9, 9), 1.25)

    def floor(self, frame, i, n):
        f = self.frames[i]
        m = f.metadata
        # The input raster stays at native definition. Render vectors at 2x.
        factor = 2

        def floor_px(points):
            return project(f.homography, points) * factor

        view = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (3840, 2160))
        base = view.copy()
        lights = np.zeros_like(view)
        hull = m["shell"]
        poly = floor_px(hull)
        tint = view.copy()
        cv2.fillConvexPoly(tint, np.int32(poly), RED)
        cv2.addWeighted(view, 0.86, tint, 0.14, 0, view)
        line(view, poly, (237, 78, 99), 5, True)
        if n < 78:
            t = n / 78
            scan = np.clip(0.19 + 0.88 * t, 0, 1)
            x = round(3840 * scan)
            grid = np.zeros_like(view)
            for u in np.arange(12, 28.66, 1.35):
                line(grid, floor_px([[u, 0], [u, 15.24]]), ICE, 4)
            for v in np.linspace(0, 15.24, 13):
                line(grid, floor_px([[12, v], [28.65, v]]), ICE, 4)
            for center, r in [([14.325, 7.62], 1.83), ([22.86, 7.62], 1.83)]:
                line(grid, floor_px(center + UNIT * r), WHITE, 6, True)
            line(
                grid,
                floor_px(
                    [[28.65, 5.18], [22.86, 5.18], [22.86, 10.06], [28.65, 10.06]]
                ),
                WHITE,
                5,
            )
            line(
                grid,
                floor_px([[12, 0], [28.65, 0], [28.65, 15.24], [12, 15.24]]),
                ICE,
                7,
                True,
            )
            grid[:, x:] = 0
            surface = np.zeros(view.shape[:2], np.uint8)
            cv2.fillConvexPoly(
                surface,
                np.int32(floor_px([[12, 0], [28.65, 0], [28.65, 15.24], [12, 15.24]])),
                255,
            )
            cv2.line(grid, (x, 0), (x, 2159), ICE, 18, 16)
            cv2.line(grid, (x, 0), (x, 2159), WHITE, 6, 16)
            cv2.copyTo(grid, surface, lights)
            opacity = min(0.80, (1 - t) * 4)
            stripe = cv2.cvtColor(lights, cv2.COLOR_RGB2GRAY)
            cv2.copyTo(
                cv2.addWeighted(view, 1 - opacity, lights, opacity, 0), stripe, view
            )
            shine = cv2.GaussianBlur(cv2.resize(lights, (960, 540)), (9, 9), 2)
            cv2.addWeighted(
                view, 1, cv2.resize(shine, (3840, 2160)), opacity * 0.7, 0, view
            )
            lights[:] = 0
        if 750 <= i <= CATCH:
            target = self.xy[i, 1]
            edges = np.roll(hull, -1, axis=0) - hull
            fraction = np.clip(
                ((target - hull) * edges).sum(axis=1) / (edges**2).sum(axis=1), 0, 1
            )
            k = np.argmin(
                np.linalg.norm(hull + fraction[:, None] * edges - target, axis=1)
            )
            edge = poly[[k, (k + 1) % len(poly)]]
            line(lights, edge, RED, 15)
            line(lights, edge, (255, 210, 201), 5)
        if PASS <= i <= 948:
            segment = floor_px(self.pass_path[: i - PASS + 1])
            line(view, segment, (15, 91, 76), 29)
            line(lights, segment, MINT, 20)
            line(lights, segment, (225, 255, 235), 7)
            cv2.circle(lights, tuple(np.int32(segment[-1])), 18, MINT, 7, 16)
        if i == CATCH or i == RELEASE:
            # Mark the two measurement instants with a moving floor bracket.
            phase = (n - (352 if i == CATCH else 551)) * 0.044
            for k, tint in [(1, ICE), (9, RED)]:
                for a in (phase, phase + np.pi):
                    arc = np.linspace(a, a + 1.32, 30)
                    line(
                        lights,
                        floor_px(
                            self.xy[i, k] + 0.60 * np.c_[np.sin(arc), np.cos(arc)]
                        ),
                        tint,
                        6,
                    )
        if 916 <= i < 1002:
            trail = floor_px(self.xy[max(910, i - 31) : i + 1, 9])
            for j in range(1, len(trail)):
                line(
                    lights,
                    trail[j - 1 : j + 1],
                    (253, 45, 75),
                    4 + round(17 * j / len(trail)),
                )
        for j, center in enumerate(self.xy[i]):
            focus = j == m["possession"] - 1 if m.get("possession") else False
            color = ICE if j < 5 else RED
            ring = floor_px(center + UNIT * (0.44 if focus else 0.36))
            line(view, ring, (23, 30, 45), 13, True)
            line(lights, ring, color, 8, True)
            if focus:
                line(lights, floor_px(center + UNIT * 0.51), WHITE, 4, True)
        illuminate(view, lights)
        # Alpha compositing in the subregion containing the court. Use the
        # native soft matte with a 3-frame max to protect fast-moving shoes.
        matte = cv2.resize(self.mask(i), (3840, 2160))
        keep = cv2.cvtColor(matte, cv2.COLOR_GRAY2RGB)
        cv2.add(
            cv2.multiply(base, keep, scale=1 / 255),
            cv2.multiply(view, cv2.bitwise_not(keep), scale=1 / 255),
            view,
        )
        return view

    def elevated(self, view, i, n):
        m = self.frames[i].metadata
        if CATCH <= i <= 995:
            joints = self.pose[i - POSE_IN]
            overlay = view.copy()
            for pts, color in zip(joints, [ICE, RED]):
                xy = np.rint(pts[:, :2] * 2).astype(int)
                for a, b in BONES:
                    if pts[a, 2] and pts[b, 2]:
                        line(overlay, xy[[a, b]], (8, 34, 53), 8)
                        line(overlay, xy[[a, b]], color, 4)
                for k in range(5, 17):
                    if pts[k, 2]:
                        cv2.circle(overlay, tuple(xy[k]), 7, color, -1, 16)
                        cv2.circle(overlay, tuple(xy[k]), 4, WHITE, -1, 16)
            cv2.addWeighted(overlay, 0.82, view, 0.18, 0, view)
        if i >= RELEASE:
            ink = np.zeros_like(view[:1024])
            if i < 1076:
                curve = m["curve"] * 2
                count = round((len(curve) - 1) * min(1, (i - RELEASE) / 79))
                for thick, color in (
                    (20, (255, 146, 21)),
                    (12, GOLD),
                    (5, (255, 255, 211)),
                ):
                    line(ink, curve[: count + 1], color, thick)
                if count and i < MAKE:
                    cv2.circle(ink, tuple(np.int32(curve[count])), 36, GOLD, 6, 16)
            if i >= MAKE:
                for delay in [0, 18, 36]:
                    t = (n - 781 - delay) / 55
                    if 0 < t < 1:
                        radius = int(60 + 161 * t)
                        cv2.ellipse(
                            ink,
                            tuple(np.int32(m["rim"] * 2)),
                            (radius, radius // 2),
                            0,
                            0,
                            360,
                            GOLD,
                            max(2, int((1 - t) * 18)),
                            16,
                        )
            illuminate(view[:1024], ink, 1.15)

    def geometry(self, i, small):
        f = self.frames[i]
        # Clip each cached Voronoi cell to the attacking half before measuring.
        cells = {
            k: clip_half_plane(cell, np.array([-1.0, 0.0]), -14.325)
            for k, cell in f.analytics.voronoi.items()
        }
        share = round(
            100 * sum(polygon_area(cells[k]) for k in range(1, 6)) / (14.325 * 15.24)
        )
        box = (12, 33, 274, 150) if small else (41, 65, 544, 418)
        x, y, w, h = box

        def point(data):
            return (np.asarray(data) - [14.325, 0]) * [w / 14.325, h / 15.24] + [x, y]

        pos = point(self.xy[i])
        radius = 8 if small else 15
        for _ in range(45):
            pos = np.clip(
                pos, [x + radius, y + radius], [x + w - radius, y + h - radius]
            )
            moved = False
            for j in range(10):
                for k in range(j):
                    delta = pos[j] - pos[k]
                    gap = np.hypot(*delta)
                    if gap < 2 * radius + 2:
                        shift = delta * (2 * radius + 2.25 - gap) / (2 * max(gap, 0.01))
                        pos[j] += shift
                        pos[k] -= shift
                        moved = True
            if not moved:
                break
        return cells, share, box, pos

    def board(self, i, small):
        cells, share, (x, y, w, h), pos = self.geometry(i, small)
        f = self.frames[i]
        width, height = (298, 194) if small else (625, 510)
        image = Image.new("RGB", (width * 2, height * 2), INK)
        hud = HUD(image)

        def point(data):
            return 2 * (
                (np.asarray(data) - [14.325, 0]) * [w / 14.325, h / 15.24] + [x, y]
            )

        def draw(points, color, size=1):
            hud.draw.line(
                [tuple(v) for v in point(points)],
                fill=color,
                width=round(size * 2),
                joint="curve",
            )

        for j, poly in cells.items():
            if len(poly) < 3:
                continue
            color = ICE if j <= 5 else RED
            hud.draw.polygon(
                [tuple(v) for v in point(poly)],
                fill=(*color, 36),
                outline=(*color, 110),
            )
        for col in np.arange(x, x + w, 26):
            hud.draw.line(
                (col * 2, y * 2, col * 2, (y + h) * 2), fill=(255, 255, 255, 12)
            )
        for row in np.arange(y, y + h, 26):
            hud.draw.line(
                (x * 2, row * 2, (x + w) * 2, row * 2), fill=(255, 255, 255, 12)
            )
        border = (144, 178, 211, 166)
        draw(
            [[14.325, 0], [28.65, 0], [28.65, 15.24], [14.325, 15.24], [14.325, 0]],
            border,
            1.5,
        )
        draw(
            [[28.65, 5.18], [22.86, 5.18], [22.86, 10.06], [28.65, 10.06]], border, 1.5
        )
        hoop = np.array([27.075, 7.62])
        angle = np.linspace(-np.arcsin(6.705 / 7.24), np.arcsin(6.705 / 7.24), 90)
        arc = hoop + 7.24 * np.c_[-np.cos(angle), np.sin(angle)]
        draw(np.vstack(([28.65, arc[0, 1]], arc, [28.65, arc[-1, 1]])), border, 1.5)
        draw(hoop + 0.23 * UNIT, WHITE, 2)
        draw([22.86, 7.62] + 1.83 * UNIT, border)
        draw(
            [14.325, 7.62]
            + 1.83
            * np.c_[np.cos(angles / 2 - np.pi / 2), np.sin(angles / 2 - np.pi / 2)],
            border,
        )
        hull = f.metadata["shell"]
        hud.draw.polygon([tuple(v) for v in point(hull)], fill=(*RED, 32))
        draw(np.vstack((hull, hull[0])), (*RED, 210), 1.5)
        if i > PASS:
            draw(self.pass_path[: i - PASS + 1], MINT, 2 if small else 4)
        if i >= CATCH:
            pts = self.xy[910 : min(i, RELEASE) + 1, 9]
            draw(pts, RED, 2 if small else 4)
            tip = point(pts[-1])
            heading = tip - point(pts[0])
            heading /= max(0.01, np.linalg.norm(heading))
            side = heading[::-1] * [-1, 1]
            hud.draw.polygon(
                [
                    tuple(tip),
                    *[
                        tuple(tip + (side * j - heading * 2) * (8 if small else 14))
                        for j in [-1, 1]
                    ],
                ],
                fill=RED,
            )
        if i >= RELEASE:
            flight = f.metadata["flight_xyz"]
            length = round((len(flight) - 1) * min(1, (i - RELEASE) / 79))
            draw(flight[: length + 1, :2], GOLD, 2 if small else 3)
        if i >= MAKE:
            for center, color in [
                (hoop, GOLD),
                (self.pass_end, MINT),
                (self.xy[RELEASE, 9], RED),
            ]:
                draw(center + 0.65 * UNIT, color, 2)
        for k, (px, py) in enumerate(pos, 1):
            color = ICE if k <= 5 else RED
            active = k == f.analytics.ball_handler_id
            radius = 8 if small else 15
            hud.draw.ellipse(
                (
                    (px - radius) * 2,
                    (py - radius) * 2,
                    (px + radius) * 2,
                    (py + radius) * 2,
                ),
                fill=color if active else INK,
                outline=color,
                width=3 if small else 4,
            )
            hud.label(
                px,
                py - 0.7,
                str(k),
                10 if small else 17,
                INK if active else color,
                "mm",
            )
        if small:
            hud.label(13, 16, "VORONOI", 14)
            hud.label(144, 16, f"NYK {share:02}%", 14, ICE, "mm")
            hud.label(284, 16, f"SAS {100 - share:02}%", 14, RED, "rm")
        else:
            hud.label(25, 30, "SPATIAL CONTROL (VORONOI)", 19)
            hud.label(414, 30, f"NYK {share:02}%", 20, ICE, "mm")
            hud.label(599, 30, f"SAS {100 - share:02}%", 20, RED, "rm")
            hud.label(500, 30, "·", 21, DIM, "mm")
        return image

    def telemetry(self, hud, i, wide):
        count, error, _ = self.metrics[i - FIRST]
        gap = self.gap[i]
        speed = self.speed[i]
        live = i >= CATCH
        if i >= RELEASE:
            gap = self.gap[RELEASE]
            speed = self.speed[RELEASE]
        angle = self.elbow(i) if live else None
        elbow = f"{angle:.0f}°" if angle is not None else "--"
        if live and angle is None:
            detected = (self.raw[i - POSE_IN, :, 5:, 2] >= 0.35).sum()
            elbow = f"{detected}/24"
        if wide:
            hud.rect((1430, 18, 1900, 101), (*INK, 211), 13, (70, 103, 131))
            hud.label(1448, 41, "10/10 IDs  ·  Z-MASK", 19, MINT)
            hud.label(1881, 41, f"H  {error:.2f} px", 19, WHITE, "rm")
            hud.label(1448, 77, f"GAP  {gap:.1f} m", 24, ICE)
            if live:
                hud.label(
                    1881,
                    77,
                    f"R ELBOW  {elbow}" if angle is not None else "POSE · 2 ACTORS",
                    21,
                    GOLD,
                    "rm",
                )
            else:
                hud.label(1881, 77, f"{int(count)} INLIERS", 18, DIM, "rm")
            return
        x = 650
        end = 1054
        for row in [840, 989, 1163]:
            hud.rect((625, row, 1079, row + 1), (255, 255, 255, 32))
        hud.rect((624, 840, 625, 1349), (255, 255, 255, 38))
        hud.label(x, 866, "HOMOGRAPHY  /  TRACKING", 18, DIM)
        hud.rect((x, 894, x + 10, 904), MINT, 5)
        hud.label(x + 21, 899, "LOCKED · 10/10 IDs", 21, MINT)
        hud.label(x, 935, "Z-MASK: ACTIVE", 19, WHITE)
        hud.label(end, 935, f"{int(count)} INLIERS", 17, DIM, "rm")
        hud.label(x, 966, "MEDIAN RESIDUAL", 17, DIM)
        hud.label(end, 966, f"{error:.2f} px", 23, ICE, "rm")
        hud.label(x, 1016, "DEFENDER GAP", 20, WHITE)
        hud.label(
            end,
            1016,
            "RELEASE" if i >= RELEASE else "CATCH" if i == CATCH else "SAS 10",
            17,
            GOLD if i >= RELEASE else DIM,
            "rm",
        )
        hud.label(x - 2, 1072, f"{gap:.1f}", 64, ICE)
        hud.label(x + 169 if gap >= 9.95 else x + 128, 1086, "m", 26, ICE)
        hud.label(end, 1053, "CLOSING SPEED", 16, DIM, "rm")
        hud.label(end, 1089, f"{max(0, speed):.1f} km/h", 24, RED, "rm")
        hud.rect((x, 1131, end, 1139), (33, 53, 74), 4)
        hud.rect((x, 1131, x + (end - x) * min(1, gap / 7.5), 1139), ICE, 4)
        if live:
            hud.label(
                x,
                1194,
                "R ELBOW · 2D" if angle is not None else "BODY JOINTS",
                18,
                DIM,
            )
            hud.label(end, 1194, elbow, 30, GOLD, "rm")
        else:
            hud.label(x, 1194, "EVENT STREAM", 18, DIM)
            hud.label(end, 1194, "NYK  /  SAS", 17, WHITE, "rm")
        events = [
            (FIRST, "5v5", "Half-court set", ICE),
            (610, "PASS", "Ball reversal", MINT),
            (691, "PASS", "Return pass", MINT),
            (752, "PASS", "Guard reset", MINT),
            (830, "SCREEN", "High pick", ICE),
            (867, "TRAP", "Two on the ball", RED),
            (890, "PASS", f"{self.distance:.1f} m to wing", MINT),
            (924, "CLOSEOUT", "SAS 10", RED),
            (971, "RELEASE", "Wing three", GOLD),
            (1052, "3PT MAKE", "+3 PTS", GOLD),
        ]
        for j, (_, tag, caption, tint) in enumerate(
            [e for e in events if e[0] <= i][::-1][:3]
        ):
            y = 1238 + 39 * j
            hud.rect((x, y - 15, x + 126, y + 15), (*tint, 28), 6, (*tint, 105))
            hud.label(x + 63, y, tag, 17, tint, "mm")
            hud.label(x + 143, y, caption, 19, WHITE if not j else DIM)

    def compose(self, view, i, n, wide):
        if wide:
            image = Image.fromarray(view)
            board = self.board(i, True)
            box = (2 * 1607, 2 * 878, 2 * 1905, 2 * 1072)
            pane = Image.blend(image.crop(box), board, 0.90)
            image.paste(pane, box[:2])
            scale = 1
            offset = 0
            top = 0
        else:
            left, width = self.camera[i]
            scale = 1080 / width
            offset = left * scale
            # Fit the tracked span without distorting people or the score bug.
            # Extend only crowd pixels into the overscan with a soft focus falloff.
            height = min(1680, round(2160 * 1080 / width))
            top = (1680 - height) // 2
            feed = cv2.resize(
                view[:, round(left * 2) : round((left + width) * 2)],
                (2160, height),
                interpolation=cv2.INTER_AREA,
            )
            if top:

                def extend(edge, amount):
                    sub = cv2.resize(edge, (360, 36), interpolation=cv2.INTER_AREA)
                    blur = cv2.GaussianBlur(sub, (15, 11), 3)
                    return cv2.resize(blur, (2160, amount))

                above = extend(feed[:220][::-1], top)
                below = extend(feed[-220:][::-1], 1680 - height - top)
                feed = np.vstack([above, feed, below])
                for band in [
                    feed[: top + 50],
                    feed[-(1680 - height - top + 50) :][::-1],
                ]:
                    fade = np.linspace(0.58, 1, len(band))[:, None, None]
                    band[:] = band * fade
            top /= 2
            image = Image.new("RGB", (2160, 2700), INK)
            image.paste(Image.fromarray(feed), (0, 0))
            image.paste(self.board(i, False), (0, 1680))
        hud = HUD(image)
        self.telemetry(hud, i, wide)
        slow = 455 <= n < 551 or 619 <= n < 899
        header = "COURTVISION PRO  |  SINGLE-CAM 5v5 · SEG+POSE · 60FPS"
        size = 18 if wide else 16
        end = 30 + hud.draw.textlength(header, font=font(size)) / 2
        hud.rect((14, 14, end + 14, 47), (*INK, 215), 8)
        hud.label(28, 30, header, size)
        if slow:
            end = end if wide else 965
            hud.rect((end + 22, 14, end + 99, 47), (*INK, 220), 8)
            hud.label(end + 60, 30, "0.5×", 18, GOLD, "mm")

        def loc(pt):
            return np.array(pt) * scale + [-offset, top]

        feet = [loc(p.foot) for p in self.frames[i].players]
        if 775 <= i < 889:
            x, y = feet[0]
            hud.pill(x, y - 285 * scale, "HANDLER", 20 if wide else 17, ICE)
        if 853 <= i < 923:
            x, y = feet[1]
            hud.pill(
                x + 38 * scale, y - 362 * scale, "OPEN WING", 21 if wide else 18, MINT
            )
        if CATCH <= i <= 982:
            x, y = (feet[1] + feet[9]) / 2
            gap = self.gap[min(i, RELEASE)]
            label = (
                f"GAP: {self.gap[CATCH]:.1f} m"
                if i == CATCH
                else f"GAP: {self.gap[CATCH]:.1f} → {gap:.1f} m"
            )
            hud.pill(x + 167 * scale, y + 92 * scale, label, 24 if wide else 21, WHITE)
        if i >= MAKE:
            x, y = loc(self.frames[i].metadata["rim"])
            hud.pill(
                x - 242 * scale,
                y + 88 * scale,
                "MAKE · +3 PTS",
                34 if wide else 29,
                GOLD,
                True,
            )
        size = (1920, 1080) if wide else (1080, 1350)
        return cv2.resize(np.asarray(image), size, interpolation=cv2.INTER_LANCZOS4)


def encode(pipe, size, destination):
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        size,
        "-r",
        "60000/1001",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "16",
        "-profile:v",
        "high",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    return pipe.enter_context(subprocess.Popen(cmd, stdin=subprocess.PIPE))


def render(output):
    from contextlib import ExitStack

    cv2.setNumThreads(5)
    play = Replay()
    output.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output) as temp, ExitStack() as stack:
        paths = [
            Path(temp) / f"demo_{label}_v3_apex_{aspect}.mp4"
            for label, aspect in [("linkedin", "4x5"), ("widescreen", "16x9")]
        ]
        encoders = [
            encode(stack, size, dest)
            for size, dest in zip(["1080x1350", "1920x1080"], paths)
        ]
        video = cv2.VideoCapture(str(SOURCE))
        video.set(1, timing(0))
        previous = timing(0) - 1
        for n in range(COUNT):
            i = timing(n)
            changed = i != previous
            if changed:
                for _ in range(previous + 1, i):
                    video.grab()
                ok, frame = video.read()
                if not ok:
                    raise OSError(i)
                previous = i
            if changed or i in [CATCH, RELEASE] or MAKE <= i < 1099 or n == 899:
                if changed or i in [CATCH, RELEASE]:
                    floor = play.floor(frame, i, n)
                view = floor.copy()
                play.elevated(view, i, n)
                outputs = [play.compose(view, i, n, wide) for wide in (False, True)]
            if n == 0:
                opening = outputs
            remaining = (COUNT - 1 - n) / FPS
            for j, proc in enumerate(encoders):
                image = outputs[j]
                if remaining < 0.35:
                    t = 1 - remaining / 0.35
                    weight = t * t * (3 - 2 * t)
                    image = cv2.addWeighted(image, 1 - weight, opening[j], weight, 0)
                    active = outputs[j] if t < 0.5 else opening[j]
                    # Preserve a single set of labels throughout the seam.
                    regions = (
                        [np.s_[:50, :800], np.s_[840:, :]]
                        if not j
                        else [np.s_[:110, :], np.s_[875:, 1600:]]
                    )
                    for roi in regions:
                        image[roi] = cv2.convertScaleAbs(
                            active[roi], alpha=min(1, abs(weight - 0.5) * 3)
                        )
                proc.stdin.write(image.tobytes())
            if n % 50 == 0:
                print(n, i, flush=True)
        video.release()
        for proc in encoders:
            proc.stdin.close()
        if any(proc.wait() for proc in encoders):
            raise RuntimeError("Encoding failed")
        for file in paths:
            file.replace(output / file.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    render(parser.parse_args().output)
