from __future__ import annotations

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

from .schema import Ball, Detection

PERSON_CLASS = 0
SPORTS_BALL_CLASS = 32


class ObjectDetector:
    def __init__(self, config: dict):
        self.config = config
        from ultralytics import YOLO
        self.model = YOLO(config["weights"])
        self.hoop = HoopDetector()
        self.person_filter = CourtPersonFilter(
            court_filter=config.get("court_filter", True),
            referee_filter=config.get("referee_filter", True),
        )
        self.previous_ball: np.ndarray | None = None
        self.ball_missing = 0

    def detect(self, frame: np.ndarray) -> tuple[list[Detection], Detection | None, np.ndarray | None]:
        device = self.config.get("device", "auto")
        if device == "auto":
            device = None
        result = self.model.predict(
            frame,
            conf=min(self.config.get("confidence", 0.35), self.config.get("ball_confidence", 0.15)),
            iou=self.config.get("iou", 0.55),
            imgsz=self.config.get("image_size", 1280),
            classes=[PERSON_CLASS, SPORTS_BALL_CLASS],
            device=device,
            verbose=False,
        )[0]
        players, balls = [], []
        if result.boxes is not None:
            for box in result.boxes.cpu():
                class_id = int(box.cls.item())
                detection = Detection(
                    bbox=box.xyxy[0].cpu().numpy().astype(np.float32),
                    confidence=float(box.conf.item()),
                    class_id=class_id,
                )
                if class_id == PERSON_CLASS and detection.confidence >= self.config.get("confidence", 0.35):
                    players.append(detection)
                elif class_id == SPORTS_BALL_CLASS and detection.confidence >= self.config.get("ball_confidence", 0.15):
                    width = detection.bbox[2] - detection.bbox[0]
                    height = detection.bbox[3] - detection.bbox[1]
                    short = frame.shape[0]
                    if .007 * short <= min(width, height) and max(width, height) <= .049 * short and 0.58 < width / max(height, 1) < 1.72:
                        balls.append(detection)
        if balls and self.previous_ball is not None and self.ball_missing < 25:
            ball = min(balls, key=lambda item: np.linalg.norm((item.bbox[:2] + item.bbox[2:]) / 2 - self.previous_ball) - item.confidence * 60)
            center = (ball.bbox[:2] + ball.bbox[2:]) / 2
            if np.linalg.norm(center - self.previous_ball) > 240:
                ball = max(balls, key=lambda item: item.confidence)
        else:
            ball = max(balls, key=lambda item: item.confidence, default=None)
        if ball is not None:
            self.previous_ball = (ball.bbox[:2] + ball.bbox[2:]) / 2
            self.ball_missing = 0
        else:
            self.ball_missing += 1
        return self.person_filter.filter(frame, players), ball, self.hoop.detect(frame)


class CourtPersonFilter:
    def __init__(self, court_filter: bool = True, referee_filter: bool = True):
        self.court_filter = court_filter
        self.referee_filter = referee_filter

    @staticmethod
    def court_mask(frame: np.ndarray) -> np.ndarray:
        height, width = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        wood = cv2.inRange(hsv, np.array([3, 12, 55]), np.array([48, 245, 255]))
        painted = cv2.inRange(hsv, np.array([85, 45, 30]), np.array([140, 255, 255]))
        mask = cv2.bitwise_or(wood, painted)
        open_size = max(5, int(width / 110) | 1)
        close_size = max(15, int(width / 32) | 1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((open_size, open_size), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((close_size, close_size), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        region = np.zeros_like(mask)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) > width * height * 0.06:
                cv2.drawContours(region, [cv2.convexHull(largest)], -1, 255, -1)
        if cv2.countNonZero(region) == 0:
            region[int(height * 0.25):] = 255
        kernel = np.ones((max(19, int(height * 0.10) | 1), max(25, int(width * 0.07) | 1)), np.uint8)
        return cv2.dilate(region, kernel)

    @staticmethod
    def probable_referee(frame: np.ndarray, bbox: np.ndarray) -> bool:
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        box_width, box_height = x2 - x1, y2 - y1
        left, right = max(0, int(x1 + box_width * .2)), min(width, int(x2 - box_width * .2))
        top, bottom = max(0, int(y1 + box_height * .12)), min(height, int(y1 + box_height * .55))
        if right - left < 6 or bottom - top < 10:
            return False
        crop = frame[top:bottom, left:right]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        dark = np.mean(gray < 65)
        bright = np.mean(gray > 170)
        columns = np.mean(gray, axis=0)
        dark_columns = np.mean(columns < 85)
        bright_columns = np.mean(columns > 150)
        return (
            dark > .10 and bright > .10 and dark_columns > .09 and bright_columns > .15
            and np.mean(hsv[:, :, 1]) < 85 and np.std(columns) > 27
        )

    def filter(self, frame: np.ndarray, detections: list[Detection]) -> list[Detection]:
        mask = self.court_mask(frame) if self.court_filter else None
        filtered = []
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox
            if y2 - y1 < frame.shape[0] * .030 or y2 >= frame.shape[0] * .985:
                continue
            if mask is not None:
                x = int(np.clip((x1 + x2) / 2, 0, frame.shape[1] - 1))
                y = int(np.clip(y2 - 2, 0, frame.shape[0] - 1))
                foot_left = max(0, int(x1))
                foot_right = min(frame.shape[1], int(x2) + 1)
                foot_top = max(0, int(y1 + (y2 - y1) * 0.65))
                lower_region = mask[foot_top:min(frame.shape[0], int(y2) + 2), foot_left:foot_right]
                lower_coverage = cv2.countNonZero(lower_region) / max(lower_region.size, 1)
                if mask[y, x] == 0 and lower_coverage < 0.12:
                    continue
            if self.referee_filter and self.probable_referee(frame, detection.bbox):
                continue
            filtered.append(detection)
        return filtered


class HoopDetector:
    def __init__(self):
        self.previous: np.ndarray | None = None
        self.missing = 0

    def detect(self, frame: np.ndarray) -> np.ndarray | None:
        height, width = frame.shape[:2]
        roi = frame[: int(height * 0.78)]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([3, 130, 90]), np.array([28, 255, 255]))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if not 12 < area < width * height * 0.006:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            aspect = w / max(h, 1)
            perimeter = cv2.arcLength(contour, True)
            circularity = 4 * np.pi * area / max(perimeter * perimeter, 1)
            if 0.65 < aspect < 2.8 and circularity > 0.18:
                score = circularity * np.sqrt(area) / (1 + abs(aspect - 1.4))
                candidates.append((score, np.array([x + w / 2, y + h / 2], dtype=np.float32)))
        if candidates:
            center = max(candidates, key=lambda item: item[0])[1]
            self.previous = center if self.previous is None else 0.55 * self.previous + 0.45 * center
            self.missing = 0
            return self.previous.copy()
        self.missing += 1
        if self.previous is not None and self.missing <= 20:
            return self.previous.copy()
        return None


class BallTrajectoryInterpolator:
    def __init__(self, max_gap: int = 12):
        self.max_gap = max_gap

    def interpolate(self, observations: dict[int, Detection], total_frames: int) -> dict[int, Ball]:
        result = {
            index: Ball(
                center=np.array([(det.bbox[0] + det.bbox[2]) / 2, (det.bbox[1] + det.bbox[3]) / 2], dtype=np.float32),
                confidence=det.confidence,
            )
            for index, det in observations.items()
        }
        known = sorted(observations)
        for left, right in zip(known, known[1:]):
            gap = right - left - 1
            if gap == 0 or gap > self.max_gap:
                continue
            before = [index for index in known if index <= left][-3:]
            after = [index for index in known if index >= right][:3]
            support = before + after
            positions = {
                index: np.array([
                    (observations[index].bbox[0] + observations[index].bbox[2]) / 2,
                    (observations[index].bbox[1] + observations[index].bbox[3]) / 2,
                ])
                for index in support
            }
            for axis in range(2):
                values = np.array([positions[index][axis] for index in support])
                if len(support) >= 4:
                    curve = PchipInterpolator(support, values)
                elif len(support) == 3:
                    curve = np.poly1d(np.polyfit(support, values, 2))
                else:
                    curve = np.poly1d(np.polyfit(support, values, 1))
                for index in range(left + 1, right):
                    center = result.get(index, Ball(np.zeros(2, dtype=np.float32), 0.0, True)).center
                    center[axis] = float(curve(index))
                    result[index] = Ball(center=center, confidence=0.0, interpolated=True)
        return {index: ball for index, ball in result.items() if 0 <= index < total_frames}


def ball_region(review, index, width):
    """Optional review-guided region for small-ball recovery on a specific edit."""
    scale = width / review["review_width"]
    for start, end, identity in review["possession"]:
        if start <= index <= end:
            xy = np.asarray(review["feet"])[:,2*identity-2:2*identity]
            point = np.array([np.interp(index, review["frames"], axis) for axis in xy.T])
            return (point-[0,review["review_width"]*.067])*scale
    return np.array([np.interp(index,*np.array(review["passes"])[:,[0,i]].T) for i in (1,2)])*scale


def recover_ball(detector, frame, region, initial):
    """Run a local second look at 1280. Reject logos, heads and distant clutter."""
    h,w = frame.shape[:2]
    x,y = np.int32(np.clip(region-[w*.17,h*.20], 0, [w*.66,h*.6]))
    crop = frame[y:y+int(h*.4),x:x+int(w*.34)]
    options = [initial] if initial is not None else []
    boxes = detector.model.predict(crop, imgsz=detector.config["image_size"],
            conf=detector.config["ball_confidence"], classes=[SPORTS_BALL_CLASS],
            device=detector.config["device"], verbose=False)[0].boxes.cpu()
    for box in boxes:
        rect = box.xyxy[0].numpy()+np.float32([x,y,x,y])
        options.append(Detection(rect, float(box.conf.item()), SPORTS_BALL_CLASS))
    valid = []
    for det in options:
        a,b,c,d = np.int32(det.bbox)
        size = (c-a+d-b)/2
        if not .013*h < size < .041*h or not .65 < (c-a)/max(1,d-b) < 1.54:
            continue
        cx,cy=(a+c)//2,(b+d)//2
        if np.linalg.norm((np.array([cx,cy])-region)/[w*.097,h*.153]) > 1:
            continue
        k = int(size*.27)
        blue,green,red = np.median(frame[cy-k:cy+k,cx-k:cx+k],axis=(0,1))
        if red < green+32 or red < blue+42 or red>209 or blue > green+3:
            continue
        valid.append(det)
    return max(valid, key=lambda d:d.confidence, default=None)


def hardwood_ball(frame, region, radius):
    """Clip-calibrated secondary colour/shape detector for blurred dribbles."""
    x,y = np.int32(region)
    top,left = max(0,y-155),max(0,x-178)
    crop = frame[top:y+155,left:x+178]
    blue,green,red = cv2.split(crop.astype(np.float32))
    error = ((red-144)/43)**2 + ((red-green-62)/21)**2 + ((green-blue-16)/21)**2
    likelihood = cv2.resize(np.exp(-.5*error), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    axis = np.arange(-14,15)
    r = np.hypot(axis[:,None],axis)
    inner = (r < .455*radius).astype(np.float32)
    ring = ((r > radius*.56) & (r < radius*.80)).astype(np.float32)
    scores = cv2.filter2D(likelihood,-1,inner/inner.sum() - .85*ring/ring.sum())
    _, score, _, (cx,cy) = cv2.minMaxLoc(scores)
    if score < .52:
        return None
    center = np.float32([left+2*cx,top+2*cy])
    return Detection(np.r_[center-radius,center+radius],score,SPORTS_BALL_CLASS)
