from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import hashlib

COURT_LENGTH = 28.65
COURT_WIDTH = 15.24
COURT_CORNERS = np.array([[0, 0], [COURT_LENGTH, 0], [COURT_LENGTH, COURT_WIDTH], [0, COURT_WIDTH]], dtype=np.float32)


def order_quad(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ordered = points[np.argsort(angles)]
    start = np.argmin(ordered.sum(axis=1))
    return np.roll(ordered, -start, axis=0)


class AutoCourtLineDetector:
    def detect(self, frame: np.ndarray) -> np.ndarray | None:
        height, width = frame.shape[:2]
        small = cv2.resize(frame, (960, int(960 * height / width)))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, np.array([0, 0, 145]), np.array([180, 85, 255]))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        mask = cv2.bitwise_or(white, cv2.Canny(gray, 80, 190))
        lines = cv2.HoughLinesP(mask, 1, np.pi / 360, 80, minLineLength=150, maxLineGap=25)
        if lines is None or len(lines) < 4:
            return None
        groups = []
        for raw in lines[:, 0]:
            x1, y1, x2, y2 = map(float, raw)
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
            length = np.hypot(x2 - x1, y2 - y1)
            groups.append((angle, length, np.array([x1, y1, x2, y2])))
        best = None
        for i, first in enumerate(groups):
            for second in groups[i + 1:]:
                separation = abs(first[0] - second[0])
                separation = min(separation, 180 - separation)
                if not 25 < separation < 155:
                    continue
                score = first[1] + second[1]
                if best is None or score > best[0]:
                    best = (score, first, second)
        if best is None:
            return None
        first, second = best[1], best[2]
        family_a = [line for line in groups if self._angle_distance(line[0], first[0]) < 13]
        family_b = [line for line in groups if self._angle_distance(line[0], second[0]) < 13]
        if len(family_a) < 2 or len(family_b) < 2:
            return None
        family_a = sorted(family_a, key=lambda item: item[1], reverse=True)[:6]
        family_b = sorted(family_b, key=lambda item: item[1], reverse=True)[:6]
        for a1 in family_a:
            for a2 in family_a:
                if np.array_equal(a1[2], a2[2]):
                    continue
                for b1 in family_b:
                    for b2 in family_b:
                        if np.array_equal(b1[2], b2[2]):
                            continue
                        quad = [self._intersection(a[2], b[2]) for a, b in [(a1, b1), (a2, b1), (a2, b2), (a1, b2)]]
                        if any(point is None for point in quad):
                            continue
                        quad = np.array(quad, dtype=np.float32)
                        if np.all(np.isfinite(quad)) and abs(cv2.contourArea(order_quad(quad))) > small.shape[0] * small.shape[1] * 0.12:
                            quad[:, 0] *= width / small.shape[1]
                            quad[:, 1] *= height / small.shape[0]
                            return order_quad(quad)
        return None

    @staticmethod
    def _angle_distance(a: float, b: float) -> float:
        difference = abs(a - b) % 180
        return min(difference, 180 - difference)

    @staticmethod
    def _intersection(first: np.ndarray, second: np.ndarray) -> np.ndarray | None:
        x1, y1, x2, y2 = first
        x3, y3, x4, y4 = second
        denominator = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(denominator) < 1e-5:
            return None
        px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denominator
        py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denominator
        return np.array([px, py])


class HomographyMapper:
    def __init__(self, config: dict, frame_shape: tuple[int, int], calibration_path: Path | None = None):
        self.length = config.get("length_m", COURT_LENGTH)
        self.width = config.get("width_m", COURT_WIDTH)
        self.alpha = config.get("homography_alpha", 0.2)
        self.frame_shape = frame_shape
        self.auto = AutoCourtLineDetector()
        self.matrix: np.ndarray | None = None
        self.calibrated = False
        self.reference_time = 0.0
        self.additional_references: list[dict] = []
        self.sequence_matrices: np.ndarray | None = None
        path = calibration_path or Path(config.get("calibration", "assets/calibration.json"))
        self.source_digest = None
        if path.exists():
            data = json.loads(path.read_text())
            self.source_digest = data.get("sha256")
            source = np.array(data["source"], dtype=np.float32)
            saved_shape = data.get("frame_size")
            if saved_shape:
                source[:, 0] *= frame_shape[1] / saved_shape[0]
                source[:, 1] *= frame_shape[0] / saved_shape[1]
            destination = np.array(data.get("destination", COURT_CORNERS), dtype=np.float32)
            self.matrix = cv2.findHomography(source, destination, 0)[0]
            self.matrix /= self.matrix[2, 2]
            self.calibrated = True
            self.reference_time = float(data.get("reference_time", 0.0))
            self.additional_references = data.get("additional_references", [])
            for reference in self.additional_references:
                reference["source"] = np.asarray(reference["source"], dtype=np.float32)
                if saved_shape:
                    reference["source"][:, 0] *= frame_shape[1] / saved_shape[0]
                    reference["source"][:, 1] *= frame_shape[0] / saved_shape[1]

    @staticmethod
    def _normalize(matrix: np.ndarray) -> np.ndarray:
        matrix = np.asarray(matrix, dtype=np.float64)
        denominator = matrix[2, 2]
        if abs(denominator) < 1e-9:
            denominator = np.linalg.norm(matrix) or 1.0
        return matrix / denominator

    @staticmethod
    def _flow(previous, current, seed=None):
        """Track static scenery and court texture. Exclude the score strip."""
        h, w = previous.shape
        mask = np.zeros_like(previous)
        mask[int(h*.04):int(h*.83), 12:w-12] = 255
        points = cv2.goodFeaturesToTrack(previous, 1300, .003, 10, mask=mask, blockSize=5)
        if points is None or len(points) < 32:
            return None
        initial = cv2.perspectiveTransform(points, seed) if seed is not None else None
        tracked, status, error = cv2.calcOpticalFlowPyrLK(
            previous, current, points, initial, winSize=(19, 19), maxLevel=3 if seed is None else 1,
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW if seed is not None else 0)
        good = ((status == 1) & (error < (23 if seed is None else 29))).ravel()
        if good.sum() < 28:
            return None
        src, dst = points[good, 0], tracked[good, 0]
        matrix, keep = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 1.7, maxIters=2500)
        if matrix is None or keep.sum() < 25 or not np.isfinite(matrix).all():
            return None
        inliers = src[keep.ravel() > 0]
        if cv2.contourArea(cv2.convexHull(inliers)) < .105*w*h:
            return None
        corners = np.float32([[[0,0],[w,0],[w,h],[0,h]]])
        predicted = corners if seed is None else cv2.perspectiveTransform(corners, seed)
        shift = cv2.perspectiveTransform(corners, matrix) - predicted
        if np.max(np.linalg.norm(shift, axis=2)) > w * (.14 if seed is None else .024):
            return None
        return matrix

    def prepare(self, input_path: Path, total_frames: int, fps: float) -> None:
        if self.source_digest and hashlib.sha256(input_path.read_bytes()).hexdigest() != self.source_digest:
            raise ValueError("Calibration belongs to a different clip. Select the matching calibration file.")
        if not self.calibrated or total_frames < 2:
            return
        anchors = {round(self.reference_time * fps): self.matrix}
        for ref in self.additional_references:
            destination = np.float32(ref.get("destination", COURT_CORNERS))
            anchors[round(ref["reference_time"] * fps)] = cv2.findHomography(ref["source"], destination, 0)[0]
        scale = min(1., 960 / self.frame_shape[1])
        resize = np.diag([scale, scale, 1.])
        inverse = np.linalg.inv(resize)
        capture = cv2.VideoCapture(str(input_path))
        transforms = [np.eye(3)]
        misses = []
        previous = None
        # Re-match to a local keyframe to limit accumulated subpixel drift.
        for i in range(max(total_frames, max(anchors)+1)):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Missing registration frame {i}")
            gray = cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale,
                                          interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            if previous is not None:
                step = self._flow(previous, gray)
                if step is None:
                    misses.append(i)
                    step = np.eye(3)
                camera = step @ transforms[-1]
                if i - key_index >= 2:
                    seed = camera @ np.linalg.inv(transforms[key_index])
                    direct = self._flow(key, gray, seed)
                    if direct is not None:
                        camera = direct @ transforms[key_index]
                transforms.append(self._normalize(camera))
            if i % 15 == 0:
                key, key_index = gray, i
            previous = gray
        capture.release()
        cameras = [inverse @ c @ resize for c in transforms]
        # Express every anchor in frame-zero coordinates, blend image points
        # instead of arbitrary homogeneous coefficients. Filter only drift,
        # leaving measured rotation, pan and zoom at their original timestamps.
        keys = sorted(anchors)
        fixed = np.stack([cv2.perspectiveTransform(COURT_CORNERS[None],
                          np.linalg.inv(anchors[k] @ cameras[k]))[0] for k in keys])
        path = np.stack([np.interp(np.arange(total_frames), keys, col)
                         for col in fixed.reshape(len(keys), -1).T], axis=1).reshape(-1,4,2)
        for order in (path, path[::-1]):
            for i in range(1, len(order)):
                order[i] = self.alpha*order[i] + (1-self.alpha)*order[i-1]
        self.sequence_matrices = np.stack([
            self._normalize(cv2.getPerspectiveTransform(np.float32(quad), COURT_CORNERS)
                            @ np.linalg.inv(camera)) for quad, camera in zip(path, cameras)])
        print(f"Registration: {len(keys)} landmark sets, {len(misses)} lost flow frames {misses[:10]}")
        
    def update(self, frame: np.ndarray, force: bool = False, index: int = 0) -> np.ndarray:
        if self.sequence_matrices is not None and index < len(self.sequence_matrices):
            return self.sequence_matrices[index]
        if self.calibrated or (self.matrix is not None and not force):
            return self.matrix
        points = self.auto.detect(frame)
        if points is None:
            height, width = frame.shape[:2]
            points = np.array([
                [0.08 * width, 0.91 * height], [0.92 * width, 0.91 * height],
                [0.73 * width, 0.22 * height], [0.27 * width, 0.22 * height],
            ], dtype=np.float32)
        destination = COURT_CORNERS.copy()
        destination[:, 0] *= self.length / COURT_LENGTH
        destination[:, 1] *= self.width / COURT_WIDTH
        candidate = cv2.getPerspectiveTransform(order_quad(points), destination)
        candidate /= candidate[2, 2]
        self.matrix = candidate if self.matrix is None else self.alpha * candidate + (1 - self.alpha) * self.matrix
        self.matrix /= self.matrix[2, 2]
        return self.matrix

    def project(self, points: np.ndarray, matrix: np.ndarray | None = None) -> np.ndarray:
        matrix = self.matrix if matrix is None else matrix
        array = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
        projected = cv2.perspectiveTransform(array, matrix).reshape(-1, 2)
        return projected[0] if np.asarray(points).ndim == 1 else projected


def save_calibration(path: Path, source: np.ndarray, destination: np.ndarray, frame_shape: tuple[int, int], reference_time: float = 0.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "source": np.asarray(source).tolist(),
        "destination": np.asarray(destination).tolist(),
        "frame_size": [frame_shape[1], frame_shape[0]],
        "reference_time": reference_time,
    }, indent=2))




def reconstruct_flight(frames, samples, start, end, fps, shooter, rim):
    """Fit a gravity-constrained arc to observed centres in a panning camera.

    A calibrated floor and a known backboard end constrain XY. The rim sets
    the vertical scale at contact. Fit the depth component of the vertical
    axis along with the release offset, using a common optical centre.
    """
    from scipy.optimize import least_squares
    hoop = np.array([COURT_LENGTH-1.575,COURT_WIDTH/2,3.048])
    origin = next(p.court for p in frames[start].players if p.track_id == shooter)
    ref = frames[end].homography
    inverse = np.linalg.inv(ref)
    base = inverse @ np.r_[hoop[:2],1.]
    duration = (end-start)/fps

    def path(t, params):
        release = np.array([*origin,0])+params[:3]
        points = release+t[:,None]*(hoop-release)
        points[:,2] += 4.905*duration**2*t*(1-t)
        return points

    def projection(xyz, params):
        depth = base[2]*(1+params[3]*hoop[2])
        axis = (np.r_[rim,1.]*depth-base)/hoop[2]
        return np.c_[xyz[:,:2],np.ones(len(xyz))] @ inverse.T + xyz[:,2,None]*axis

    t = np.array([(i-start)/(end-start) for i,_ in samples])
    xy = np.stack([pt for _,pt in samples])
    pan = np.stack([np.linalg.inv(frames[i].homography)@ref for i,_ in samples])

    def error(params):
        world=path(t,params)
        uv=np.einsum("ijk,ik->ij",pan,projection(world,params))
        return (uv[:,:2]/uv[:,2,None]-xy).ravel()

    params=least_squares(error,[.35,.2,2.6,-.006],loss="soft_l1",f_scale=4,
                         bounds=([-.4,-.8,2.05,-.025],[1.25,1.25,3.10,.01])).x
    world=path(np.linspace(0,1,181),params)
    flat=projection(world,params)@ref.T
    # Absorb residual lens error and registration drift with a smooth image
    # correction. Keep the endpoint pinned to the observed rim.
    residual = -error(params).reshape(-1,2)
    model = np.polyfit(np.r_[t,1.],np.vstack([residual,[0,0]]),3,
                       w=np.r_[np.ones(len(t)),12.])
    correction = np.vander(np.linspace(0,1,len(world)),4)@model
    return world,flat,correction
