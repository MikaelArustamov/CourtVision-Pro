from __future__ import annotations

from collections import defaultdict, deque

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans


class TeamClassifier:
    def __init__(self, config: dict):
        self.window = config.get("rolling_window", 45)
        self.min_samples = config.get("min_samples", 4)
        self.capacity = config.get("max_players_per_team", 5)
        self.samples: dict[int, list[np.ndarray]] = defaultdict(list)
        self.votes: dict[int, deque] = defaultdict(lambda: deque(maxlen=self.window))
        self.locked: dict[int, int] = {}
        self.centers: np.ndarray | None = None

    def torso_feature(self, frame: np.ndarray, bbox: np.ndarray) -> np.ndarray | None:
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        box_width, box_height = x2 - x1, y2 - y1
        left = max(0, int(x1 + 0.30 * box_width))
        right = min(width, int(x2 - 0.30 * box_width))
        top = max(0, int(y1 + 0.20 * box_height))
        bottom = min(height, int(y1 + 0.55 * box_height))
        if right - left < 5 or bottom - top < 7:
            return None
        crop = frame[top:bottom, left:right]
        crop = cv2.resize(crop, (40, 64), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
        skin_hsv = cv2.inRange(hsv, np.array([0, 32, 45]), np.array([25, 225, 255]))
        skin_ycc = cv2.inRange(ycrcb, np.array([0, 137, 75]), np.array([255, 182, 133]))
        valid = ((skin_hsv == 0) & (skin_ycc == 0) & (hsv[:, :, 2] > 28)).astype(np.uint8)
        valid[:, :4] = 0
        valid[:, -4:] = 0
        if cv2.countNonZero(valid) < 40:
            valid = ((skin_ycc == 0) & (hsv[:, :, 2] > 25)).astype(np.uint8)
        pixels = crop[valid.astype(bool)]
        hsv_pixels = hsv[valid.astype(bool)]
        if len(pixels) < 10:
            return None
        lab = cv2.cvtColor(pixels.reshape(1, -1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
        median = np.median(lab, axis=0) / 255.0
        saturation = hsv_pixels[:, 1].astype(np.float32) / 255.0
        saturated = hsv_pixels[saturation > 0.22, 0]
        if len(saturated):
            hue_hist = cv2.calcHist([saturated], [0], None, [12], [0, 180]).flatten()
            hue_hist /= max(hue_hist.sum(), 1)
        else:
            hue_hist = np.zeros(12, dtype=np.float32)
        saturation_mean = float(np.mean(saturation))
        return np.concatenate([
            median * np.array([1.6, 1.0, 1.0]),
            hue_hist * saturation_mean * 0.65,
            [saturation_mean, float(np.std(lab[:, 0]) / 255.0)],
        ]).astype(np.float32)

    @staticmethod
    def _ordered_centers(features: np.ndarray) -> np.ndarray:
        centers = KMeans(n_clusters=2, n_init=10, random_state=7).fit(features).cluster_centers_
        return centers[np.argsort(centers[:, 0])[::-1]]

    def _assignment_costs(self, players: list, features: dict[int, np.ndarray]) -> np.ndarray:
        costs = np.full((len(players), 2), 0.7, dtype=np.float32)
        for index, player in enumerate(players):
            feature = features.get(player.track_id)
            if feature is not None and self.centers is not None:
                costs[index] = np.linalg.norm(self.centers - feature, axis=1)
            votes = self.votes.get(player.track_id)
            if votes:
                probability = float(np.mean(votes))
                costs[index, 0] += 0.32 * probability
                costs[index, 1] += 0.32 * (1.0 - probability)
            if player.track_id in self.locked:
                costs[index, self.locked[player.track_id]] -= 0.16
        return costs

    def _balanced_labels(self, players: list, features: dict[int, np.ndarray]) -> dict[int, int]:
        if not players:
            return {}
        costs = self._assignment_costs(players, features)
        slots = np.repeat(np.arange(2), self.capacity)
        rows, columns = linear_sum_assignment(costs[:, slots])
        labels = {players[row].track_id: int(slots[column]) for row, column in zip(rows, columns)}
        for player in players:
            labels.setdefault(player.track_id, -1)
        return labels

    def update(self, frame: np.ndarray, players: list) -> None:
        current: dict[int, np.ndarray] = {}
        for player in players:
            feature = self.torso_feature(frame, player.bbox)
            if feature is None:
                continue
            self.samples[player.track_id].append(feature)
            self.samples[player.track_id] = self.samples[player.track_id][-self.window:]
            current[player.track_id] = feature
        if len(current) >= 4:
            features = np.stack(list(current.values()))
            candidate = self._ordered_centers(features)
            self.centers = candidate if self.centers is None else 0.82 * self.centers + 0.18 * candidate
        labels = self._balanced_labels(players, current)
        for player in players:
            label = labels[player.track_id]
            if label >= 0:
                self.votes[player.track_id].append(label)
                player.team = int(np.mean(self.votes[player.track_id]) >= 0.5)
            else:
                player.team = -1

    def remap_tracks(self, mapping: dict[int, int]) -> None:
        samples: dict[int, list[np.ndarray]] = defaultdict(list)
        votes: dict[int, deque] = defaultdict(lambda: deque(maxlen=self.window))
        for old_id, values in self.samples.items():
            samples[mapping.get(old_id, old_id)].extend(values)
        for old_id, values in self.votes.items():
            votes[mapping.get(old_id, old_id)].extend(values)
        self.samples = {
            track_id: values[-self.window * 2:] for track_id, values in samples.items()
        }
        self.votes = votes
        self.locked = {}

    def finalize(self, frames: list) -> None:
        eligible = {track_id: values for track_id, values in self.samples.items() if len(values) >= self.min_samples}
        if len(eligible) >= 2:
            track_ids = sorted(eligible)
            signatures = np.stack([np.median(eligible[track_id], axis=0) for track_id in track_ids])
            self.centers = self._ordered_centers(signatures)
            distances = np.linalg.norm(signatures[:, None, :] - self.centers[None, :, :], axis=2)
            self.locked = dict(zip(track_ids, map(int, np.argmin(distances, axis=1))))
        elif eligible:
            self.locked = {next(iter(eligible)): 0}
        for frame in frames:
            features = {
                player.track_id: np.median(self.samples[player.track_id], axis=0)
                for player in frame.players if player.track_id in eligible
            }
            labels = self._balanced_labels(frame.players, features)
            for player in frame.players:
                player.team = labels[player.track_id]
