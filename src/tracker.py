from __future__ import annotations

from collections import defaultdict

import numpy as np
import supervision as sv
from scipy.signal import savgol_filter

from .schema import Detection, Player


class PlayerTracker:
    def __init__(self, config: dict, fps: float):
        self.config = config
        self.fps = fps
        self.tracker = sv.ByteTrack(
            track_activation_threshold=config.get("activation_threshold", 0.25),
            lost_track_buffer=config.get("lost_track_buffer", 85),
            minimum_matching_threshold=config.get("minimum_matching_threshold", 0.85),
            frame_rate=int(round(fps)),
            minimum_consecutive_frames=config.get("minimum_consecutive_frames", 1),
        )
        self.alpha = config.get("ema_alpha", 0.32)
        self.smoothed: dict[int, np.ndarray] = {}
        self.histories: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
        self.last_seen: dict[int, tuple[int, Player]] = {}
        self.id_mapping: dict[int, int] = {}

    def update(self, detections: list[Detection], frame_index: int) -> list[Player]:
        if detections:
            batch = sv.Detections(
                xyxy=np.stack([det.bbox for det in detections]),
                confidence=np.array([det.confidence for det in detections]),
                class_id=np.zeros(len(detections), dtype=int),
            )
        else:
            batch = sv.Detections.empty()
        tracked = self.tracker.update_with_detections(batch)
        players = []
        tracked_rows = zip(tracked.xyxy, tracked.tracker_id, tracked.confidence) if tracked.tracker_id is not None else []
        for bbox, track_id, confidence in tracked_rows:
            raw = np.array([(bbox[0] + bbox[2]) / 2, bbox[3]], dtype=np.float32)
            foot = raw  # Smooth in court space after compensating camera motion.
            self.smoothed[int(track_id)] = foot
            self.histories[int(track_id)][frame_index] = foot.copy()
            player = Player(int(track_id), bbox.copy(), foot, float(confidence))
            players.append(player)
            self.last_seen[int(track_id)] = (frame_index, Player(
                int(track_id), bbox.copy(), foot.copy(), float(confidence),
            ))
        active = {player.track_id for player in players}
        coast_frames = self.config.get("coast_frames", 12)
        for track_id, (last_index, last_player) in list(self.last_seen.items()):
            age = frame_index - last_index
            if track_id in active or age < 1 or age > coast_frames:
                continue
            history = self.histories.get(track_id, {})
            earlier_indices = sorted(index for index in history if index < last_index)
            velocity = np.zeros(2, dtype=np.float32)
            if earlier_indices:
                earlier_index = earlier_indices[-1]
                elapsed = max(last_index - earlier_index, 1)
                velocity = (history[last_index] - history[earlier_index]) / elapsed
                velocity = np.clip(velocity, -8.0, 8.0)
            shift = velocity * age
            foot = last_player.foot + shift
            bbox = last_player.bbox.copy()
            bbox[[0, 2]] += shift[0]
            bbox[[1, 3]] += shift[1]
            overlap = False
            for player in players:
                current_height = max(player.bbox[3] - player.bbox[1], 1)
                current_center = (player.bbox[:2] + player.bbox[2:]) / 2
                coast_center = (bbox[:2] + bbox[2:]) / 2
                if np.linalg.norm(current_center - coast_center) < current_height * 0.28:
                    overlap = True
                    break
            if overlap:
                continue
            self.smoothed[track_id] = foot
            self.histories[track_id][frame_index] = foot.copy()
            players.append(Player(
                track_id, bbox, foot, last_player.confidence * 0.85 ** age,
                team=last_player.team,
            ))
        return players

    def finalize(self, frames: list) -> None:
        window = int(self.config.get("savgol_window", 11))
        order = int(self.config.get("savgol_order", 3))
        smooth: dict[int, dict[int, np.ndarray]] = {}
        for track_id, history in self.histories.items():
            indices = sorted(history)
            smooth[track_id] = {}
            segments = []
            segment = [indices[0]] if indices else []
            for index in indices[1:]:
                if index == segment[-1] + 1:
                    segment.append(index)
                else:
                    segments.append(segment)
                    segment = [index]
            if segment:
                segments.append(segment)
            for segment in segments:
                points = np.array([history[index] for index in segment])
                size = min(window, len(points) if len(points) % 2 else len(points) - 1)
                if size > order and size >= 5:
                    points = savgol_filter(points, size, order, axis=0, mode="interp")
                for index, point in zip(segment, points):
                    smooth[track_id][index] = point.astype(np.float32)
        for frame in frames:
            for player in frame.players:
                point = smooth.get(player.track_id, {}).get(frame.index)
                if point is not None:
                    player.foot = point

    def stitch(self, frames: list, appearances: dict[int, np.ndarray] | None = None) -> int:
        tracks: dict[int, list[tuple[int, np.ndarray, float]]] = defaultdict(list)
        for frame in frames:
            for player in frame.players:
                height = float(player.bbox[3] - player.bbox[1])
                tracks[player.track_id].append((frame.index, player.foot.copy(), height))
        if len(tracks) < 2:
            return 0
        appearances = appearances or {}
        signatures = {
            track_id: np.median(samples, axis=0)
            for track_id, samples in appearances.items() if len(samples) >= 3
        }
        candidates = []
        for target_id, target in tracks.items():
            start_index, start_foot, start_height = target[0]
            for source_id, source in tracks.items():
                if source_id == target_id:
                    continue
                end_index, end_foot, end_height = source[-1]
                gap = start_index - end_index
                if gap < 1 or gap > self.config.get("stitch_gap", 75):
                    continue
                scale = max(45.0, (start_height + end_height) * 0.65)
                distance = float(np.linalg.norm(start_foot - end_foot))
                if distance > scale + gap * 1.35:
                    continue
                appearance_distance = 0.0
                if source_id in signatures and target_id in signatures:
                    appearance_distance = float(np.linalg.norm(signatures[source_id] - signatures[target_id]))
                    if appearance_distance > 0.62:
                        continue
                cost = distance / (scale + gap) + appearance_distance * 1.8 + gap * 0.002
                candidates.append((cost, source_id, target_id))
        mapping = {track_id: track_id for track_id in tracks}

        def root(track_id: int) -> int:
            while mapping[track_id] != track_id:
                mapping[track_id] = mapping[mapping[track_id]]
                track_id = mapping[track_id]
            return track_id

        merged = 0
        occupied = {track_id: set(values) for track_id, values in self.histories.items()}
        for _, source_id, target_id in sorted(candidates):
            source_root, target_root = root(source_id), root(target_id)
            if source_root == target_root:
                continue
            if tracks[source_root][-1][0] >= tracks[target_root][0][0]:
                continue
            if occupied.get(source_root, set()) & occupied.get(target_root, set()):
                continue
            mapping[source_root] = target_root
            occupied[target_root] = occupied.get(target_root, set()) | occupied.get(source_root, set())
            tracks[target_root] = tracks[source_root] + tracks[target_root]
            merged += 1
        for frame in frames:
            for player in frame.players:
                player.track_id = root(player.track_id)
        grouped: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
        for frame in frames:
            for player in frame.players:
                grouped[player.track_id][frame.index] = player.foot.copy()
        self.histories = dict(grouped)
        self.id_mapping = {track_id: root(track_id) for track_id in tracks}
        return merged


def stabilize_tracks(frames, fps, limit):
    """Estimate speed from a short path, including changes in direction."""
    from scipy.ndimage import gaussian_filter1d, median_filter
    import cv2
    groups = defaultdict(list)
    for frame in frames:
        for player in frame.players:
            groups[player.track_id].append((frame.index, player))
    for samples in groups.values():
        times = np.array([i for i, _ in samples])
        splits = np.where(np.diff(times) > .30 * fps)[0]+1
        for segment in np.split(np.arange(len(times)), splits):
            if not len(segment):
                continue
            indices = times[segment]
            locations = np.stack([samples[k][1].court for k in segment])
            t = np.arange(indices[0], indices[-1]+1)
            path = np.column_stack([np.interp(t, indices, v) for v in locations.T])
            path = median_filter(path, size=(3,1), mode="nearest")
            smooth = gaussian_filter1d(path, fps*.08, axis=0, mode="nearest")
            # Centered chords suppress individual stride jitter. Average lengths
            # separately so a crossover doesn't cancel the measured speed.
            half = max(1, round(fps*.14))
            left = np.maximum(t-t[0]-half, 0)
            right = np.minimum(t-t[0]+half, len(t)-1)
            velocities = (smooth[right]-smooth[left]) * fps/np.maximum(1,right-left)[:,None]
            speeds = gaussian_filter1d(np.linalg.norm(velocities, axis=1)*3.6, fps*.16)
            for k, j in zip(segment, indices-t[0]):
                i, player = samples[k]
                player.court = smooth[j].astype(np.float32)
                player.foot = cv2.perspectiveTransform(player.court.reshape(1,1,2),
                              np.linalg.inv(frames[i].homography))[0,0]
                player.speed_kmh = float(min(limit, speeds[j]))
                player.velocity = velocities[j] * min(1., limit/max(.001, 3.6*np.linalg.norm(velocities[j])))


def reconcile_review(frames, review, width):
    """Conform tracks to sparse editor keyframes for an annotated possession.

    Resolve crossings with one-to-one assignments. Unobserved spans between
    reviewed contacts use court-space interpolation, never edge clamping.
    """
    import cv2
    from scipy.interpolate import PchipInterpolator
    from scipy.optimize import linear_sum_assignment

    times = np.array(review["frames"])
    scale = width/review["review_width"]
    feet = np.float32(review["feet"]).reshape(len(times),-1,2) * scale
    templates = {}
    for j,team in enumerate(review["teams"]):
        keys = [(i,pt) for i,pt in zip(times,feet[:,j]) if pt[0]>0 and i<len(frames)]
        if not keys:
            continue
        world = [cv2.perspectiveTransform(pt.reshape(1,1,2),frames[i].homography)[0,0] for i,pt in keys]
        if len(keys)>1:
            curve = PchipInterpolator([i for i,_ in keys],world,axis=0)
        else:
            curve = lambda t, p=world[0]: p
        templates[j+1] = keys[0][0],team,curve
    for frame in frames:
        index = frame.index
        frame.metadata["possession"] = next((k for a,b,k in review["possession"] if a<=index<=b),None)
        priors = {k:curve(index) for k,(start,team,curve) in templates.items() if index>=start}
        ids = list(priors)
        pool = [p for p in frame.players if p.confidence>=.35]
        inv = np.linalg.inv(frame.homography)
        matches = {}
        if pool and ids:
            dist = np.linalg.norm(np.array(list(priors.values()))[:,None]-np.stack([p.court for p in pool]),axis=2)
            # A dummy column per player permits unmatched measurements.
            cost = np.c_[dist, np.full((len(ids),len(ids)),.88)]
            rows,cols = linear_sum_assignment(cost)
            matches = {ids[r]:pool[c] for r,c in zip(rows,cols) if c<len(pool)}
        output = []
        for k,prior in priors.items():
            p = matches.get(k)
            weight = 0 if p is None else .72 * min(1,p.confidence/.7)
            point = prior if p is None else prior + weight*(p.court-prior)
            foot = cv2.perspectiveTransform(np.float32([[point]]),inv)[0,0]
            if not (0 < point[0] < 28.65 and 0 < point[1] < 15.24 and 0 < foot[0] < width):
                continue
            if p is None:
                height = (.083+.004*point[1])*width
                box = np.tile(foot,2)+height*np.array([-.2,-1,.2,0])
            else:
                box = p.bbox.copy()
            output.append(Player(k,box,foot,float(p.confidence) if p else 0.,templates[k][1],np.float32(point)))
        if "shot" in review:
            ids = [p.track_id for p in output]
            counts = [sum(p.team==team for p in output) for team in (0,1)]
            if sorted(ids)!=list(range(1,11)) or counts!=[5,5]:
                raise ValueError(f"Review frame {index} before export. Roster {ids}, counts {counts}")
        frame.players = output
