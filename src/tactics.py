from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .homography import COURT_LENGTH, COURT_WIDTH
from .schema import FrameAnalytics, FrameResult, PassRecommendation, Player, TacticalEvent


def polygon_area(polygon: np.ndarray) -> float:
    if len(polygon) < 3:
        return 0.0
    return float(abs(np.dot(polygon[:, 0], np.roll(polygon[:, 1], -1)) - np.dot(polygon[:, 1], np.roll(polygon[:, 0], -1))) / 2)


def clip_half_plane(polygon: np.ndarray, normal: np.ndarray, limit: float) -> np.ndarray:
    if len(polygon) == 0:
        return polygon
    output = []
    previous = polygon[-1]
    previous_value = float(np.dot(normal, previous) - limit)
    for current in polygon:
        current_value = float(np.dot(normal, current) - limit)
        current_inside = current_value <= 1e-7
        previous_inside = previous_value <= 1e-7
        if current_inside != previous_inside:
            denominator = previous_value - current_value
            factor = previous_value / denominator if abs(denominator) > 1e-9 else 0.0
            output.append(previous + factor * (current - previous))
        if current_inside:
            output.append(current)
        previous, previous_value = current, current_value
    return np.asarray(output, dtype=np.float32).reshape(-1, 2)


def clipped_voronoi(players: list[Player], length: float = COURT_LENGTH, width: float = COURT_WIDTH) -> dict[int, np.ndarray]:
    court = np.array([[0, 0], [length, 0], [length, width], [0, width]], dtype=np.float32)
    valid = [player for player in players if player.court is not None and np.all(np.isfinite(player.court))]
    regions = {}
    for player in valid:
        point = player.court
        polygon = court.copy()
        for other in valid:
            if other.track_id == player.track_id:
                continue
            normal = other.court - point
            limit = (np.dot(other.court, other.court) - np.dot(point, point)) / 2
            polygon = clip_half_plane(polygon, normal, float(limit))
            if len(polygon) < 3:
                break
        regions[player.track_id] = polygon
    return regions


def point_segment_distance(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    vector = end - start
    length_squared = float(np.dot(vector, vector))
    if length_squared < 1e-8:
        return float(np.linalg.norm(point - start))
    factor = np.clip(np.dot(point - start, vector) / length_squared, 0.0, 1.0)
    return float(np.linalg.norm(point - (start + factor * vector)))


class TacticsEngine:
    def __init__(self, config: dict, fps: float):
        self.config = config
        self.fps = fps
        self.length = COURT_LENGTH
        self.width = COURT_WIDTH
        self.attacking_hoops: dict[int, np.ndarray] = {}
        self.last_events: dict[str, float] = defaultdict(lambda: -1000.0)
        self.last_event_time = -1000.0
        self.handler_hold: dict | None = None

    def _update_attacking_hoops(self, players: list[Player]) -> None:
        for team in {player.team for player in players}:
            members = [player for player in players if player.team == team]
            if not members or team in self.attacking_hoops:
                continue
            center_x = np.mean([player.court[0] for player in members if player.court is not None])
            right_team = self.config.get("attacks_right")
            attacks_right = team == right_team if right_team is not None else center_x < self.length / 2
            x = self.length - 1.6 if attacks_right else 1.6
            self.attacking_hoops[team] = np.array([x, self.width / 2], dtype=np.float32)

    @staticmethod
    def _nearest_opponent(player: Player, players: list[Player]) -> tuple[Player | None, float]:
        opponents = [other for other in players if other.team != player.team and other.court is not None]
        if not opponents:
            return None, 99.0
        opponent = min(opponents, key=lambda other: np.linalg.norm(other.court - player.court))
        return opponent, float(np.linalg.norm(opponent.court - player.court))

    def _ball_handler(self, players: list[Player], frame: FrameResult) -> Player | None:
        if frame.ball is None or frame.ball.court is None or not players:
            return None
        ball = np.clip(frame.ball.court, [0, 0], [self.length, self.width])
        center = frame.ball.center

        def association_score(player: Player) -> float:
            x1, y1, x2, y2 = player.bbox
            height = max(y2 - y1, 1.0)
            dx = max(x1 - center[0], 0.0, center[0] - x2)
            dy = max(y1 - center[1], 0.0, center[1] - y2)
            image_distance = math.hypot(dx, dy) / height
            court_distance = float(np.linalg.norm(player.court - ball))
            return image_distance + 0.035 * court_distance + (4.0 if image_distance > 2.5 else 0.0)

        best = min(players, key=association_score)
        return best if association_score(best) < .65 else None

    def _shot_quality(self, player: Player, separation: float, hoop: np.ndarray) -> tuple[float, str]:
        distance = float(np.linalg.norm(player.court - hoop))
        corner = abs(player.court[1] - self.width / 2) > 5.3
        if distance <= 2.0:
            base, shot_type = 84.0 - distance * 2.5, "LAYUP"
        elif distance <= 5.2:
            base, shot_type = 70.0 - (distance - 2.0) * 5.0, "PAINT 2"
        elif distance < 7.24 and abs(player.court[1] - self.width/2) < 6.71:
            base, shot_type = 55.0 - (distance - 5.2) * 4.0, "MID-RANGE"
        else:
            base, shot_type = 49.0 - max(distance - 7.4, 0) * 3.0, "CORNER 3" if corner else "3 POINT"
        openness = float(np.clip((separation - 0.45) / 2.65, 0.0, 1.0))
        quality = base * (0.22 + 0.78 * openness ** 0.72)
        if separation < 1.0:
            quality = min(quality, 24.0)
        if distance < 2.0 and separation >= 2.0:
            quality = float(np.clip(quality, 75.0, 85.0))
        if 6.1 <= distance <= 7.7 and corner and separation >= 2.5:
            quality = float(np.clip(quality, 42.0, 55.0))
        return float(np.clip(quality, 3.0, 88.0)), shot_type

    def _recommend_pass(self, handler: Player, players: list[Player], regions: dict[int, np.ndarray]) -> PassRecommendation | None:
        threshold = self.config.get("open_separation_m", 2.5)
        defenders = [player for player in players if player.team != handler.team and player.court is not None]
        if not defenders:
            return None
        recommendations = []
        for teammate in players:
            if teammate.track_id == handler.track_id or teammate.team != handler.team or teammate.court is None:
                continue
            pass_distance = float(np.linalg.norm(teammate.court - handler.court))
            minimum = self.config.get("min_pass_distance_m", 2.5)
            maximum = self.config.get("max_pass_distance_m", 12.0)
            if not minimum <= pass_distance <= maximum:
                continue
            _, separation = self._nearest_opponent(teammate, players)
            if separation <= threshold:
                continue
            lane_clearance = min(
                (point_segment_distance(defender.court, handler.court, teammate.court) for defender in defenders),
                default=5.0,
            )
            if lane_clearance < 0.55:
                continue
            free_space = polygon_area(regions.get(teammate.track_id, np.empty((0, 2))))
            score = separation * 1.8 + lane_clearance * 1.3 + min(free_space, 25) * 0.08
            recommendations.append(PassRecommendation(
                target_id=teammate.track_id,
                start=handler.court.copy(), end=teammate.court.copy(),
                separation=separation, free_space=free_space, score=score,
            ))
        return max(recommendations, key=lambda item: item.score, default=None)

    def events(self, frame: FrameResult, analytics: FrameAnalytics) -> list[TacticalEvent]:
        events = []
        players = [player for player in frame.players if player.team in (0, 1) and player.court is not None]
        handler = next((p for p in players if p.track_id == analytics.ball_handler_id), None)
        defender = next((p for p in players if p.track_id == analytics.defender_id), None)

        def emit(kind: str, message: str, ids: list[int]) -> None:
            if frame.timestamp - self.last_event_time < self.config.get("global_event_cooldown_seconds", 1.0):
                return
            if frame.timestamp - self.last_events[kind] < self.config.get("event_cooldown_seconds", 1.8):
                return
            events.append(TacticalEvent(frame.timestamp, kind, message, ids))
            self.last_events[kind] = frame.timestamp
            self.last_event_time = frame.timestamp

        if handler is not None and defender is not None:
            hoop = analytics.attacking_hoops.get(handler.team)
            for teammate in players:
                if teammate.team != handler.team or teammate.track_id == handler.track_id:
                    continue
                screen_distance = np.linalg.norm(teammate.court - defender.court)
                if screen_distance <= self.config.get("screen_distance_m", 1.2) and np.linalg.norm(teammate.court - handler.court) < 4.5 and teammate.speed_kmh < 8:
                    emit("pick_roll", "HIGH PICK & ROLL DETECTED", [handler.track_id, teammate.track_id])
            if hoop is not None and handler.speed_kmh >= self.config.get("drive_speed_kmh", 14.0):
                toward = hoop - handler.court
                direction_score = np.dot(handler.velocity, toward) / max(np.linalg.norm(handler.velocity) * np.linalg.norm(toward), 1e-6)
                if direction_score > 0.78 and np.linalg.norm(toward) < 9.0:
                    emit("drive", "DRIVE TO RIM", [handler.track_id])

        for player in players:
            if player.team != analytics.handler_team:
                continue
            hoop = analytics.attacking_hoops.get(player.team)
            if hoop is None:
                continue
            _, separation = self._nearest_opponent(player, players)
            hoop_distance = np.linalg.norm(player.court - hoop)
            if player.speed_kmh < 4 and (hoop_distance >= 7.24 or abs(player.court[1]-7.62) >= 6.71) and hoop_distance < 8.4 and self.config.get("open_separation_m", 2.5) <= separation < 20:
                emit("open_three", f"OPEN 3PT THREAT  /  #{player.track_id}", [player.track_id])

        speed_threshold = self.config.get("transition_speed_kmh", 18.0)
        for team in {player.team for player in players}:
            runners = [player for player in players if player.team == team and player.speed_kmh >= speed_threshold]
            if len(runners) < 3:
                continue
            direction = np.mean([player.velocity / max(np.linalg.norm(player.velocity), 1e-6) for player in runners], axis=0)
            aligned = [player for player in runners if np.dot(player.velocity, direction) > 0]
            if len(aligned) >= 3 and np.linalg.norm(direction) > 0.7:
                emit("transition", "TRANSITION BREAK", [player.track_id for player in aligned])
        if analytics.recommendation is not None and handler is not None:
            recommendation = analytics.recommendation
            pass_distance = float(np.linalg.norm(recommendation.end - handler.court))
            emit("pass", f"OPEN PASS LANE  /  #{recommendation.target_id}  /  {pass_distance:.1f} m", [recommendation.target_id])
        return events

    def process(self, frame: FrameResult, emit_events=True) -> FrameAnalytics:
        players = [
            player for player in frame.players
            if player.team in (0, 1) and player.court is not None and np.all(np.isfinite(player.court))
        ]
        self._update_attacking_hoops(players)
        regions = clipped_voronoi(players, self.length, self.width)
        areas = {track_id: polygon_area(polygon) for track_id, polygon in regions.items()}
        total_area = sum(areas.values()) or 1.0
        control = {
            team: 100.0 * sum(areas.get(player.track_id, 0.0) for player in players if player.team == team) / total_area
            for team in (0, 1)
        }
        nearest_distances = []
        for player in players:
            teammates = [other for other in players if other.team == player.team and other.track_id != player.track_id]
            if teammates:
                nearest_distances.append(min(np.linalg.norm(other.court - player.court) for other in teammates))
        spacing = float(np.clip(np.mean(nearest_distances) / 6.0 * 100, 0, 100)) if nearest_distances else 0.0
        analytics = FrameAnalytics(
            spacing_index=spacing, control=control, voronoi=regions,
            attacking_hoops={team: hoop.copy() for team, hoop in self.attacking_hoops.items()},
        )
        handler = self._ball_handler(players, frame)
        if "possession" in frame.metadata:
            handler = next((p for p in players if p.track_id == frame.metadata["possession"]), None)
        elif handler is None and self.handler_hold:
            age = frame.index - self.handler_hold["index"]
            if age <= self.config.get("handler_hold_frames", 18):
                handler = next((p for p in players if p.track_id == self.handler_hold["handler_id"]), None)
                analytics.handler_hold_frames = age
        if handler is not None:
            defender, separation = self._nearest_opponent(handler, players)
            hoop = self.attacking_hoops.get(handler.team)
            analytics.ball_handler_id = handler.track_id
            analytics.defender_distance = separation
            analytics.handler_speed_kmh = handler.speed_kmh
            analytics.handler_foot = handler.foot.copy()
            analytics.handler_team = handler.team
            if defender is not None:
                analytics.defender_id = defender.track_id
            if hoop is not None:
                analytics.shot_quality, analytics.shot_type = self._shot_quality(handler, separation, hoop)
            analytics.recommendation = self._recommend_pass(handler, players, regions)
            if not analytics.handler_hold_frames:
                self.handler_hold = {"index": frame.index, "handler_id": handler.track_id}
        if emit_events:
            analytics.events = self.events(frame, analytics)
        return analytics


def action_pass(frames, review, fps, shape):
    """Resolve short-lived actions offline, using reviewed candidates for this edit."""
    import cv2
    if not review or "shot" not in review:
        return
    shot = review["shot"]
    shooter = shot["shooter"]
    scale = shape[1]/review["review_width"]
    rim = np.array(shot["rim"])*scale
    players = [{p.track_id:p for p in f.players} for f in frames]

    def distance(i, a, b):
        return float(np.linalg.norm(players[i][a].court-players[i][b].court))

    # Require a rising observation over the shooter's head and a descending
    # observation within the rim. The edit review confirms the net exit.
    def observed(window):
        return [(f.index,f.ball.center) for f in frames[window[0]:window[1]+1]
                if f.ball is not None and not f.ball.interpolated]
    rise = observed(shot["release_window"])
    fall = observed(shot["rim_window"])
    start = next((i for (j,a),(i,b) in zip(rise,rise[1:]) if
                  b[1]<rim[1] and b[1]<a[1] and b[0]>a[0] and
                  np.linalg.norm(b-players[i][shooter].foot)<135*scale),None)
    end = next((i for (j,a),(i,b) in zip(fall,fall[1:])
                if b[1]>a[1] and np.linalg.norm(b-rim)<5*scale),None)
    for i,(frame,team) in enumerate(zip(frames,players)):
        m = frame.metadata
        a = frame.analytics
        defense = [p for p in team.values() if p.team==1]
        if len(defense)!=5:
            continue
        m["shell"] = cv2.convexHull(np.float32([p.court for p in defense]))[:,0]
        m["links"] = [(k,min((q.track_id for q in defense),key=lambda j:distance(i,k,j)))
                      for k,p in team.items() if p.team==0]
        roles = {}
        if a.ball_handler_id:
            roles[a.ball_handler_id] = "HANDLER"
        if a.recommendation:
            k = a.recommendation.target_id
            if np.linalg.norm(team[k].court-a.attacking_hoops[0])>7.24:
                roles[k]="OPEN 3PT"
            elif team[k].speed_kmh>8:
                roles[k]="CUTTER"
        m["roles"]=roles
        a.events=[e for e in a.events if e.kind!="pick_roll"]
    for lo,hi,k,j in review.get("screens",[]):
        candidates=[i for i in range(lo,min(len(frames),hi+1)) if k in players[i] and j in players[i]]
        if not candidates:
            continue
        peak=min(candidates,key=lambda i:distance(i,k,j))
        if distance(peak,k,j)>1.65:
            continue
        for i in candidates:
            f=frames[i]
            m=f.metadata
            if not f.analytics.ball_handler_id or abs(i-peak)>fps*.8:
                continue
            m["roles"]={f.analytics.ball_handler_id:"HANDLER",k:"SCREENER"}
            if abs(i-peak)<fps*.30:
                m["screen"]=(k,j,1-abs(i-peak)/(.30*fps))
                m["roles"][k]="SCREEN"
            if i==peak:
                f.analytics.events.append(TacticalEvent(f.timestamp,"pick_roll",f"HIGH SCREEN  /  #{k} ON #{j}",[k,j]))
        drives=[f for f in frames[peak:peak+int(fps*.50)]
                if f.analytics.handler_speed_kmh>14 and f.analytics.ball_handler_id]
        if len(drives)>int(fps*.16):
            burst=max(drives,key=lambda f:f.analytics.handler_speed_kmh)
            burst.analytics.events.append(TacticalEvent(burst.timestamp,"drive",
                f"DRIVE OFF SCREEN  /  #{burst.analytics.ball_handler_id}",[burst.analytics.ball_handler_id]))
    if start is None or end is None or end<=start:
        return
    samples=observed([start,end])
    if len(samples)<6:
        return
    from .homography import reconstruct_flight
    world,flat,correction=reconstruct_flight(frames,samples,start,end,fps,shooter,rim)
    catch=max(a for a,b,k in review["possession"] if k==shooter and a<=start)
    # Select the closing defender by contraction of the shooter gap.
    contest=min(len(frames)-1,start+round(.35*fps))
    j=min((p.track_id for p in frames[contest].players if p.team==1),
          key=lambda k:distance(contest,shooter,k))
    closing=distance(catch,shooter,j)-distance(contest,shooter,j)>2.2 and distance(contest,shooter,j)<2
    for f in frames[catch:]:
        i,m,a=f.index,f.metadata,f.analytics
        a.recommendation=None
        a.events=[]
        uv=flat@np.linalg.inv(f.homography).T
        curve=uv[:,:2]/uv[:,2,None]+correction
        m.update(shot_start=start,rim_contact=end,rim=curve[-1],curve=curve,shooter=shooter,
                 flight_xyz=world,
                 points=shot["points"],made=i>=end+2 and shot["net_exit_verified"],
                 slow_start=review["slow_start"])
        m["roles"]={}
        if closing and i<=contest:
            m["closeout"]=(shooter,j)
            m["roles"][j]="CLOSEOUT"
        if i>=start:
            a.shot_quality=frames[start-1].analytics.shot_quality
            a.ball_handler_id=None
            a.defender_distance=None
        if i==catch:
            a.events=[TacticalEvent(f.timestamp,"open_three",f"OPEN WING  /  #{shooter}",[shooter])]
        if i==end+2 and m["made"]:
            a.events=[TacticalEvent(f.timestamp,"make",f"THREE-POINTER  /  #{shooter}",[shooter])]
