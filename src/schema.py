from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Detection:
    bbox: np.ndarray
    confidence: float
    class_id: int


@dataclass
class Player:
    track_id: int
    bbox: np.ndarray
    foot: np.ndarray
    confidence: float
    team: int = -1
    court: np.ndarray | None = None
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    speed_kmh: float = 0.0


@dataclass
class Ball:
    center: np.ndarray
    confidence: float
    interpolated: bool = False
    court: np.ndarray | None = None


@dataclass
class PassRecommendation:
    target_id: int
    start: np.ndarray
    end: np.ndarray
    separation: float
    free_space: float
    score: float


@dataclass
class TacticalEvent:
    timestamp: float
    kind: str
    message: str
    track_ids: list[int] = field(default_factory=list)


@dataclass
class FrameAnalytics:
    ball_handler_id: int | None = None
    defender_id: int | None = None
    defender_distance: float | None = None
    handler_speed_kmh: float = 0.0
    handler_foot: np.ndarray | None = None
    handler_team: int = -1
    handler_hold_frames: int = 0
    shot_quality: float | None = None
    shot_type: str = "--"
    spacing_index: float = 0.0
    control: dict[int, float] = field(default_factory=dict)
    voronoi: dict[int, np.ndarray] = field(default_factory=dict)
    recommendation: PassRecommendation | None = None
    attacking_hoops: dict[int, np.ndarray] = field(default_factory=dict)
    events: list[TacticalEvent] = field(default_factory=list)


@dataclass
class FrameResult:
    index: int
    timestamp: float
    players: list[Player]
    ball: Ball | None
    hoop: np.ndarray | None
    homography: np.ndarray
    analytics: FrameAnalytics
    metadata: dict[str, Any] = field(default_factory=dict)
