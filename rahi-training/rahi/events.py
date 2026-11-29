"""Rule engine: turns tracked vehicles into incident events.

Works on tracker output only (no torch/cv2), so it is fast to test and tune.
Confidence values are heuristic until calibrated on held-out data (see eval/).
Speeds are in box-heights per second so thresholds survive perspective changes.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

Point = tuple[float, float]


def point_in_poly(pt: Point, poly: list[Point]) -> bool:
    x, y = pt
    inside, j = False, len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


@dataclass
class Det:
    track_id: int
    cls: str
    box: tuple[float, float, float, float]  # x1, y1, x2, y2
    conf: float

    @property
    def foot(self) -> Point:
        return ((self.box[0] + self.box[2]) / 2, self.box[3])

    @property
    def height(self) -> float:
        return max(self.box[3] - self.box[1], 1.0)


@dataclass
class Lane:
    id: str
    polygon: list[Point]
    direction: Point | None = None  # legal direction of travel, image coords
    live: bool = True  # False for bays / stop-line zones where stopping is normal

    def __post_init__(self):
        if self.direction is not None:
            n = math.hypot(*self.direction) or 1.0
            self.direction = (self.direction[0] / n, self.direction[1] / n)


@dataclass
class Config:
    window_s: float = 2.0
    stationary_speed: float = 0.08  # box-heights per second
    moving_speed: float = 0.25
    abnormal_stop_s: float = 6.0
    stalled_s: float = 20.0
    queue_moving_fraction: float = 0.25  # below this share of moving peers = queue, not incident
    wrongway_cos: float = -0.5
    wrongway_min_s: float = 2.0
    min_track_age_s: float = 1.5
    stale_s: float = 3.0
    min_box_h: float = 14.0        # ignore tiny far-away boxes (jitter dominates)
    wrongway_min_px: float = 20.0  # real pixel displacement needed before judging direction


@dataclass
class Event:
    type: str
    track_id: int
    t: float
    frame: int
    box: tuple
    confidence: float
    severity: str
    lane_id: str | None
    details: dict = field(default_factory=dict)


class Track:
    def __init__(self, det: Det, t: float):
        self.id, self.cls, self.box = det.track_id, det.cls, det.box
        self.hist: deque = deque()  # (t, x, y, h)
        self.first_t = self.last_t = t
        self.conf_sum, self.n = 0.0, 0
        self.still_since = self.wrong_since = None
        self.fired: set[str] = set()
        self.lane: Lane | None = None
        self.speed = self.vec = None

    def push(self, det: Det, t: float, window: float):
        x, y = det.foot
        self.hist.append((t, x, y, det.height))
        while t - self.hist[0][0] > window:
            self.hist.popleft()
        self.last_t, self.box = t, det.box
        self.conf_sum += det.conf
        self.n += 1
        t0, x0, y0, h0 = self.hist[0]
        span = t - t0
        if span >= 0.5 * window:
            dx, dy = x - x0, y - y0
            self.speed = math.hypot(dx, dy) / ((h0 + det.height) / 2) / span
            self.vec = (dx, dy)
        else:
            self.speed = self.vec = None

    @property
    def mean_conf(self) -> float:
        return self.conf_sum / max(self.n, 1)


class EventEngine:
    def __init__(self, lanes: list[Lane], cfg: Config | None = None):
        self.lanes, self.cfg, self.tracks = lanes, cfg or Config(), {}

    def _lane_of(self, pt: Point) -> Lane | None:
        return next((l for l in self.lanes if point_in_poly(pt, l.polygon)), None)

    def update(self, frame: int, t: float, dets: list[Det]) -> list[Event]:
        c = self.cfg
        for d in dets:
            tr = self.tracks.get(d.track_id) or self.tracks.setdefault(d.track_id, Track(d, t))
            tr.push(d, t, c.window_s)
            tr.lane = self._lane_of(d.foot)
        for tid in [k for k, v in self.tracks.items() if t - v.last_t > c.stale_s]:
            del self.tracks[tid]
        active = [self.tracks[d.track_id] for d in dets]
        by_lane: dict[str, list[Track]] = {}
        for tr in active:
            if tr.lane and tr.speed is not None:
                by_lane.setdefault(tr.lane.id, []).append(tr)
        events: list[Event] = []
        for tr in active:
            if (tr.speed is None or tr.lane is None or t - tr.first_t < c.min_track_age_s
                    or tr.box[3] - tr.box[1] < c.min_box_h):
                tr.still_since = tr.wrong_since = None
                continue
            events += self._stopped(tr, t, frame, by_lane[tr.lane.id])
            events += self._wrong_way(tr, t, frame)
        return events

    def _stopped(self, tr, t, frame, lane_tracks):
        c = self.cfg
        if tr.speed >= c.stationary_speed:
            tr.still_since = None
            return []
        if tr.still_since is None:
            tr.still_since = t
        if not tr.lane.live:
            return []
        dur = t - tr.still_since
        peers = [p for p in lane_tracks if p.id != tr.id]
        frac = sum(p.speed >= c.moving_speed for p in peers) / len(peers) if peers else None
        if len(peers) >= 2 and frac < c.queue_moving_fraction:
            return []  # whole lane is stopped: queue or red light, not an incident
        flow = 0.5 if frac is None else frac
        out = []
        for typ, thr, sev in (("abnormal_stop", c.abnormal_stop_s, "medium"),
                              ("stalled_vehicle", c.stalled_s, "high")):
            if dur >= thr and typ not in tr.fired:
                tr.fired.add(typ)
                conf = tr.mean_conf * (0.5 + 0.3 * min(1.0, dur / (2 * thr)) + 0.2 * flow)
                out.append(Event(typ, tr.id, t, frame, tr.box, round(conf, 3), sev, tr.lane.id,
                                 {"stopped_s": round(dur, 1), "peers": len(peers), "cls": tr.cls}))
        return out

    def _wrong_way(self, tr, t, frame):
        c, lane = self.cfg, tr.lane
        if lane.direction is None or tr.speed < c.moving_speed:
            tr.wrong_since = None
            return []
        n = math.hypot(*tr.vec) or 1.0
        if n < c.wrongway_min_px:
            tr.wrong_since = None
            return []
        cos = (tr.vec[0] * lane.direction[0] + tr.vec[1] * lane.direction[1]) / n
        if cos >= c.wrongway_cos:
            tr.wrong_since = None
            return []
        if tr.wrong_since is None:
            tr.wrong_since = t
        dur = t - tr.wrong_since
        if dur < c.wrongway_min_s or "wrong_way" in tr.fired:
            return []
        tr.fired.add("wrong_way")
        conf = tr.mean_conf * (0.5 + 0.3 * min(1.0, -cos) + 0.2 * min(1.0, dur / (2 * c.wrongway_min_s)))
        return [Event("wrong_way", tr.id, t, frame, tr.box, round(conf, 3), "critical", lane.id,
                      {"cos": round(cos, 2), "cls": tr.cls})]
