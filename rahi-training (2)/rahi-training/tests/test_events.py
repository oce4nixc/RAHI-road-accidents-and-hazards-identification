from rahi.events import Det, EventEngine, Lane

FPS = 10
LANE = Lane("L1", [(0, 0), (200, 0), (200, 3000), (0, 3000)], direction=(0, -1))


def run(vehicles, seconds, lane=LANE):
    """vehicles: {id: (y0, vy_px_per_s)}; box height 40, constant conf 0.9."""
    eng, events = EventEngine([lane]), []
    for k in range(int(seconds * FPS)):
        t = k / FPS
        dets = []
        for vid, (y0, vy) in vehicles.items():
            y = y0 + vy * t
            dets.append(Det(vid, "car", (80, y - 40, 120, y), 0.9))
        events += eng.update(k, t, dets)
    return events


def types(events):
    return sorted((e.track_id, e.type) for e in events)


def test_stalled_vehicle_with_flowing_traffic():
    ev = run({1: (2000, 0), 2: (2900, -40), 3: (2800, -40)}, 30)
    assert types(ev) == [(1, "abnormal_stop"), (1, "stalled_vehicle")]
    assert all(e.confidence > 0.5 for e in ev)


def test_queue_is_not_an_incident():
    assert run({1: (2000, 0), 2: (1900, 0), 3: (1800, 0)}, 40) == []


def test_normal_traffic_is_quiet():
    assert run({1: (2900, -40), 2: (2800, -50), 3: (2700, -30)}, 30) == []


def test_wrong_way_fires_once():
    ev = run({1: (500, 40), 2: (2900, -40)}, 12)
    assert types(ev) == [(1, "wrong_way")]
    assert ev[0].severity == "critical"


def test_non_live_lane_ignores_stops():
    bay = Lane("BAY", LANE.polygon, direction=(0, -1), live=False)
    assert run({1: (2000, 0), 2: (2900, -40)}, 30, lane=bay) == []


def test_tiny_far_boxes_are_ignored():
    # 8px-tall box "moving" the wrong way fast: jitter-sized, must not alert
    eng, events = EventEngine([LANE]), []
    for k in range(120):
        t = k / FPS
        y = 500 + 40 * t
        events += eng.update(k, t, [Det(1, "car", (80, y - 8, 90, y), 0.9)])
    assert events == []
