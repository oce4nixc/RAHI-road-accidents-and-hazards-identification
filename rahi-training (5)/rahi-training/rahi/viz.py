"""Draw what the model sees onto a frame: lane polygons, tracked boxes, and flagged vehicles."""
from __future__ import annotations

import cv2
import numpy as np

OLIVE, ORANGE, MUSTARD, CREAM = (82, 179, 163), (59, 104, 232), (48, 160, 224), (216, 235, 243)  # BGR
LABEL = {"wrong_way": "WRONG WAY", "stalled_vehicle": "STALLED", "abnormal_stop": "STOPPED"}
PRIORITY = ("wrong_way", "stalled_vehicle", "abnormal_stop")


def flagged_label(fired: set) -> str | None:
    return next((LABEL[t] for t in PRIORITY if t in fired), None)


def draw_overlay(frame, lanes, boxes, ids, flagged: dict, shift=(0.0, 0.0)):
    """boxes: [[x1,y1,x2,y2]] in frame pixels. flagged: {track_id: label}. Lane polygons are in
    camera-stabilised coordinates, so they are translated by `shift` to line up with this frame."""
    img = frame.copy()
    h, w = img.shape[:2]
    ov = img.copy()
    polys = []
    for lane in lanes:
        pts = np.array([[x + shift[0], y + shift[1]] for x, y in lane.polygon], np.int32)
        if pts[:, 0].max() > 3 * w or pts[:, 1].max() > 3 * h:  # a "whole frame" lane: nothing useful to draw
            continue
        polys.append((lane.id, pts))
        cv2.fillPoly(ov, [pts], MUSTARD)
    img = cv2.addWeighted(ov, 0.12, img, 0.88, 0)
    for lid, pts in polys:
        cv2.polylines(img, [pts], True, MUSTARD, 2, cv2.LINE_AA)
        cv2.putText(img, lid, tuple(int(v) for v in pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, MUSTARD, 2, cv2.LINE_AA)
    for (x1, y1, x2, y2), tid in zip(boxes, ids):
        lab = flagged.get(int(tid))
        col, th = (ORANGE, 3) if lab else (OLIVE, 1)
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(img, p1, p2, col, th, cv2.LINE_AA)
        text = f"#{int(tid)} {lab}" if lab else f"#{int(tid)}"
        (tw, tht), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y0 = max(p1[1] - tht - 6, 0)
        cv2.rectangle(img, (p1[0], y0), (p1[0] + tw + 6, y0 + tht + 6), col, -1)
        cv2.putText(img, text, (p1[0] + 3, y0 + tht + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (24, 23, 31) if lab is None else CREAM, 1, cv2.LINE_AA)
    return img
