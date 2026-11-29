"""Click lane polygons on a video frame and print the YAML to paste into configs/rahi.yaml.

Left-click: add polygon point | d: then click 2 points for legal direction | n: finish lane | q: quit
"""
import argparse

import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True)
a = ap.parse_args()
cap = cv2.VideoCapture(a.video)
ok, frame = cap.read()
assert ok, "could not read video"
pts, dirpts, lanes, mode = [], [], [], "poly"


def on_click(e, x, y, *_):
    if e != cv2.EVENT_LBUTTONDOWN:
        return
    (pts if mode == "poly" else dirpts).append((x, y))


cv2.namedWindow("lanes")
cv2.setMouseCallback("lanes", on_click)
while True:
    img = frame.copy()
    for p in pts:
        cv2.circle(img, p, 4, (0, 255, 255), -1)
    if len(pts) > 1:
        cv2.polylines(img, [__import__("numpy").array(pts)], True, (0, 255, 255), 2)
    cv2.imshow("lanes", img)
    k = cv2.waitKey(30) & 0xFF
    if k == ord("d"):
        mode = "dir"
    elif k == ord("n") and len(pts) >= 3:
        d = (dirpts[1][0] - dirpts[0][0], dirpts[1][1] - dirpts[0][1]) if len(dirpts) >= 2 else None
        lanes.append((list(pts), d))
        pts, dirpts, mode = [], [], "poly"
    elif k == ord("q"):
        break
for i, (poly, d) in enumerate(lanes, 1):
    print(f"      - id: L{i}\n        polygon: {[list(p) for p in poly]}\n        direction: {list(d) if d else None}")
