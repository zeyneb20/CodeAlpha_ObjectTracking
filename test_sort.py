"""Sanity test: two moving boxes that cross paths, with noise and a missed detection."""
import numpy as np
from sort_tracker import Sort
rng = np.random.default_rng(0); trk = Sort(min_hits=2); seen = {0: set(), 1: set()}
for f in range(60):
    boxes = []
    for k, (x0, vx, y) in enumerate([(20, 5, 50), (320, -5, 70)]):
        if k == 1 and f in (25, 26):                  # simulate missed detections
            continue
        x = x0 + vx * f
        b = np.array([x, y, x + 60, y + 100]) + rng.normal(0, 1.5, 4)
        boxes.append((*b, 0.9, k))
    for x1, y1, x2, y2, tid, cls, _ in trk.update(boxes):
        seen[cls].add(int(tid))
print("track ids per object:", seen)
assert all(len(v) == 1 for v in seen.values()), "ID switch or fragmentation!"
print("PASS: stable IDs through crossing and dropouts")
