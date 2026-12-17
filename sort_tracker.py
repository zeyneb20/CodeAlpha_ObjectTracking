"""SORT (Simple Online and Realtime Tracking): Kalman filter + Hungarian assignment on IoU."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


class KalmanBoxTracker:
    """State: [cx, cy, s(area), r(aspect), vcx, vcy, vs]; constant-velocity model."""
    count = 0

    def __init__(self, box, label=None, conf=0.0):
        self.F = np.eye(7); self.F[0, 4] = self.F[1, 5] = self.F[2, 6] = 1
        self.H = np.eye(4, 7)
        self.R = np.diag([1, 1, 10, 10.])
        self.P = np.diag([10, 10, 10, 10, 1e4, 1e4, 1e4])
        self.Q = np.diag([1, 1, 1, 1, .01, .01, .0001])
        self.x = np.zeros(7); self.x[:4] = self._to_z(box)
        KalmanBoxTracker.count += 1
        self.id = KalmanBoxTracker.count
        self.hits = 1; self.streak = 1; self.since_update = 0
        self.label, self.conf = label, conf

    @staticmethod
    def _to_z(b):
        w, h = b[2] - b[0], b[3] - b[1]
        return np.array([b[0] + w / 2, b[1] + h / 2, w * h, w / (h + 1e-9)])

    def predict(self):
        if self.x[6] + self.x[2] <= 0:
            self.x[6] = 0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.since_update += 1
        if self.since_update > 1:
            self.streak = 0
        return self.box

    def update(self, box, label=None, conf=0.0):
        z = self._to_z(box)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(7) - K @ self.H) @ self.P
        self.hits += 1; self.streak += 1; self.since_update = 0
        if label is not None:
            self.label, self.conf = label, conf

    @property
    def box(self):
        cx, cy, s, r = self.x[:4]
        w = np.sqrt(max(s * r, 1e-9)); h = s / (w + 1e-9)
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class Sort:
    def __init__(self, max_age=15, min_hits=3, iou_threshold=0.3):
        self.max_age, self.min_hits, self.iou_thr = max_age, min_hits, iou_threshold
        self.trackers, self.frame = [], 0

    def update(self, dets):
        """dets: list of (x1,y1,x2,y2,conf,label). Returns list of (x1,y1,x2,y2,id,label,conf)."""
        self.frame += 1
        preds = np.array([t.predict() for t in self.trackers]).reshape(-1, 4)
        boxes = np.array([d[:4] for d in dets], float).reshape(-1, 4)
        matched, un_d = [], list(range(len(dets)))
        if len(preds) and len(boxes):
            iou = iou_matrix(preds, boxes)
            r, c = linear_sum_assignment(-iou)
            un_d = [j for j in range(len(dets)) if j not in c]
            for i, j in zip(r, c):
                if iou[i, j] >= self.iou_thr:
                    matched.append((i, j))
                else:
                    un_d.append(j)
        for i, j in matched:
            self.trackers[i].update(boxes[j], dets[j][5], dets[j][4])
        for j in un_d:
            self.trackers.append(KalmanBoxTracker(boxes[j], dets[j][5], dets[j][4]))
        out = []
        for t in self.trackers:
            if t.since_update < 1 and (t.streak >= self.min_hits or self.frame <= self.min_hits):
                out.append((*t.box, t.id, t.label, t.conf))
        self.trackers = [t for t in self.trackers if t.since_update <= self.max_age]
        return out
