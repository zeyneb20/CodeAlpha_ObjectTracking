"""Real-time object detection (YOLO) + tracking (SORT) on a webcam or video file.

  python detect_track.py --source 0                  # webcam
  python detect_track.py --source video.mp4 --save out.mp4 --no-display
"""
import argparse
import time

import cv2
import numpy as np

from sort_tracker import Sort


def color_for(i):
    rng = np.random.default_rng(i * 7919)
    return tuple(int(v) for v in rng.integers(60, 255, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="webcam index or video path")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--classes", type=int, nargs="*", help="COCO class ids to keep, e.g. 0 for person")
    ap.add_argument("--save"); ap.add_argument("--no-display", action="store_true")
    a = ap.parse_args()

    from ultralytics import YOLO                    # pre-trained YOLO (COCO, 80 classes)
    model = YOLO(a.model); names = model.names
    cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source {a.source}")
    tracker = Sort(max_age=20, min_hits=2, iou_threshold=0.3)
    writer, t0, n = None, time.time(), 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = model(frame, conf=a.conf, classes=a.classes, verbose=False)[0]
        dets = [(*b.xyxy[0].tolist(), float(b.conf), int(b.cls)) for b in res.boxes]
        for x1, y1, x2, y2, tid, cls, conf in tracker.update(dets):
            c = color_for(int(tid)); p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(frame, p1, p2, c, 2)
            text = f"#{int(tid)} {names[cls]} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (p1[0], p1[1] - th - 8), (p1[0] + tw + 4, p1[1]), c, -1)
            cv2.putText(frame, text, (p1[0] + 2, p1[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        n += 1
        cv2.putText(frame, f"FPS {n / (time.time() - t0):.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        if a.save:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), cap.get(cv2.CAP_PROP_FPS) or 25, (w, h))
            writer.write(frame)
        if not a.no_display:
            cv2.imshow("Detection + Tracking (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release(); writer and writer.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
