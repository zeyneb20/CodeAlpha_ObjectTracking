# CodeAlpha_ObjectTracking
Real-time object detection and tracking.
- Input: webcam or video file (OpenCV)
- Detector: pre-trained YOLOv8 (Ultralytics, COCO classes)
- Tracker: SORT implemented from scratch in `sort_tracker.py` (Kalman filter + Hungarian IoU matching)
- Output: boxes, labels, confidence and persistent tracking IDs drawn live; optional MP4 save.

```
pip install -r requirements.txt
python detect_track.py --source 0                       # webcam, press q to quit
python detect_track.py --source video.mp4 --save out.mp4
python detect_track.py --source 0 --classes 0           # people only
python test_sort.py                                     # tracker unit test, no model needed
```
`yolov8n.pt` downloads automatically on first run. Swap `--model yolov8s.pt` for higher accuracy.
