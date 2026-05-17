"""
vision_algorithm.py  ——  核心算法引擎（YOLO + 跟踪 + 动态置信度）
"""

import cv2
import numpy as np
from collections import defaultdict
from ultralytics import YOLO

# ---------------------------- 全局模型 ----------------------------
_MODEL = None

def _get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = YOLO("yolov8n.pt")
    return _MODEL

# ---------------------------- 全局置信度阈值 ----------------------------
CONFIDENCE_THRESHOLD = 0.15

def set_confidence_threshold(val: float):
    """外部调用，动态调整置信度（不影响 process_frame 签名）"""
    global CONFIDENCE_THRESHOLD
    CONFIDENCE_THRESHOLD = max(0.05, min(1.0, val))

# ---------------------------- 滑动平均平滑器 ----------------------------
class CentroidSmoother:
    def __init__(self, alpha=0.3):
        self.alpha = alpha
        self.centers = {}

    def update(self, track_id, new_x, new_y):
        if track_id not in self.centers:
            self.centers[track_id] = (new_x, new_y)
        else:
            old_x, old_y = self.centers[track_id]
            smooth_x = int(self.alpha * new_x + (1 - self.alpha) * old_x)
            smooth_y = int(self.alpha * new_y + (1 - self.alpha) * old_y)
            self.centers[track_id] = (smooth_x, smooth_y)
        return self.centers[track_id]

    def remove_stale(self, active_ids):
        stale = [tid for tid in self.centers if tid not in active_ids]
        for tid in stale:
            del self.centers[tid]

_SMOOTHER = CentroidSmoother(alpha=0.3)

# ---------------------------- 内部函数（保持原接口） ----------------------------
def _preprocess_and_segment(image, threshold_val):
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray_image

def _analyze_contours(binary_mask, min_area):
    return [], []

def _draw_annotations(image, contours, centers):
    return image.copy()

# ---------------------------- 主处理函数 ----------------------------
def process_frame(image, threshold_val, min_area):
    model = _get_model()
    results = model.track(image, conf=CONFIDENCE_THRESHOLD, iou=0.5, persist=True, verbose=False)

    annotated_image = image.copy()
    centers = []
    active_ids = set()

    if results[0].boxes is not None:
        boxes = results[0].boxes
        for box in boxes:
            track_id = None
            if box.id is not None:
                track_id = int(box.id[0])
                active_ids.add(track_id)

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            raw_cx = int((x1 + x2) / 2)
            raw_cy = int((y1 + y2) / 2)

            if track_id is not None:
                smooth_cx, smooth_cy = _SMOOTHER.update(track_id, raw_cx, raw_cy)
            else:
                smooth_cx, smooth_cy = raw_cx, raw_cy

            centers.append((smooth_cx, smooth_cy))
            cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.drawMarker(annotated_image, (smooth_cx, smooth_cy), (0, 0, 255),
                           cv2.MARKER_CROSS, 20, 2)
            label = f"ID:{track_id}" if track_id else str(len(centers))
            cv2.putText(annotated_image, label, (smooth_cx + 10, smooth_cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    _SMOOTHER.remove_stale(active_ids)
    pill_count = len(centers)
    return annotated_image, pill_count, centers