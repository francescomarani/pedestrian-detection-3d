"""Find people in a camera image: YOLOv4, with HOG + SVM as fallback."""

from pathlib import Path

import cv2
import numpy as np

Box = list[int]  # [left, top, width, height] in pixels
Detection = tuple[Box, float]  # box and score

PERSON_CLASS_ID = 0  # "person" in the COCO class list
SCORE_THRESHOLD = 0.15
NMS_IOU_THRESHOLD = 0.4
YOLO_INPUT_SIZE = (608, 608)  # [px]
HOG_IMAGE_SCALE = 0.5  # HOG runs on a half-size image


def yolo_person_boxes(outputs: list[np.ndarray], width: int, height: int) -> list[Detection]:
    """Turn raw YOLO outputs into person boxes, after non-maximum suppression.

    Each output row is [cx, cy, w, h, objectness, one score per class], with the
    geometry relative to the image size.
    """
    boxes: list[Box] = []
    scores: list[float] = []
    for output in outputs:
        for row in output:
            class_scores = row[5:]
            class_id = np.argmax(class_scores)
            score = class_scores[class_id]
            if class_id != PERSON_CLASS_ID or score <= SCORE_THRESHOLD:
                continue
            center_x = int(row[0] * width)
            center_y = int(row[1] * height)
            box_width = int(row[2] * width)
            box_height = int(row[3] * height)
            boxes.append(
                [center_x - box_width // 2, center_y - box_height // 2, box_width, box_height]
            )
            scores.append(float(score))

    if not boxes:
        return []
    keep = cv2.dnn.NMSBoxes(boxes, scores, SCORE_THRESHOLD, NMS_IOU_THRESHOLD)
    return [(boxes[i], scores[i]) for i in np.asarray(keep, dtype=int).flatten()]


class YoloDetector:
    """YOLOv4 trained on COCO, run on the CPU with OpenCV DNN."""

    def __init__(self, weights: Path, config: Path):
        self.net = cv2.dnn.readNet(str(weights), str(config))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.output_layers = self.net.getUnconnectedOutLayersNames()

    def __call__(self, image: np.ndarray) -> list[Detection]:
        height, width = image.shape[:2]
        blob = cv2.dnn.blobFromImage(image, 1 / 255.0, YOLO_INPUT_SIZE, swapRB=True, crop=False)
        self.net.setInput(blob)
        return yolo_person_boxes(self.net.forward(self.output_layers), width, height)


class HogDetector:
    """OpenCV's HOG + linear SVM people detector."""

    def __init__(self):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def __call__(self, image: np.ndarray) -> list[Detection]:
        small = cv2.resize(image, None, fx=HOG_IMAGE_SCALE, fy=HOG_IMAGE_SCALE)
        boxes, weights = self.hog.detectMultiScale(
            small, winStride=(8, 8), padding=(4, 4), scale=1.05
        )
        return [
            ([int(value / HOG_IMAGE_SCALE) for value in box], min(float(weight), 1.0))
            for box, weight in zip(boxes, weights, strict=True)
        ]


def load_detector(model_dir: Path) -> YoloDetector | HogDetector:
    """YOLOv4 if its two files are in `model_dir`, otherwise HOG."""
    weights = Path(model_dir) / "yolov4.weights"
    config = Path(model_dir) / "yolov4.cfg"
    if weights.is_file() and config.is_file():
        return YoloDetector(weights, config)
    print(f"YOLOv4 files not found in {model_dir}: using the weaker HOG detector")
    return HogDetector()
