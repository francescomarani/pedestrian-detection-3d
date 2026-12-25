"""Average precision in the image and in bird's-eye view.

Precision and recall are computed for every frame and then averaged over the
frames. This differs from benchmarks that pool all detections first, so the
numbers can only be compared with results obtained in the same way.

* Image: the 3D box of each detection is projected into the image and matched to
  the annotated 2D box by intersection over union (IoU).
* Bird's-eye view: detections are matched to annotations by distance on the
  ground, as in the nuScenes benchmark.
"""

from collections.abc import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .dataset import Label
from .geometry import image_box
from .localization import Pedestrian

IOU_THRESHOLDS = [i / 10 for i in range(11)]
SCORE_THRESHOLDS = [i / 10 for i in range(11)]  # image evaluation
DISTANCE_THRESHOLDS = [0.5, 1.0, 2.0, 4.0]  # [m]
UNMATCHED_DISTANCE = 4.0  # [m] matching cost of leaving a point without a partner


def iou(a: Sequence[int], b: Sequence[int]) -> float:
    """Intersection over union of two (top, left, bottom, right) boxes."""
    height = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    width = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = height * width
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union


def drop_overlaps(boxes: list[Sequence[int]], scores: list[float]) -> list[Sequence[int]]:
    """Keep the best-scoring box of every group of overlapping boxes."""
    kept: list[Sequence[int]] = []
    for i in np.argsort(-np.asarray(scores, dtype=np.float32), kind="stable"):
        if all(iou(boxes[i], other) <= 0 for other in kept):
            kept.append(boxes[i])
    return kept


def precision_recall(true_positives: int, n_predicted: int, n_truth: int) -> tuple[float, float]:
    """Share of the detections that are right, and share of the people that are found."""
    precision = 1.0 if true_positives == n_predicted else true_positives / n_predicted
    recall = 0.0 if n_truth == 0 else true_positives / n_truth
    return precision, recall


def _assign(cost: np.ndarray, padding: float) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one assignment of minimum cost between rows (truth) and columns (predicted)."""
    n_truth, n_predicted = cost.shape
    size = max(n_truth, n_predicted)
    square = np.full((size, size), padding)
    square[:n_truth, :n_predicted] = cost
    rows, columns = linear_sum_assignment(square)
    real = (rows < n_truth) & (columns < n_predicted)
    return rows[real], columns[real]


def area_under_curve(recall: np.ndarray, precision: np.ndarray) -> float | None:
    """Trapezoid area, or None with under two points or a recall that is not monotonic."""
    steps = np.diff(recall)
    if len(recall) < 2 or (np.any(steps < 0) and np.any(steps > 0)):
        return None
    sign = -1.0 if np.any(steps < 0) else 1.0
    return float(sign * np.trapezoid(precision, recall))


def evaluate_image(
    detections: list[list[Pedestrian]],
    labels: list[list[Label]],
    projections: list[np.ndarray],
) -> dict[float, np.ndarray]:
    """Precision and recall (one row per score threshold) for every IoU threshold.

    The three lists have one entry per frame. Overlapping boxes are reduced to the
    best one before matching.
    """
    boxes = [
        [image_box(person.position, person.height, projection) for person in people]
        for people, projection in zip(detections, projections, strict=True)
    ]
    curves = []
    for score_threshold in SCORE_THRESHOLDS:
        per_frame = []
        for people, predicted, truth in zip(detections, boxes, labels, strict=True):
            chosen = [i for i, p in enumerate(people) if np.float32(p.score) >= score_threshold]
            kept = drop_overlaps([predicted[i] for i in chosen], [people[i].score for i in chosen])
            overlap = np.array([[iou(t.box, box) for box in kept] for t in truth])
            overlap = overlap.reshape(len(truth), len(kept))
            rows, columns = _assign(1 - overlap, padding=1.0)
            per_frame.append(
                [
                    precision_recall(
                        int(np.sum(overlap[rows, columns] > threshold)), len(kept), len(truth)
                    )
                    for threshold in IOU_THRESHOLDS
                ]
            )
        curves.append(np.mean(per_frame, axis=0))
    curves = np.swapaxes(np.asarray(curves), 0, 1)
    return dict(zip(IOU_THRESHOLDS, curves, strict=True))


def evaluate_bev(
    detections: list[list[Pedestrian]], labels: list[list[Label]]
) -> dict[float, np.ndarray]:
    """Precision and recall, sorted by recall, for every distance threshold."""
    scores = np.array([person.score for people in detections for person in people])
    # One threshold per detection. A score that rounds up falls just below its own threshold.
    score_thresholds = np.unique(np.around(scores, 4))

    distances = []
    for people, truth in zip(detections, labels, strict=True):
        distance = np.array(
            [
                [np.hypot(*(t.position - p.position)[[0, 2]].astype(float)) for p in people]
                for t in truth
            ]
        )
        distances.append(distance.reshape(len(truth), len(people)))

    curves = []
    for score_threshold in score_thresholds:
        per_frame = []
        for people, distance in zip(detections, distances, strict=True):
            chosen = [i for i, p in enumerate(people) if p.score >= score_threshold]
            cost = distance[:, chosen]
            rows, columns = _assign(cost, padding=UNMATCHED_DISTANCE)
            per_frame.append(
                [
                    precision_recall(
                        int(np.sum(cost[rows, columns] < threshold)), len(chosen), len(cost)
                    )
                    for threshold in DISTANCE_THRESHOLDS
                ]
            )
        curves.append(np.mean(per_frame, axis=0))
    curves = np.swapaxes(np.asarray(curves), 0, 1)

    result = {}
    for threshold, curve in zip(DISTANCE_THRESHOLDS, curves, strict=True):
        curve = curve[curve[:, 1].argsort()]
        curve[:, 0] = np.maximum.accumulate(curve[::-1, 0])[::-1]  # precision envelope
        result[threshold] = curve
    return result


def average_precision(curve: np.ndarray) -> float | None:
    """Area under one precision-recall curve (columns: precision, recall)."""
    precision, recall = curve.T
    return area_under_curve(recall, precision)


def mean_average_precision(curves: dict[float, np.ndarray]) -> float:
    """Mean over the thresholds, skipping curves whose area is not defined."""
    areas = [average_precision(curve) for curve in curves.values()]
    defined = [area for area in areas if area is not None]
    return float(np.mean(defined)) if defined else float("nan")
