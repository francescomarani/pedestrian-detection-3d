"""Average precision of saved detections against the dataset annotations."""

import argparse
import math
from pathlib import Path

from pedestrian_detection.dataset import ViewOfDelft
from pedestrian_detection.evaluation import (
    average_precision,
    evaluate_bev,
    evaluate_image,
    mean_average_precision,
)
from pedestrian_detection.pipeline import load_detections


def as_percent(value: float | None) -> str:
    """A curve with fewer than two points has no area."""
    return "undefined" if value is None or math.isnan(value) else f"{value:.1%}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detections", type=Path, default=Path("outputs/detections.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/view_of_delft_PUBLIC"))
    args = parser.parse_args()

    dataset = ViewOfDelft(args.data_dir)
    detections = load_detections(args.detections)
    indices = sorted(detections)
    people = [detections[i] for i in indices]
    labels = [dataset.pedestrian_labels(i) for i in indices]
    projections = [dataset.frame(i).projection for i in indices]

    for title, curves, threshold in (
        ("Image (IoU 0.2)", evaluate_image(people, labels, projections), 0.2),
        ("Bird's-eye view (4 m)", evaluate_bev(people, labels), 4.0),
    ):
        ap = average_precision(curves[threshold])
        mean = mean_average_precision(curves)
        print(f"{title:24} AP {as_percent(ap)}   mean over all thresholds {as_percent(mean)}")


if __name__ == "__main__":
    main()
