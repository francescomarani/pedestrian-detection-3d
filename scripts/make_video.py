"""Video of saved detections: camera image and bird's-eye view side by side."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from pedestrian_detection.dataset import ViewOfDelft
from pedestrian_detection.pipeline import load_detections
from pedestrian_detection.visualization import draw_bev, draw_boxes

FPS = 10  # frame rate of the dataset
HEIGHT = 608  # [px] half the camera resolution


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detections", type=Path, default=Path("outputs/detections.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/view_of_delft_PUBLIC"))
    parser.add_argument("--output", type=Path, default=Path("outputs/detections.mp4"))
    parser.add_argument("--annotations", action="store_true", help="also show ground truth")
    args = parser.parse_args()

    dataset = ViewOfDelft(args.data_dir)
    writer = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for index, people in sorted(load_detections(args.detections).items()):
        frame = dataset.frame(index)
        camera = draw_boxes(frame.image, people, frame.projection)
        width = round(camera.shape[1] * HEIGHT / camera.shape[0])
        camera = cv2.resize(camera, (width, HEIGHT), interpolation=cv2.INTER_AREA)
        truth = None
        if args.annotations:
            truth = [label.position for label in dataset.pedestrian_labels(index)]
        picture = np.hstack([camera, draw_bev(people, HEIGHT, truth)])
        if writer is None:
            size = (picture.shape[1], picture.shape[0])
            writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
        writer.write(picture)
    if writer is None:
        parser.error(f"no frames in {args.detections}")
    writer.release()
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
