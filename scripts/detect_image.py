"""Run the image detector on any picture and draw the person boxes."""

import argparse
from pathlib import Path

import cv2

from pedestrian_detection.detector_2d import load_detector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path("models/yolov4"))
    parser.add_argument("--output", type=Path, default=Path("outputs/detections.jpg"))
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f"cannot read {args.image}")
    for (left, top, width, height), score in load_detector(args.model_dir)(image):
        print(f"person  score {score:.2f}  left {left}  top {top}  width {width}  height {height}")
        cv2.rectangle(image, (left, top), (left + width, top + height), (0, 255, 0), 2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), image)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
