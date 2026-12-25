"""Detect pedestrians in a range of frames and save their 3D positions."""

import argparse
from collections import Counter
from pathlib import Path

from pedestrian_detection.dataset import ViewOfDelft
from pedestrian_detection.detector_2d import load_detector
from pedestrian_detection.pipeline import detect_pedestrians, save_detections


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/view_of_delft_PUBLIC"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/yolov4"))
    parser.add_argument("--start", type=int, default=1430, help="first frame")
    parser.add_argument("--end", type=int, default=1545, help="last frame, included")
    parser.add_argument("--output", type=Path, default=Path("outputs/detections.json"))
    args = parser.parse_args()

    dataset = ViewOfDelft(args.data_dir)
    detector = load_detector(args.model_dir)
    detections = {}
    for index in range(args.start, args.end + 1):
        detections[index] = detect_pedestrians(dataset.frame(index), detector)
        print(f"frame {index}: {len(detections[index])} pedestrians")

    save_detections(args.output, detections)
    sources = Counter(p.depth_source for people in detections.values() for p in people)
    print(f"depth taken from: {dict(sources)}")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
