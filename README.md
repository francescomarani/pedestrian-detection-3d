# 3D Pedestrian Detection with Camera, LiDAR and Radar

A camera sees that somebody is there, but not how far away. This project combines a camera with LiDAR and radar to find the people 5 to 40 m in front of a car and tell where each of them stands.

![Left: the camera image with a box around each person. Right: the same people seen from above](media/detections.gif)

*A drive through the centre of Delft. Right: the same people from above, with the car at the bottom.*

## How it works

![One frame of the drive with four people in boxes, and their positions from above](media/frame_6377.jpg)

Take the person next to the blue lorry.

1. **Find them in the image.** YOLOv4 draws a box around every person with a score above 0.15. Where boxes overlap, only the best one stays.
2. **Measure the distance.** The LiDAR points are projected into the image, and the ones that land inside the box are kept. Some of them hit the street behind, so I take the median distance.
3. **Place them on the street.** The middle of the bottom edge of the box is where the feet are. Together with the distance that gives one point in space: this person is about 13 m ahead and 2 m to the left of the camera.

Far away there may be no LiDAR point in the box. Then I use the radar. It is much sparser, so points close to the centre of the box count too. If the radar sees nothing either, the ray through the feet is followed until it meets the road.

Every frame is handled on its own, without tracking people from one frame to the next.

## Results

I measured it on 116 frames in which a pedestrian crosses the street (1430 to 1545 of the dataset).

| | A detection is right if | Average precision |
|---|---|--:|
| In the image | the boxes overlap by more than 20 % (IoU) | 51.9 % |
| From above | the position is less than 4 m off | 52.5 % |

Over a range of thresholds the mean is 26.8 % in the image (IoU 0 to 1) and 45.4 % from above (0.5, 1, 2 and 4 m). Precision and recall are computed per frame and averaged over the sequence.

Four full sequences to watch: [06337](media/sequence_06337.mp4), [06653](media/sequence_06653.mp4), [07565](media/sequence_07565.mp4) and [08035](media/sequence_08035.mp4).

## Repository structure

```text
src/pedestrian_detection/
    detector_2d.py     YOLOv4 and HOG people detectors
    localization.py    distance from LiDAR, radar or ground plane
    geometry.py        camera projection and ground plane
    dataset.py         View-of-Delft frame and label reader
    pipeline.py        runs a frame, saves and loads detections
    evaluation.py      AP in the image and in bird's-eye view
    visualization.py   camera boxes and top view
scripts/               detect_image, run_sequence, evaluate, make_video
tests/                 synthetic scenes with known answers
media/                 pictures and videos of this page
third_party/           precomputed ground planes of the dataset
```

## Setup and run

### On a photo

Python 3.10 or newer, no graphics card needed. YOLOv4 is a download of about 250 MB.

```bash
git clone https://github.com/francescomarani/pedestrian-detection-3d.git
cd pedestrian-detection-3d
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest

mkdir -p models/yolov4
curl -L -o models/yolov4/yolov4.cfg \
    https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4.cfg
curl -L -o models/yolov4/yolov4.weights \
    https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov4.weights
curl -L -o models/person.jpg \
    https://raw.githubusercontent.com/AlexeyAB/darknet/master/data/person.jpg
python scripts/detect_image.py models/person.jpg    # writes outputs/detections.jpg
```

### On the drive

The recordings are from the View-of-Delft dataset. The authors give access on request, see the [dataset page](https://github.com/tudelft-iv/view-of-delft-dataset). Put the files here:

```text
data/view_of_delft_PUBLIC/
    lidar/training/image_2/    01430.jpg
    lidar/training/velodyne/   01430.bin
    lidar/training/calib/      01430.txt
    lidar/training/label_2/    01430.txt
    radar/training/velodyne/   01430.bin
    radar/training/calib/      01430.txt
```

```bash
python scripts/run_sequence.py --start 1430 --end 1545    # find the people, write outputs/detections.json
python scripts/evaluate.py                                # the numbers above
python scripts/make_video.py --annotations                # a video like the ones above
```

The distance is computed in [`localization.py`](src/pedestrian_detection/localization.py), the numbers in [`evaluation.py`](src/pedestrian_detection/evaluation.py). `pipeline.py` puts the steps together.

## Credits

Francesco Marani, TU Delft, MSc Robotics, 2025/26.

- The pictures and videos come from the [View-of-Delft dataset](https://intelligent-vehicles.org/datasets/view-of-delft/), free for non-commercial research under its own licence: A. Palffy, E. Pool, S. Baratam, J. Kooij and D. Gavrila, "Multi-class Road User Detection with 3+1D Radar in the View-of-Delft Dataset", IEEE Robotics and Automation Letters, 2022.
- The road planes in `third_party/ground_planes.json` were computed by the Intelligent Vehicles group of TU Delft.
- YOLOv4 is by A. Bochkovskiy, C.-Y. Wang and H.-Y. M. Liao, with the weights from [AlexeyAB/darknet](https://github.com/AlexeyAB/darknet).

## Data and materials

The recordings, their labels and the YOLOv4 weights are not included, the setup above says where to get them. The pictures and videos on this page were made from the View-of-Delft dataset and stay under its research licence.
