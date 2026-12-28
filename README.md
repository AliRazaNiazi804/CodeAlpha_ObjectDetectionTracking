# Object Detection and Tracking Experiment

A Python computer-vision desktop application for experimenting with detection in webcam and video input.

## UI / UX preview

![Object Detection desktop UI preview](assets/object-detection-ui-preview.svg)

*Conceptual desktop UI preview based on the Tkinter controls and video display in the source code. The camera frame is illustrative, not a captured detection result.*

## Visual workflow

![Object Detection workflow](assets/object-detection-workflow.svg)

*Workflow diagram of video input, frame processing, and the available classical vision methods.*

## Features

- Select a webcam or a video file as input.
- Display processed video frames in a desktop interface.
- Experiment with Haar Cascade-based detection and an edge-detection alternative.
- Draw visual indicators around detected regions.

## Technology

- Python
- OpenCV
- Tkinter
- Pillow
- NumPy

## Run locally

1. Install Python 3.8 or later.
2. Clone this repository and open its directory.
3. Install the dependencies:

```bash
pip install opencv-python pillow numpy
```

Tkinter is included with many standard Python installations. It is not normally installed using pip.

4. Run:

```bash
python object_detection.py
```

Allow camera access if using a webcam. Detection results depend on lighting, camera quality, input video, and the selected method.

## Repository contents

- `object_detection.py` — application source
- `requirements.txt` — dependency list
- `QUICK_START.md` — additional setup notes
- `assets/object-detection-workflow.svg` — workflow diagram
- `assets/object-detection-ui-preview.svg` — conceptual UI preview

## Scope and limitations

This repository is an educational computer-vision prototype. Haar Cascade and edge detection are classical image-processing approaches; this README does not claim that a deep-learning detector such as YOLO is implemented.
