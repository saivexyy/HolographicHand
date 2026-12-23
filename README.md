# Holographic Hand

A real-time hand-tracking project that uses a webcam to detect hand landmarks and display holographic-style jellyfish animations and particle effects.

## Features

- Real-time hand landmark detection using MediaPipe.
- Supports tracking up to two hands.
- Open-hand gesture detection.
- Animated jellyfish overlay using sequential image frames.
- Particle effects around tracked fingertips.
- Automatic download of the MediaPipe Hand Landmarker model when it is missing.

## Tech stack

- Python
- OpenCV
- MediaPipe Tasks
- NumPy

## Project structure

```text
HolographicHand/
├── main.py
├── hand_landmarker.task
├── requirements.txt
├── HolographicHand.spec
└── jellyfish_frames/
    ├── frame_0001.png
    ├── frame_0002.png
    └── ...
```

Keep the `jellyfish_frames` directory beside `main.py`. The application searches for this folder and loads the PNG/JPG animation frames from it.

## Setup

Use Python 3.10–3.12 if possible, because compatibility of computer-vision packages can vary across Python versions.

1. Clone or download this repository.
2. Open a terminal in the project folder.
3. (Optional but recommended) Create and activate a virtual environment.
4. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

5. Run the application:

```bash
python main.py
```

The script downloads `hand_landmarker.task` automatically if the model file is missing. A working webcam is required. Press **Q** to quit the camera window.

## Notes

- The animation will not load until the `jellyfish_frames/` folder and its image files are added to the repository.
- Large animation folders may need to be uploaded in batches. GitHub's web uploader limits each file to 25 MB and each batch to fewer than 100 files.
- Do not upload virtual environments, cache folders, or generated `build/` and `dist/` directories.

## Author

**SAHIL JAISWAR**  
GitHub: [@saivexyy](https://github.com/saivexyy)
