# Magic Invisibility Cloak (Webcam)

Turn a solid-colored cloak invisible in real-time using your webcam.

## Features
- Auto HSV color detection via interactive calibration (draw ROI over cloak)
- Mask smoothing with morphological operations to reduce flicker and jagged edges
- Optional background recapture if the camera moves or lighting changes
- Beginner-friendly, well-commented Python code

## Requirements
- Python 3.9+ recommended
- Webcam

Install dependencies:

```bash
pip install -r requirements.txt
```

## How it Works (High Level)
1. Capture a clean background (no cloak) to replace cloak pixels later.
2. Calibrate the cloak color: draw a rectangle over the cloak; the script computes a robust HSV range automatically.
3. Each frame: threshold in HSV to get the cloak mask, smooth it, then replace those pixels with the saved background.

## Run

```bash
python magic_invisibility_cloak.py
```

If your webcam is not index 0, edit the script to change `cv2.VideoCapture(0)` to another index.

## Controls
- `c`: Enter/exit color calibration (draw a rectangle over the cloak)
- `b`: Capture/recapture background (average of multiple frames)
- `r`: Reset calibration (clear HSV range)
- `Smoothing(0/1)` trackbar: Toggle mask smoothing on/off
- `Dilate iters` trackbar: Adjust edge thickness/smoothing
- `q` or `ESC`: Quit

Tips:
- Ensure the cloak is a solid, fairly uniform color that does not appear elsewhere in the scene.
- Avoid highly reflective or patterned materials.
- Re-capture the background after moving the camera or when lighting changes using `b`.

## Notes for Beginners
- OpenCV uses HSV ranges: Hue [0,179], Saturation [0,255], Value [0,255]. We compute a robust percentile range from samples to be tolerant to noise and use small margins.
- Morphological open/close operations remove speckles and fill small holes in the mask; dilation expands the mask slightly to avoid edge gaps.
- The code is fully commented; open `magic_invisibility_cloak.py` to learn how each step works.

## Troubleshooting
- If the cloak is not disappearing:
  - Re-run calibration (`c`) and draw ROI tightly around the cloak.
  - Increase `Dilate iters`.
  - Ensure you captured the background (`b`) without the cloak visible.
- If too much of the scene disappears:
  - Reduce `Dilate iters`.
  - Recalibrate using a smaller ROI that excludes shadows/highlights.
- If frames lag, reduce resolution or close other apps using the camera.

## License
MIT

