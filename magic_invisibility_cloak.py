"""
Magic Invisibility Cloak (Webcam)

This script turns a solid-colored cloak invisible in real-time.

Features:
- Auto HSV color detection via calibration (click-and-hold or ROI to sample cloak color)
- Morphological smoothing to reduce flicker and jagged edges
- Optional background recapture if camera/lighting changes
- Beginner-friendly structure and detailed step-by-step comments

Controls:
- c: Enter/exit color calibration mode (use mouse to draw ROI or click-and-hold)
- b: Capture/recapture clean background
- r: Reset color calibration
- s: Toggle mask smoothing on/off
- +/-: Increase/decrease mask dilation strength
- q or ESC: Quit

Requirements: Python 3, OpenCV (cv2), NumPy
"""

import cv2
import numpy as np
from collections import deque


def explain_print(message: str) -> None:
    """Utility to print important guidance to the console."""
    print(f"[INFO] {message}")


class HSVRange:
    """Represents an HSV color range with lower and upper bounds."""

    def __init__(self, lower: np.ndarray | None = None, upper: np.ndarray | None = None):
        self.lower = lower
        self.upper = upper

    def is_set(self) -> bool:
        return self.lower is not None and self.upper is not None


class CalibrationState:
    """Tracks interactive calibration state for mouse-based color sampling."""

    def __init__(self):
        self.active: bool = False
        self.dragging: bool = False
        self.start_pt: tuple[int, int] | None = None
        self.end_pt: tuple[int, int] | None = None
        self.hsv_samples: deque[np.ndarray] = deque(maxlen=50)  # rolling buffer of sampled HSV pixels

    def reset(self) -> None:
        self.hsv_samples.clear()
        self.start_pt = None
        self.end_pt = None


def robust_percentile_range(values: np.ndarray, low_pct: float = 5, high_pct: float = 95) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute a robust min/max using percentiles to ignore outliers.
    values is expected to be an array of HSV pixels with shape (N, 3).
    Returns lower and upper arrays suitable as thresholds.
    """
    low = np.percentile(values, low_pct, axis=0)
    high = np.percentile(values, high_pct, axis=0)
    # Ensure valid ordering and clip to HSV ranges used by OpenCV
    lower = np.clip(low, [0, 30, 30], [179, 255, 255]).astype(np.uint8)
    upper = np.clip(high, [0, 30, 30], [179, 255, 255]).astype(np.uint8)
    return lower, upper


def build_mask(frame_bgr: np.ndarray, hsv_range: HSVRange, smoothing: bool, dilation_iters: int) -> np.ndarray:
    """
    Create a binary mask where cloak pixels are white (255) and others are black (0).
    - Converts to HSV and thresholds using the calibrated range.
    - Optionally performs morphological operations to stabilize and smooth edges.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    if hsv_range.lower[0] <= hsv_range.upper[0]:
        # Standard single-interval hue range
        mask = cv2.inRange(hsv, hsv_range.lower, hsv_range.upper)
    else:
        # Wrap-around case (e.g., reds near 0/179). Combine two ranges.
        lower1 = np.array([0, hsv_range.lower[1], hsv_range.lower[2]], dtype=np.uint8)
        upper1 = np.array([hsv_range.upper[0], hsv_range.upper[1], hsv_range.upper[2]], dtype=np.uint8)
        lower2 = np.array([hsv_range.lower[0], hsv_range.lower[1], hsv_range.lower[2]], dtype=np.uint8)
        upper2 = np.array([179, hsv_range.upper[1], hsv_range.upper[2]], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)

    if smoothing:
        # Morphological operations to reduce flicker and holes
        kernel_open = np.ones((3, 3), np.uint8)
        kernel_close = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)
        if dilation_iters > 0:
            mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=dilation_iters)

    return mask


def overlay_invisible(frame_bgr: np.ndarray, background_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Replace cloak areas (mask==255) in the current frame with background pixels.
    The rest of the frame is left as-is.
    """
    mask_inv = cv2.bitwise_not(mask)
    subject = cv2.bitwise_and(frame_bgr, frame_bgr, mask=mask_inv)
    cloak_area = cv2.bitwise_and(background_bgr, background_bgr, mask=mask)
    combined = cv2.addWeighted(subject, 1.0, cloak_area, 1.0, 0)
    return combined


def sample_hsv_from_roi(frame_bgr: np.ndarray, pt1: tuple[int, int], pt2: tuple[int, int]) -> np.ndarray | None:
    """Return HSV pixels from a rectangular ROI in the frame. If invalid, return None."""
    x1, y1 = pt1
    x2, y2 = pt2
    x_min, x_max = min(x1, x2), max(x1, x2)
    y_min, y_max = min(y1, y2), max(y1, y2)
    if x_max - x_min < 3 or y_max - y_min < 3:
        return None
    roi = frame_bgr[y_min:y_max, x_min:x_max]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Flatten to list of pixels
    pixels = hsv.reshape(-1, 3)
    return pixels


def main() -> None:
    # 1) Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        explain_print("Could not access webcam. Try a different index or close other apps.")
        return

    # Set a reasonable resolution if supported
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # 2) Capture a clean static background to use for replacement
    explain_print("Point the camera at the background WITHOUT the cloak, then press 'b' to capture.")
    background_bgr: np.ndarray | None = None

    # 3) Calibration and mask options
    hsv_range = HSVRange()
    calibration = CalibrationState()
    smoothing_enabled = True
    dilation_iters = 1

    window_name = "Magic Invisibility Cloak"
    cv2.namedWindow(window_name)

    # Mouse callback to support ROI selection for calibration
    def on_mouse(event, x, y, flags, param):
        if not calibration.active:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            calibration.dragging = True
            calibration.start_pt = (x, y)
            calibration.end_pt = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and calibration.dragging:
            calibration.end_pt = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            calibration.dragging = False
            calibration.end_pt = (x, y)

    cv2.setMouseCallback(window_name, on_mouse)

    # Trackbar to visualize current HSV range (read-only reflect)
    def nothing(_):
        pass

    cv2.createTrackbar("Smoothing(0/1)", window_name, 1 if smoothing_enabled else 0, 1, nothing)
    cv2.createTrackbar("Dilate iters", window_name, dilation_iters, 5, nothing)

    last_frame_bgr: np.ndarray | None = None

    while True:
        ret, frame = cap.read()
        if not ret:
            explain_print("Frame grab failed. Exiting.")
            break

        frame_bgr = frame
        last_frame_bgr = frame_bgr.copy()

        # Update UI-configurable options from trackbars
        smoothing_enabled = cv2.getTrackbarPos("Smoothing(0/1)", window_name) == 1
        dilation_iters = cv2.getTrackbarPos("Dilate iters", window_name)

        # If in calibration mode and user defined a rectangle, sample HSV from ROI
        display_frame = frame_bgr.copy()
        if calibration.active and calibration.start_pt and calibration.end_pt:
            # Draw ROI rectangle for user feedback
            cv2.rectangle(display_frame, calibration.start_pt, calibration.end_pt, (0, 255, 0), 2)

            sampled = sample_hsv_from_roi(frame_bgr, calibration.start_pt, calibration.end_pt)
            if sampled is not None and sampled.size > 0:
                calibration.hsv_samples.append(sampled)

        # If we have collected enough samples, compute a robust HSV range
        if calibration.active and len(calibration.hsv_samples) > 0:
            all_samples = np.vstack(list(calibration.hsv_samples))
            lower, upper = robust_percentile_range(all_samples, 5, 95)

            # Expand hue range a bit to be tolerant; handle wrap-around
            hue_low, sat_low, val_low = lower
            hue_high, sat_high, val_high = upper

            # Expand by margin
            hue_margin = 10
            hue_low_expanded = int(hue_low) - hue_margin
            hue_high_expanded = int(hue_high) + hue_margin

            # Handle hue wrap-around with modular arithmetic on [0,179]
            hue_low_mod = (hue_low_expanded + 180) % 180
            hue_high_mod = (hue_high_expanded + 180) % 180

            lower_final = np.array([hue_low_mod, max(30, int(sat_low) - 20), max(30, int(val_low) - 20)], dtype=np.uint8)
            upper_final = np.array([hue_high_mod, min(255, int(sat_high) + 20), min(255, int(val_high) + 20)], dtype=np.uint8)

            hsv_range.lower = lower_final
            hsv_range.upper = upper_final

        # If background captured and hsv range set, perform the invisibility overlay
        if background_bgr is not None and hsv_range.is_set():
            mask = build_mask(frame_bgr, hsv_range, smoothing_enabled, dilation_iters)
            output = overlay_invisible(frame_bgr, background_bgr, mask)
        else:
            output = display_frame

        # On-screen info text
        info_lines = [
            "c: Calibrate color (draw ROI)",
            "b: Capture background", 
            "r: Reset calibration", 
            f"Smoothing: {'ON' if smoothing_enabled else 'OFF'} (toggle via trackbar)",
            f"Dilate iters: {dilation_iters} (trackbar)",
            f"Calibrating: {'YES' if calibration.active else 'NO'}",
            f"HSV set: {'YES' if hsv_range.is_set() else 'NO'}",
        ]
        y = 24
        for line in info_lines:
            cv2.putText(output, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            y += 24

        cv2.imshow(window_name, output)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):
            break
        elif key == ord('c'):
            # Toggle calibration mode
            calibration.active = not calibration.active
            if calibration.active:
                explain_print("Calibration ON: Draw a rectangle over the cloak area and keep it there for a second.")
            else:
                explain_print("Calibration OFF.")
            calibration.reset()
        elif key == ord('b'):
            # Capture/recapture background by averaging a few frames for stability
            explain_print("Capturing background... Hold still.")
            if last_frame_bgr is None:
                continue
            frames = []
            for _ in range(20):
                ret2, fr = cap.read()
                if not ret2:
                    continue
                frames.append(fr.astype(np.float32))
                cv2.waitKey(10)
            if frames:
                background_bgr = np.mean(frames, axis=0).astype(np.uint8)
                explain_print("Background captured.")
            else:
                explain_print("Background capture failed; try again.")
        elif key == ord('r'):
            # Reset HSV range and calibration samples
            calibration.reset()
            hsv_range = HSVRange()
            explain_print("Calibration reset.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


