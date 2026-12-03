#!/usr/bin/env python3
"""
YOLO-based tracker for the white disk on the metallic-bead bath.

Folder structure (identical to your original script):
    FolderName_analisis/
        csv/
            videoname.csv
        videos/
            videoname_tracked.mp4

Two modes:
  A) Custom-trained YOLO model (recommended for best quality)
  B) Hybrid mode: general YOLO + size/brightness/proximity filters
     (works out-of-the-box, no training required)

Installation:
    pip install ultralytics opencv-python pandas numpy
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from collections import deque
import argparse
import sys

# ----------------------------------------------------------------------
# Try to import YOLO
# ----------------------------------------------------------------------
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("ERROR: ultralytics not installed.")
    print("Run:  pip install ultralytics")
    sys.exit(1)


# ----------------------------------------------------------------------
# Mouse click helper
# ----------------------------------------------------------------------
clicks = []

def mouse_callback(event, x, y, flags, param):
    global clicks
    if event == cv2.EVENT_LBUTTONDOWN:
        clicks.append((x, y))
        print(f"  Click at ({x}, {y})")


def ask_user_click(frame, title="Click the CENTER of the white particle"):
    global clicks
    clicks = []
    win = "YOLO Tracker - click particle then press any key"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, mouse_callback)

    print(f"\n>>> {title}")
    print("    Click on the particle center, then press any key (ESC = cancel)")

    while True:
        disp = frame.copy()
        for pt in clicks:
            cv2.circle(disp, pt, 14, (0, 255, 0), 2)
            cv2.circle(disp, pt, 3, (0, 0, 255), -1)
        cv2.imshow(win, disp)
        key = cv2.waitKey(20) & 0xFF
        if key == 27:
            cv2.destroyWindow(win)
            raise RuntimeError("Cancelled by user")
        if clicks and key != 255:
            break

    cv2.destroyWindow(win)
    if not clicks:
        raise RuntimeError("No click received")
    return clicks[0]


# ----------------------------------------------------------------------
# Bath detection (blue rim)
# ----------------------------------------------------------------------
def detect_bath(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (90, 40, 40), (135, 255, 255))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    largest = max(cnts, key=cv2.contourArea)
    (cx, cy), r = cv2.minEnclosingCircle(largest)
    if r < 120:
        return None
    return (float(cx), float(cy)), float(r * 0.88)


def create_bath_mask(shape, center, radius):
    m = np.zeros(shape[:2], np.uint8)
    cv2.circle(m, (int(center[0]), int(center[1])), int(radius), 255, -1)
    return m


# ----------------------------------------------------------------------
# Helper: score a detection
# ----------------------------------------------------------------------
def score_detection(x, y, w, h, conf, prev_x, prev_y, target_r, frame_gray):
    """Higher score = better candidate for our white disk."""
    cx, cy = x + w / 2, y + h / 2
    r_est = max(w, h) / 2.0

    # Distance to previous position
    dist = np.hypot(cx - prev_x, cy - prev_y)

    # Size similarity
    size_diff = abs(r_est - target_r)

    # Brightness inside the box (white particle should be bright)
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(frame_gray.shape[1], int(x + w)), min(frame_gray.shape[0], int(y + h))
    if x2 <= x1 or y2 <= y1:
        brightness = 0
    else:
        brightness = frame_gray[y1:y2, x1:x2].mean()

    # Combined score (tune weights if needed)
    score = (
        conf * 40.0
        - dist * 0.6
        - size_diff * 1.8
        + brightness * 0.25
    )
    return score, cx, cy, r_est


# ----------------------------------------------------------------------
# Track one video with YOLO
# ----------------------------------------------------------------------
def track_one_video_yolo(
    video_path,
    model,
    center,
    radius,
    target_radius,
    csv_folder,
    video_folder,
    conf_threshold=0.15,
    process_fraction=1.0,
    use_ultralytics_track=True,
):
    video_path = Path(video_path)
    print(f"\n  → {video_path.name}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print("    Cannot open video")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames_to_process = int(total_frames * process_fraction)

    # Crop around bath for output video
    margin = 15
    x1 = max(int(center[0] - radius) - margin, 0)
    y1 = max(int(center[1] - radius) - margin, 0)
    x2 = min(int(center[0] + radius) + margin, width)
    y2 = min(int(center[1] + radius) + margin, height)
    crop_w, crop_h = x2 - x1, y2 - y1

    bath_mask = create_bath_mask((height, width), center, radius)

    # ---- Initial click for this video ----
    ret, frame0 = cap.read()
    if not ret:
        print("    Cannot read first frame")
        cap.release()
        return

    click_x, click_y = ask_user_click(
        frame0, f"Starting position in {video_path.name}"
    )
    prev_x, prev_y = float(click_x), float(click_y)
    prev_r = float(target_radius)

    # Output paths (same as your original script)
    out_csv = csv_folder / f"{video_path.stem}.csv"
    out_vid = video_folder / f"{video_path.stem}_tracked.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_vid), fourcc, fps, (crop_w, crop_h))

    positions = []
    trajectory = deque(maxlen=150)
    lost_frames = 0
    max_lost = 30

    # Reset video
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame_idx = 0

    # For ultralytics built-in tracker
    track_id_we_follow = None

    while frame_idx < frames_to_process:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found = False
        best_cx, best_cy, best_r = prev_x, prev_y, prev_r

        # ----------------------------------------------------------
        # YOLO inference
        # ----------------------------------------------------------
        if use_ultralytics_track:
            # Use built-in tracker (ByteTrack / BoT-SORT)
            results = model.track(
                frame,
                persist=True,
                conf=conf_threshold,
                verbose=False,
                imgsz=640,
            )
        else:
            results = model.predict(
                frame,
                conf=conf_threshold,
                verbose=False,
                imgsz=640,
            )

        boxes = results[0].boxes
        candidates = []

        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            ids = boxes.id.cpu().numpy() if boxes.id is not None else [None] * len(confs)

            for i, (box, conf, tid) in enumerate(zip(xyxy, confs, ids)):
                x1b, y1b, x2b, y2b = box
                w, h = x2b - x1b, y2b - y1b
                cx = (x1b + x2b) / 2
                cy = (y1b + y2b) / 2

                # Must be inside the bath
                if np.hypot(cx - center[0], cy - center[1]) > radius * 0.92:
                    continue

                score, scx, scy, sr = score_detection(
                    x1b, y1b, w, h, conf, prev_x, prev_y, target_radius, gray
                )
                candidates.append((score, scx, scy, sr, tid, conf))

        # Choose the best candidate
        if candidates:
            candidates.sort(key=lambda t: t[0], reverse=True)
            best = candidates[0]
            score, best_cx, best_cy, best_r, tid, conf = best

            # Accept only if score is reasonable or close to previous position
            dist = np.hypot(best_cx - prev_x, best_cy - prev_y)
            if score > 15 or dist < prev_r * 4.5:
                prev_x, prev_y, prev_r = best_cx, best_cy, best_r
                # Smooth radius a little
                prev_r = 0.7 * prev_r + 0.3 * target_radius
                found = True
                lost_frames = 0
                if tid is not None:
                    track_id_we_follow = tid

        if not found:
            lost_frames += 1

        # Record
        if found or lost_frames < 5:          # keep last known position briefly
            positions.append({
                "frame": frame_idx,
                "time": frame_idx / fps,
                "x": prev_x,
                "y": prev_y,
                "radius": prev_r,
            })
            if found:
                trajectory.append((int(prev_x), int(prev_y)))

        # -------------------- Visualization --------------------
        cropped = frame[y1:y2, x1:x2].copy()

        # Bath circle
        cv2.circle(
            cropped,
            (int(center[0] - x1), int(center[1] - y1)),
            int(radius),
            (0, 255, 0),
            2,
        )

        if found or lost_frames < 8:
            px = int(prev_x - x1)
            py = int(prev_y - y1)
            pr = max(int(prev_r), 5)
            color = (0, 255, 0) if found else (0, 165, 255)
            cv2.circle(cropped, (px, py), pr, color, 2)
            cv2.circle(cropped, (px, py), 3, (0, 0, 255), -1)

            # Trajectory
            pts = [(int(tx - x1), int(ty - y1)) for tx, ty in trajectory]
            for i in range(1, len(pts)):
                cv2.line(cropped, pts[i - 1], pts[i], (0, 200, 255), 2)

        status = f"f={frame_idx}  ({prev_x:.0f},{prev_y:.0f})"
        if not found:
            status += "  LOST"
        cv2.putText(
            cropped, status, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
        )

        writer.write(cropped)

        frame_idx += 1
        if frame_idx % 120 == 0:
            print(f"    {frame_idx}/{frames_to_process} frames")

    cap.release()
    writer.release()

    df = pd.DataFrame(positions)
    if len(df) > 0:
        df.to_csv(out_csv, index=False, float_format="%.4f")
        print(f"    CSV  → {out_csv.name}  ({len(df)} points)")
    else:
        print("    WARNING: no points saved")
    print(f"    Video → {out_vid.name}")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="YOLO tracker for white disk")
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Path to YOLO model (.pt). Use your custom trained model for best results.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.15,
        help="Confidence threshold (lower = more detections)",
    )
    parser.add_argument(
        "--fraction",
        type=float,
        default=1.0,
        help="Fraction of each video to process (0-1)",
    )
    args = parser.parse_args()

    # ==============================================================
    #  EDIT YOUR FOLDERS HERE (same style as your original script)
    # ==============================================================
    folders = [
        # Path(r"C:\Users\aleph\Documents\UdeA\QUINTO SEMESTRE\Experimental IV\Proyecto final\Videos de muestra 10 s desde 30-80"),
        Path(r"C:\Users\aleph\Documents\UdeA\QUINTO SEMESTRE\Experimental IV\Proyecto final\Videos de muestra 30 s desde 30-80"),
        # Path(r"C:\Users\aleph\Documents\UdeA\QUINTO SEMESTRE\Experimental IV\Proyecto final\vids 90-45 hz"),
    ]
    # ==============================================================

    print(f"Loading YOLO model: {args.model}")
    model = YOLO(args.model)
    print("Model loaded.\n")

    for folder in folders:
        folder = Path(folder)
        if not folder.exists():
            print(f"Folder not found, skipping: {folder}")
            continue

        video_files = sorted(folder.glob("*.mp4"))
        if not video_files:
            print(f"No videos in {folder}")
            continue

        # Output structure (identical to your original code)
        analysis_folder = folder.parent / f"{folder.name}_analisis"
        csv_folder = analysis_folder / "csv"
        video_folder = analysis_folder / "videos"
        csv_folder.mkdir(parents=True, exist_ok=True)
        video_folder.mkdir(parents=True, exist_ok=True)

        print("=" * 60)
        print(f"Folder : {folder.name}")
        print(f"Videos : {len(video_files)}")
        print(f"Output : {analysis_folder}")
        print("=" * 60)

        # ----- Learn bath + particle size from the FIRST video -----
        first = video_files[0]
        print(f"\nLearning from first video: {first.name}")
        cap = cv2.VideoCapture(str(first))
        ret, frame0 = cap.read()
        cap.release()
        if not ret:
            print("  Cannot read first video")
            continue

        bath = detect_bath(frame0)
        if bath is None:
            print("  Blue rim not detected → using full frame")
            h, w = frame0.shape[:2]
            center = (w / 2.0, h / 2.0)
            radius = min(w, h) * 0.45
        else:
            center, radius = bath
            print(f"  Bath: center=({center[0]:.0f},{center[1]:.0f})  R={radius:.0f}")

        # Click to measure the real size of the disk
        cx, cy = ask_user_click(
            frame0,
            "FIRST video – click the particle to MEASURE its size"
        )

        # Estimate radius from a local bright blob
        gray = cv2.cvtColor(frame0, cv2.COLOR_BGR2GRAY)
        local = np.zeros_like(gray)
        cv2.circle(local, (cx, cy), 80, 255, -1)
        masked = cv2.bitwise_and(gray, gray, mask=local)
        _, th = cv2.threshold(masked, 100, 255, cv2.THRESH_BINARY)
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        target_radius = 30.0
        for c in cnts:
            if cv2.pointPolygonTest(c, (float(cx), float(cy)), False) >= 0:
                (_, _), target_radius = cv2.minEnclosingCircle(c)
                break
        print(f"  Measured particle radius ≈ {target_radius:.1f} px")
        print("  This size will be used for the whole folder.\n")

        # ----- Process all videos -----
        for vid in video_files:
            try:
                track_one_video_yolo(
                    vid,
                    model=model,
                    center=center,
                    radius=radius,
                    target_radius=target_radius,
                    csv_folder=csv_folder,
                    video_folder=video_folder,
                    conf_threshold=args.conf,
                    process_fraction=args.fraction,
                    use_ultralytics_track=True,
                )
            except Exception as e:
                print(f"  FAILED {vid.name}: {e}")

    print("\n===== Finished all folders =====")


if __name__ == "__main__":
    main()
