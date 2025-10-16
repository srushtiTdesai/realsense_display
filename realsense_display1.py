import sys
import time
import numpy as np
import cv2

try:
    import pyrealsense2 as rs
except Exception as e:
    print("pyrealsense2 not found. Please install with: pip install pyrealsense2")
    sys.exit(1)

# --- Config RealSense pipeline ---
pipeline = rs.pipeline()
config = rs.config()
# 640x480@30 is a good balance for demos
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

profile = pipeline.start(config)

# Depth scale (to convert depth units to meters)
depth_sensor = profile.get_device().first_depth_sensor()
depth_scale = depth_sensor.get_depth_scale()  # meters per unit

# Align depth to color so pixels correspond
align = rs.align(rs.stream.color)

# Colorizer for a nice depth visualization
colorizer = rs.colorizer()
colorizer.set_option(rs.option.color_scheme, 2)  # 2 = black to white, or try 9 (classic jet)

# Which colors to detect (toggle with keys)
enable_red, enable_green, enable_blue = True, True, True
show_depth_window = True

# Pre‑defined HSV ranges for bright red/green/blue objects
# Note: lighting affects HSV; feel free to tweak lower/upper values.
RED1 = (np.array([0, 120, 70]),  np.array([10, 255, 255]))
RED2 = (np.array([170, 120, 70]), np.array([180, 255, 255]))
GREEN = (np.array([40,  70,  70]), np.array([85,  255, 255]))
BLUE  = (np.array([100, 120,  50]), np.array([140, 255, 255]))

# Min area to draw a box (ignore tiny noise)
MIN_AREA = 800

# Helper to compute a robust median depth in a small patch
def median_depth_meters(depth_frame, cx, cy, k=3):
    h, w = depth_frame.shape
    x0, x1 = max(0, cx - k), min(w, cx + k + 1)
    y0, y1 = max(0, cy - k), min(h, cy + k + 1)
    patch = depth_frame[y0:y1, x0:x1].flatten()
    patch = patch[patch > 0]
    if patch.size == 0:
        return None
    return np.median(patch) * depth_scale

print("\nControls: q=quit | 1/2/3 toggle R/G/B | d=toggle depth window\n")

try:
    while True:
        frames = pipeline.wait_for_frames()
        frames = align.process(frames)
        depth = frames.get_depth_frame()
        color = frames.get_color_frame()
        if not depth or not color:
            continue

        # Convert to numpy arrays
        depth_img = np.asanyarray(depth.get_data())
        color_img = np.asanyarray(color.get_data())

        # Depth visualization
        depth_color_frame = colorizer.colorize(depth)
        depth_vis = np.asanyarray(depth_color_frame.get_data())

        # Color detection
        hsv = cv2.cvtColor(color_img, cv2.COLOR_BGR2HSV)
        masks = []
        if enable_red:
            mask_r = cv2.inRange(hsv, RED1[0], RED1[1]) | cv2.inRange(hsv, RED2[0], RED2[1])
            masks.append((mask_r, (0, 0, 255), 'RED'))
        if enable_green:
            mask_g = cv2.inRange(hsv, GREEN[0], GREEN[1])
            masks.append((mask_g, (0, 255, 0), 'GREEN'))
        if enable_blue:
            mask_b = cv2.inRange(hsv, BLUE[0], BLUE[1])
            masks.append((mask_b, (255, 0, 0), 'BLUE'))

        annotated = color_img.copy()

        for mask, bgr, label in masks:
            # Smooth noisy mask
            kernel = np.ones((5, 5), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=1)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < MIN_AREA:
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                cx, cy = x + w // 2, y + h // 2
                dist_m = median_depth_meters(depth_img, cx, cy, k=3)
                dist_txt = f"{dist_m:.2f} m" if dist_m is not None else "N/A"

                cv2.rectangle(annotated, (x, y), (x + w, y + h), bgr, 2)
                cv2.circle(annotated, (cx, cy), 4, bgr, -1)
                cv2.putText(annotated, f"{label} | {dist_txt}", (x, max(0, y - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, bgr, 2, cv2.LINE_AA)

        # Show windows
        cv2.imshow("Drone Camera (RGB + boxes)", annotated)
        if show_depth_window:
            cv2.imshow("Depth (near→far)", depth_vis)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('1'):
            enable_red = not enable_red
        elif key == ord('2'):
            enable_green = not enable_green
        elif key == ord('3'):
            enable_blue = not enable_blue
        elif key == ord('d'):
            show_depth_window = not show_depth_window

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
"""
import sys
import numpy as np
import cv2

try:
    import pyrealsense2 as rs
except Exception:
    print("pyrealsense2 not found. Install with: pip install pyrealsense2")
    sys.exit(1)

try:
    from ultralytics import YOLO
except Exception:
    print("Ultralytics not found. Install with: pip install ultralytics")
    sys.exit(1)

# ---------- RealSense setup ----------
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
profile = pipeline.start(config)

# Align depth to color so pixels correspond
align = rs.align(rs.stream.color)

# For visualizing depth in a second window
colorizer = rs.colorizer()
colorizer.set_option(rs.option.color_scheme, 2)  # grayscale; try 9 for rainbow

# Convert depth units to meters
depth_sensor = profile.get_device().first_depth_sensor()
depth_scale = depth_sensor.get_depth_scale()

# ---------- YOLO model ----------
# 'yolov8n.pt' is the nano model (fast/light). Auto-downloads on first use.
model = YOLO('yolov8n.pt')

FONT = cv2.FONT_HERSHEY_SIMPLEX

# Robust median depth around a pixel (cx,cy)
def median_depth_meters(depth_frame: np.ndarray, cx: int, cy: int, k: int = 3):
    h, w = depth_frame.shape
    x0, x1 = max(0, cx - k), min(w, cx + k + 1)
    y0, y1 = max(0, cy - k), min(h, cy + k + 1)
    patch = depth_frame[y0:y1, x0:x1].flatten()
    patch = patch[patch > 0]
    if patch.size == 0:
        return None
    return float(np.median(patch) * depth_scale)

show_depth_window = True
print("
Controls: q=quit | d=toggle depth window
")

try:
    while True:
        frames = pipeline.wait_for_frames()
        frames = align.process(frames)
        depth = frames.get_depth_frame()
        color = frames.get_color_frame()
        if not depth or not color:
            continue

        depth_np = np.asanyarray(depth.get_data())
        bgr = np.asanyarray(color.get_data())
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Inference (conf=0.5 is a reasonable default for demos)
        results = model.predict(rgb, conf=0.5, verbose=False)
        annotated = bgr.copy()

        if results and len(results) > 0:
            r = results[0]
            boxes = r.boxes
            names = r.names  # class id -> label
            if boxes is not None:
                for box in boxes:
                    xyxy = box.xyxy.cpu().numpy().astype(int)[0]
                    x1, y1, x2, y2 = xyxy.tolist()
                    cls_id = int(box.cls.cpu().numpy()[0]) if box.cls is not None else -1
                    conf = float(box.conf.cpu().numpy()[0]) if box.conf is not None else 0.0
                    label = names.get(cls_id, str(cls_id))

                    # Center point for distance
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2
                    dist_m = median_depth_meters(depth_np, cx, cy, k=3)
                    dist_txt = f"{dist_m:.2f} m" if dist_m is not None else "N/A"

                    # Draw
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 255), 2)
                    txt = f"{label} {conf:.2f} | {dist_txt}"
                    cv2.putText(annotated, txt, (x1, max(0, y1 - 8)), FONT, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
                    cv2.circle(annotated, (cx, cy), 4, (0, 255, 255), -1)

        # Depth visualization
        depth_color_frame = colorizer.colorize(depth)
        depth_vis = np.asanyarray(depth_color_frame.get_data())

        # Show windows
        cv2.imshow("YOLO Objects (RGB + distance)", annotated)
        if show_depth_window:
            cv2.imshow("Depth (near→far)", depth_vis)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('d'):
            show_depth_window = not show_depth_window

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
"""