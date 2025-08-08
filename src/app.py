import cv2
from ultralytics import YOLO
from flask import Flask, Response, render_template, jsonify
import numpy as np

# --- Configuration ---
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

app = Flask(__name__, template_folder="../templates", static_folder="../static")

LINE_START = (FRAME_WIDTH // 2, 0)
LINE_END = (FRAME_WIDTH // 2, FRAME_HEIGHT)
tracked_objects = {}
object_count = 0

# Tracking stability parameters
MIN_CONFIDENCE = 0.3  # Minimum confidence threshold
TRACKING_BUFFER = 5   # Number of frames to keep tracking even if detection is lost
STABILITY_THRESHOLD = 0.4  # Minimum confidence for stable tracking

# --- Load YOLOv8 Model (CPU only) ---
yolo_model = YOLO("yolov8n.pt")  # Load YOLOv8s model

# --- Helper Functions ---
def prune_stale_tracks(current_frame_index, max_stale=10):
    stale_ids = [tid for tid, info in tracked_objects.items()
                 if current_frame_index - info.get("last_seen_frame", 0) > max_stale]
    for tid in stale_ids:
        del tracked_objects[tid]

def smooth_bounding_box(current_box, previous_box, alpha=0.7):
    """Apply exponential smoothing to bounding box coordinates"""
    if previous_box is None:
        return current_box
    
    smoothed_box = []
    for i in range(4):
        smoothed_value = alpha * current_box[i] + (1 - alpha) * previous_box[i]
        smoothed_box.append(int(smoothed_value))
    
    return smoothed_box

def process_detections(results, frame, current_frame_index):
    global object_count
    if results[0].boxes.id is None:
        return 0

    visible_count = 0
    boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
    ids = results[0].boxes.id.cpu().numpy().astype(int)
    confidences = results[0].boxes.conf.cpu().numpy()

    # Only process the first (highest confidence) detection
    if len(boxes) > 0:
        # Get the detection with highest confidence
        best_idx = np.argmax(confidences)
        box = boxes[best_idx]
        track_id = ids[best_idx]
        conf = confidences[best_idx]
        
        # Apply confidence filtering
        if conf < MIN_CONFIDENCE:
            return 0
        
        # Smooth the bounding box
        if track_id in tracked_objects and "previous_box" in tracked_objects[track_id]:
            box = smooth_bounding_box(box, tracked_objects[track_id]["previous_box"])
        
        x1, y1, x2, y2 = box
        center_x = (x1 + x2) // 2

        if track_id not in tracked_objects:
            tracked_objects[track_id] = {
                "positions": [],
                "crossed": False,
                "last_seen_frame": current_frame_index,
                "previous_box": None,
                "frames_lost": 0
            }
        else:
            tracked_objects[track_id]["last_seen_frame"] = current_frame_index
            tracked_objects[track_id]["frames_lost"] = 0  # Reset lost frame counter

        tracked_objects[track_id]["positions"].append(center_x)
        if len(tracked_objects[track_id]["positions"]) > 10:
            tracked_objects[track_id]["positions"] = tracked_objects[track_id]["positions"][-10:]

        if not tracked_objects[track_id]["crossed"] and len(tracked_objects[track_id]["positions"]) > 2:
            prev = tracked_objects[track_id]["positions"][-3]
            curr = center_x
            # Left to right crossing (increase count)
            if prev < LINE_START[0] and curr >= LINE_START[0]:
                object_count += 1
                tracked_objects[track_id]["crossed"] = True
                tracked_objects[track_id]["direction"] = "left_to_right"
            # Right to left crossing (decrease count)
            elif prev > LINE_START[0] and curr <= LINE_START[0]:
                object_count -= 1
                tracked_objects[track_id]["crossed"] = True
                tracked_objects[track_id]["direction"] = "right_to_left"

        # Reset crossing status when object moves away from line
        if tracked_objects[track_id]["crossed"] and abs(center_x - LINE_START[0]) > 100:
            tracked_objects[track_id]["crossed"] = False
            tracked_objects[track_id]["direction"] = None

        # Store previous box for smoothing
        tracked_objects[track_id]["previous_box"] = box.copy()
        
        # Determine color based on confidence and stability
        if conf > STABILITY_THRESHOLD:
            color = (0, 255, 0)  # Green for stable detection
        elif conf > MIN_CONFIDENCE:
            color = (0, 165, 255)  # Orange for lower confidence
        else:
            color = (0, 0, 255)  # Red for very low confidence
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"ID {track_id} {conf:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        visible_count = 1  # Only one object is being tracked

    return visible_count

# --- Frame Generator ---
def generate_frames():
    global object_count, tracked_objects
    
    # Try different camera indices
    camera_indices = [0, 1, 2]
    video_capture = None
    
    for idx in camera_indices:
        video_capture = cv2.VideoCapture(idx)
        if video_capture.isOpened():
            print(f"Successfully opened camera at index {idx}")
            break
        else:
            video_capture.release()
    
    if video_capture is None or not video_capture.isOpened():
        print("Error: Could not open any camera")
        # Create a simple test frame as fallback
        test_frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
        cv2.putText(test_frame, "Camera not available", (FRAME_WIDTH//2 - 150, FRAME_HEIGHT//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        ret, buffer = cv2.imencode(".jpg", test_frame)
        frame_bytes = buffer.tobytes()
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
        return
    
    # Set camera properties
    video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    video_capture.set(cv2.CAP_PROP_FPS, 30)
    video_capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    frame_count = 0
    consecutive_failures = 0
    
    while True:
        success, frame = video_capture.read()
        if not success:
            consecutive_failures += 1
            if consecutive_failures > 10:
                print("Too many consecutive frame read failures, restarting camera...")
                video_capture.release()
                video_capture = cv2.VideoCapture(0)
                if not video_capture.isOpened():
                    print("Failed to restart camera")
                    break
                consecutive_failures = 0
            continue
        
        consecutive_failures = 0  # Reset failure counter on success

        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
        frame_count += 1

        results = yolo_model.track(
            frame,
            persist=True,
            conf=MIN_CONFIDENCE,  # Use our minimum confidence threshold
            imgsz=640,
            verbose=False,
            classes=[i for i in range(80) if i != 0],  # Detect everything except persons (class 0)
            iou=0.5  # Increase IOU threshold for more stable tracking
        )

        cv2.line(frame, LINE_START, LINE_END, (0, 255, 0), 2)
        visible_count = process_detections(results, frame, frame_count)
        prune_stale_tracks(frame_count, max_stale=10)

        # Draw Count and Direction Info
        cv2.putText(frame, f"Count: {object_count}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        cv2.putText(frame, f"Tracking: {visible_count} object", (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "Left->Right: +1, Right->Left: -1", (20, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

        ret, buffer = cv2.imencode(".jpg", frame)
        frame_bytes = buffer.tobytes()
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
    
    # Cleanup
    if video_capture is not None:
        video_capture.release()

# --- Flask Routes ---
@app.route("/")
def index():
    return render_template("index.html", count=object_count)

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/reset", methods=["POST"])
def reset_count():
    global object_count
    object_count = 0
    tracked_objects.clear()
    return jsonify(success=True)

@app.route("/get_count")
def get_count():
    return jsonify(count=object_count)

@app.route("/debug")
def debug_info():
    return jsonify({
        "object_count": object_count,
        "tracked_ids": list(tracked_objects.keys())
    })

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
