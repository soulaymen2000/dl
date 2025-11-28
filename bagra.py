import cv2
from ultralytics import YOLO
import os
from collections import deque


# -------------------------------------------------------------
# Detection Buffer to stabilize detection across frames
# -------------------------------------------------------------
class DetectionBuffer:
    def __init__(self, buffer_size=15, min_consistent_frames=10):
        self.buffer_size = buffer_size
        self.min_consistent_frames = min_consistent_frames
        self.detections = deque(maxlen=buffer_size)

    def add_frame_detections(self, detections):
        self.detections.append(detections)

    def is_detection_consistent(self):
        if len(self.detections) < self.min_consistent_frames:
            return False
        recent = sum(1 for det in self.detections if len(det) > 0)
        return recent >= self.min_consistent_frames


# -------------------------------------------------------------
# Process Video (local video file)
# -------------------------------------------------------------
def process_video(video_path, model, conf_threshold=0.60):
    if not os.path.exists(video_path):
        print(f"❌ Error: Video '{video_path}' not found.")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Error: Cannot open video.")
        return

    # Video properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    min_mounting_frames = int(fps * 2)   # Must detect mounting for 3 seconds

    # Output video
    out = cv2.VideoWriter(
        'output_filtered_detection.mp4',
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps, (frame_width, frame_height)
    )

    detection_buffer = DetectionBuffer()
    mounting_streak = 0
    class_names = model.names  # e.g. {0: "normal", 1: "mounting"}

    print("🚀 Processing video...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # YOLO detection
        results = model(frame)
        current_frame_detections = []

        for result in results:
            for box in result.boxes:
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                name = class_names[cls]

                if conf >= conf_threshold:
                    current_frame_detections.append({
                        "box": box.xyxy[0].cpu().numpy(),
                        "conf": conf,
                        "class": name
                    })

        # Mounting logic
        has_mounting = any(det["class"] == "mounting" for det in current_frame_detections)
        if has_mounting:
            mounting_streak += 1
        else:
            mounting_streak = 0

        detection_buffer.add_frame_detections(current_frame_detections)

        # Draw detections if consistent
        if detection_buffer.is_detection_consistent():
            for det in current_frame_detections:
                x1, y1, x2, y2 = map(int, det["box"])
                name = det["class"]
                conf = det["conf"]

                # Show normal always
                if name == "normal":
                    color = (0, 255, 0)  # green
                    show = True

                # Show mounting only if 3 seconds continuous
                elif name == "mounting" and mounting_streak >= min_mounting_frames:
                    color = (0, 0, 255)  # red
                    show = True

                else:
                    show = False

                if show:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"{name}: {conf:.2f}",
                                (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, color, 2)

        # UI Info
        cv2.putText(frame, f"Conf: {conf_threshold:.2f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2)

        # Show frame
        cv2.imshow("Cow Behavior Detection", frame)
        out.write(frame)

        # Keyboard controls
        key = cv2.waitKey(1)
        if key == ord('q'):
            break
        elif key == ord('+'):
            conf_threshold = min(conf_threshold + 0.05, 1.0)
        elif key == ord('-'):
            conf_threshold = max(conf_threshold - 0.05, 0.0)

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("✅ Done! Output saved: output_filtered_detection.mp4")


# -------------------------------------------------------------
# MAIN
# -------------------------------------------------------------
if __name__ == "__main__":
    try:
        model = YOLO("best.pt")     # Load your trained model
        print("Model classes:", model.names)

        # Change this to any video you want:
        process_video("WhatsApp Video 2025-11-24 at 13.15.15_cd09fbfd.mp4", model)

    except Exception as e:
        print("🔥 ERROR:", e)
