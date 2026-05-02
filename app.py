from modules.lane_detection import process_frame
from flask import Flask, render_template, Response, jsonify
import cv2
import supervision as sv
from ultralytics import YOLO
import time

app = Flask(__name__)

# Load model
model = YOLO("models/best.pt")

# Annotators
box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()

# Global variables
detection_count = 0
lane_count = 0
fps = 0


def generate_frames():
    global detection_count, lane_count, fps

    cap = cv2.VideoCapture(0) 
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 🔹 FPS calculation
        current_time = time.time()
        fps = 1 / (current_time - start_time)
        start_time = current_time

        # 🔹 STEP 1: Lane Detection
        frame = process_frame(frame)

        # 👉 TEMP LOGIC (you improve later)
        lane_count = 2   # replace later with real logic

        # 🔹 STEP 2: Pothole Detection
        results = model(frame)[0]
        detections = sv.Detections.from_ultralytics(results)

        detection_count = len(detections.xyxy)

        labels = [f"pothole {conf:.2f}" for conf in detections.confidence]

        frame = box_annotator.annotate(scene=frame, detections=detections)
        frame = label_annotator.annotate(scene=frame, detections=detections, labels=labels)

        # 🔹 Encode frame
        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


# ✅ IMPORTANT ROUTE (YOUR FRONTEND NEEDS THIS)
@app.route('/stats')
def stats():
    return jsonify({
        "lanes": lane_count,
        "potholes": detection_count,
        "fps": round(fps, 2)
    })


if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5001)