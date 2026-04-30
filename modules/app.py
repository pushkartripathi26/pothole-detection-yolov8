from flask import Flask, render_template, Response, jsonify
import cv2
import supervision as sv
from ultralytics import YOLO
import time

#Flask App Initialization
app = Flask(__name__)

#Pothole configuraion constants
PH_MODEL_PATH = "models/best.pt"
PH_DISPLAY_CONFIG = {
    'window_title' : "Pothole and Lane Detection",
    'window_size' : (1280, 720),
    'color_scheme' : "PH_DARK_BLUE",
    'fps_display' : True
}

#GLobal variable to store detection count
detection_count = 0

class PotholeVisualizer:

    def __init__(self):
        self.model = YOLO(PH_MODEL_PATH)
        self.box_annotator = sv.BoxAnnotator(
            thickness=2,
            color=sv.Color.from_hex("#0055FF")
        )
        self.label_annotator = sv.LabelAnnotator(
            text_scale=0.7,
            text_thickness=1,
            text_color=sv.Color.WHITE,
            text_padding=10
        )

    def process_frame(self, frame):
        """Standard Processing Pipeline"""
        global detection_count
        results = self.model(frame, conf=0.4)[0]
        detections = sv.Detections.from_ultralytics(results)

        #Update detection count
        detection_count = len(detections.xyxy) #count the number of detections in the curremt

        #Apply Pothole Visualization Standards
        annotated_frame = self.box_annotator.annotate(
            scene=frame,
            detections=detections
        )
        annotated_frame = self.label_annotator.annotate(
            scene=annotated_frame,
            detections=detections
        )

        return annotated_frame

def generate_frames():
    visualizer = PotholeVisualizer()
    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

    if not cap.isOpened():
        cap = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        output_frame = visualizer.process_frame(frame)
        _, buffer = cv2.imencode('.jpg', output_frame)
        frame_bytes = buffer.tobytes()

        yield(b'--frame\r\n'
              b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/detection_count')
def get_detection_count():
    return jsonify({'detections': detection_count})

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5001)

