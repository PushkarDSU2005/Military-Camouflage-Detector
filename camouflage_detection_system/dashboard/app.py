from flask import Flask, render_template, Response, request, jsonify
import cv2
import os
import sys
import threading
import psutil

# Add inference logic path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from inference.detector import CamouflageDetector

app = Flask(__name__)

# Global state
current_source = 0  # Default to webcam
use_sr = False
detector = CamouflageDetector(
    weights_path=os.path.join(os.path.dirname(os.path.dirname(__file__)), 'training', 'runs', 'camouflage_safe_train', 'weights', 'best.pt'),
    use_sr=use_sr,
    log_dir=os.path.join(os.path.dirname(os.path.dirname(__file__)), 'logs')
)

# Statistics
stats = {
    "fps": 0.0,
    "total_detections": 0,
    "cpu_usage": 0.0,
    "ram_usage": 0.0
}

def generate_frames():
    global current_source, stats
    
    cap = cv2.VideoCapture(current_source)
    if not cap.isOpened():
        print(f"Failed to open source: {current_source}")
        return
        
    import time
    prev_time = time.time()
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
            
        # Process frame
        annotated_frame, detections = detector.process_frame(frame, source_name=str(current_source))
        
        # Update Stats
        curr_time = time.time()
        stats["fps"] = round(1.0 / (curr_time - prev_time + 1e-6), 1)
        prev_time = curr_time
        stats["total_detections"] = len(detections)
        stats["cpu_usage"] = psutil.cpu_percent()
        stats["ram_usage"] = psutil.virtual_memory().percent
        
        # Encode
        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/stats')
def get_stats():
    return jsonify(stats)

@app.route('/api/set_source', methods=['POST'])
def set_source():
    global current_source
    data = request.json
    source = data.get('source', 0)
    
    # Handle RTSP strings, file paths, or camera indices
    if str(source).isdigit():
        current_source = int(source)
    else:
        current_source = source
        
    return jsonify({"status": "success", "source": current_source})

@app.route('/api/toggle_sr', methods=['POST'])
def toggle_sr():
    global use_sr, detector
    data = request.json
    use_sr = data.get('enable_sr', False)
    detector.use_sr = use_sr
    detector.sr_module.enable = use_sr
    return jsonify({"status": "success", "use_sr": use_sr})

if __name__ == '__main__':
    # Run the Flask app
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
