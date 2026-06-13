import os
import cv2
import json
import time
from datetime import datetime
from ultralytics import YOLO

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from super_resolution.sr_module import SuperResolutionModule

class CamouflageDetector:
    def __init__(self, weights_path='best.pt', use_sr=False, sr_scale=2, log_dir='logs'):
        self.weights_path = weights_path
        self.use_sr = use_sr
        self.log_dir = log_dir
        
        # Ensure log directory exists
        os.makedirs(self.log_dir, exist_ok=True)
        
        # Load YOLOv8 segmentation model
        print(f"Loading YOLOv8 model from {self.weights_path}...")
        try:
            self.model = YOLO(self.weights_path)
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Error loading model: {e}")
            self.model = None
            
        # Initialize Super Resolution Module
        self.sr_module = SuperResolutionModule(enable=self.use_sr, scale=sr_scale)

    def log_detection(self, target_id, confidence, location, source_name, frame_number):
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "target_id": target_id,
            "confidence": round(float(confidence), 4),
            "location": location, # [x1, y1, x2, y2]
            "source": source_name,
            "frame_number": frame_number
        }
        
        today = datetime.now().strftime("%Y-%m-%d")
        log_file = os.path.join(self.log_dir, f"detections_{today}.json")
        
        # Append to daily JSON log
        mode = 'a' if os.path.exists(log_file) else 'w'
        with open(log_file, mode) as f:
            if mode == 'w':
                f.write("[\n" + json.dumps(log_entry) + "\n]")
            else:
                # A bit hacky way to append to JSON array without loading the whole file
                # Not perfectly standard for concurrent writes but works for demonstration
                f.close()
                with open(log_file, 'r+') as f_append:
                    f_append.seek(0, os.SEEK_END)
                    pos = f_append.tell() - 2
                    f_append.seek(pos, os.SEEK_SET)
                    f_append.write(",\n" + json.dumps(log_entry) + "\n]")

    def process_frame(self, frame, source_name="stream", frame_number=0):
        if self.model is None:
            return frame, []
            
        # 1. Super Resolution Enhancement (Optional)
        if self.use_sr:
            t0 = time.time()
            frame = self.sr_module.enhance(frame)
            # print(f"SR Time: {(time.time() - t0)*1000:.1f}ms")
            
        # 2. YOLOv8 Inference with ByteTrack
        # persist=True ensures tracking IDs are maintained across frames
        results = self.model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False,
            device=0 # Adjust device if necessary
        )
        
        # 3. Process Results and Log Events
        detections = []
        annotated_frame = frame
        
        for r in results:
            annotated_frame = r.plot() # Draws boxes, masks, and IDs
            
            if r.boxes is not None and r.boxes.id is not None:
                boxes = r.boxes.xyxy.cpu().numpy()
                track_ids = r.boxes.id.int().cpu().tolist()
                confidences = r.boxes.conf.cpu().numpy()
                
                for box, track_id, conf in zip(boxes, track_ids, confidences):
                    loc = [round(float(x), 2) for x in box]
                    detections.append({
                        "id": track_id,
                        "confidence": conf,
                        "box": loc
                    })
                    
                    # Log to JSON
                    self.log_detection(
                        target_id=track_id,
                        confidence=conf,
                        location=loc,
                        source_name=source_name,
                        frame_number=frame_number
                    )
                    
        return annotated_frame, detections

    def process_video(self, video_path, output_path=None):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error opening video stream or file: {video_path}")
            return
            
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps    = int(cap.get(cv2.CAP_PROP_FPS))
        
        if self.use_sr:
            width *= self.sr_module.scale
            height *= self.sr_module.scale
            
        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
        frame_idx = 0
        source_name = os.path.basename(video_path)
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_idx += 1
            annotated_frame, _ = self.process_frame(frame, source_name=source_name, frame_number=frame_idx)
            
            if out:
                out.write(annotated_frame)
            else:
                cv2.imshow("Camouflage Detection", annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        cap.release()
        if out:
            out.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    # Example CLI Usage
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default='best.pt', help='model.pt path')
    parser.add_argument('--source', type=str, required=True, help='file/dir/URL/glob, 0 for webcam')
    parser.add_argument('--sr', action='store_true', help='Enable Real-ESRGAN super resolution')
    args = parser.parse_args()
    
    detector = CamouflageDetector(weights_path=args.weights, use_sr=args.sr)
    
    if args.source == '0' or args.source.startswith('rtsp'):
        detector.process_video(int(args.source) if args.source == '0' else args.source)
    else:
        # Assuming video file
        detector.process_video(args.source, output_path="output.mp4")
