import argparse
import sys
from ultralytics import YOLO

# ---------------------------------------------------------
# Camouflage Detection System - Inference Script
# ---------------------------------------------------------
# EXAMPLES TO RUN (Inside the activated .venv):
# 
# 1. Image Prediction:
#    ..\.venv\Scripts\python.exe inference.py --source "test.jpg"
#
# 2. Video Prediction:
#    ..\.venv\Scripts\python.exe inference.py --source "drone_footage.mp4"
#
# 3. Webcam Prediction (use 0 for default laptop camera):
#    ..\.venv\Scripts\python.exe inference.py --source "0"
#
# 4. RTSP Stream Prediction:
#    ..\.venv\Scripts\python.exe inference.py --source "rtsp://username:password@192.168.1.100:554/stream"
# ---------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Camouflage Detection Inference")
    parser.add_argument("--weights", type=str, default=r"..\training\runs\camouflage_safe_train\weights\best.pt", help="Path to trained weights")
    parser.add_argument("--source", type=str, required=True, help="Path to image, video, '0' for webcam, or RTSP url")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--save", action="store_true", default=True, help="Save results")
    parser.add_argument("--show", action="store_true", default=True, help="Show video stream in window")
    
    args = parser.parse_args()
    
    try:
        print(f"[*] Loading model from {args.weights}")
        model = YOLO(args.weights)
        
        print(f"[*] Starting inference on source: {args.source}")
        
        # Run inference
        results = model.predict(
            source=args.source,
            conf=args.conf,
            save=args.save,
            show=args.show,
            stream=True # Use stream=True to handle long videos, RTSP, and Webcams memory-efficiently
        )
        
        # We need to iterate the generator for stream=True to actually run
        for r in results:
            pass
            
        print("\n[*] Inference completed successfully.")
        
    except Exception as e:
        print(f"\n[!] Inference Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
