import os
from ultralytics import YOLO

def export_models(weights_path='best.pt'):
    if not os.path.exists(weights_path):
        print(f"Error: Weights not found at {weights_path}. Please train the model first.")
        return

    print(f"Loading YOLOv8 model from {weights_path}...")
    model = YOLO(weights_path)
    
    print("\n--- Exporting to ONNX (FP16) ---")
    # Exporting to ONNX is widely supported. FP16 reduces size and increases speed.
    onnx_path = model.export(format='onnx', half=True, simplify=True)
    print(f"ONNX export saved to: {onnx_path}")
    
    print("\n--- Exporting to TensorRT (FP16) ---")
    # TensorRT is optimal for NVIDIA GPUs (Jetson, RTX, etc.)
    # Note: TensorRT export requires `tensorrt` python package installed and an NVIDIA GPU present.
    try:
        engine_path = model.export(format='engine', half=True, workspace=4, dynamic=False)
        print(f"TensorRT Engine export saved to: {engine_path}")
    except Exception as e:
        print(f"TensorRT export failed (this is normal if TensorRT is not installed or no GPU is available): {e}")
        
    print("\nModel optimization complete!")
    print("For deployment, you can load the ONNX or Engine file exactly like the PyTorch (.pt) file:")
    print("model = YOLO('best.engine')")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default=r'c:\Users\Pushkar\OneDrive\Documents\Military Camouflage Detector\camouflage_detection_system\training\runs\camouflage_yolov8m_seg\weights\best.pt')
    args = parser.parse_args()
    
    export_models(args.weights)
