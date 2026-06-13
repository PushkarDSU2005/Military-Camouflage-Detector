import os
import sys
import time
import threading
import psutil
from pathlib import Path
from ultralytics import YOLO
import torch

# ---------------------------------------------------------
# Camouflage Detection System - Safe Training Script
# Optimized for NVIDIA RTX 2050 (4GB VRAM)
# ---------------------------------------------------------

# Paths
DATASET_YAML = r"c:\Users\Pushkar\OneDrive\Documents\Military Camouflage Detector\camouflage_detection_system\dataset\data.yaml"
PROJECT_DIR = r"c:\Users\Pushkar\OneDrive\Documents\Military Camouflage Detector\camouflage_detection_system\training\runs"
LOGS_DIR = r"c:\Users\Pushkar\OneDrive\Documents\Military Camouflage Detector\camouflage_detection_system\training\logs"

os.makedirs(PROJECT_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

# Training Settings for 4GB VRAM
TRAIN_KWARGS = {
    "data": DATASET_YAML,
    "project": PROJECT_DIR,
    "name": "camouflage_safe_train",
    "epochs": 50,
    "imgsz": 640,
    "batch": 2,
    "workers": 2,
    "cache": False,
    "device": 0,
    "amp": True,
    "optimizer": "AdamW",
    "lr0": 0.001,
    "weight_decay": 0.0005,
    "cos_lr": True,
    "patience": 20,
    "save": True,
    "plots": True,
    "resume": True,
    "save_period": 5,
    "exist_ok": True,
}

MODELS = ["yolov8m-seg.pt", "yolov8s-seg.pt", "yolov8n-seg.pt"]

def get_vram_usage():
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated(0) / (1024**3)
    return 0.0

def memory_watchdog(stop_event):
    """Background thread to monitor GPU VRAM, RAM, and GPU Usage."""
    with open(os.path.join(LOGS_DIR, "memory.log"), "a") as mem_log, \
         open(os.path.join(LOGS_DIR, "gpu.log"), "a") as gpu_log:
        while not stop_event.is_set():
            ram_percent = psutil.virtual_memory().percent
            vram_gb = get_vram_usage()
            
            # Simple timestamp
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            mem_log.write(f"[{ts}] RAM: {ram_percent}% | VRAM: {vram_gb:.2f}GB\n")
            mem_log.flush()
            
            gpu_log.write(f"[{ts}] GPU VRAM in use: {vram_gb:.2f}GB\n")
            gpu_log.flush()
            
            time.sleep(10)

def main():
    print("="*60)
    print("INITIALIZING MEMORY-SAFE TRAINING PIPELINE")
    print("="*60)
    
    # Pre-train CUDA verification
    if not torch.cuda.is_available():
        print("\n[!] CRITICAL ERROR: CUDA IS UNAVAILABLE!")
        print("You currently have the CPU-only version of PyTorch installed.")
        print("Training on the RTX 2050 GPU requires the PyTorch CUDA build.")
        print("\n[!] EXACT FIX - RUN THIS IN YOUR TERMINAL:")
        print("..\\..\\.venv\\Scripts\\python.exe -m pip uninstall -y torch torchvision torchaudio")
        print("..\\..\\.venv\\Scripts\\python.exe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
        print("\nDO NOT START TRAINING UNTIL THIS IS INSTALLED.")
        sys.exit(1)
        
    stop_event = threading.Event()
    watchdog_thread = threading.Thread(target=memory_watchdog, args=(stop_event,), daemon=True)
    watchdog_thread.start()
    
    # Checkpoint recovery
    checkpoint_path = Path(PROJECT_DIR) / "camouflage_safe_train" / "weights" / "last.pt"
    
    model_idx = 0
    weights_to_use = MODELS[model_idx]
    
    if checkpoint_path.exists():
        print(f"[*] Found existing checkpoint: {checkpoint_path}. Attempting to resume...")
        weights_to_use = str(checkpoint_path)
    
    success = False
    
    while model_idx < len(MODELS) and not success:
        try:
            print(f"[*] Initializing model with weights: {weights_to_use}")
            
            # Clear cache to prevent memory leaks across loops
            torch.cuda.empty_cache()
            
            model = YOLO(weights_to_use)
            
            print(f"[*] Starting training with {weights_to_use} (imgsz=640, batch=2)...")
            
            results = model.train(**TRAIN_KWARGS)
            
            success = True
            
            print("="*60)
            print("TRAINING COMPLETED SUCCESSFULLY")
            print("="*60)
            
            # Extract metrics from results object safely
            # Ultralytics results return a DetMetrics or similar object depending on task
            # For segmentation, it usually has box and seg properties
            try:
                metrics = results.results_dict
                map50 = metrics.get('metrics/mAP50(B)', 0.0)
                map50_95 = metrics.get('metrics/mAP50-95(B)', 0.0)
                precision = metrics.get('metrics/precision(B)', 0.0)
                recall = metrics.get('metrics/recall(B)', 0.0)
                f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                
                print(f"Best Model Path: {results.save_dir}/weights/best.pt")
                print(f"mAP50:     {map50:.4f}")
                print(f"mAP50-95:  {map50_95:.4f}")
                print(f"Precision: {precision:.4f}")
                print(f"Recall:    {recall:.4f}")
                print(f"F1 Score:  {f1:.4f}")
                print(f"Confusion Matrix and Training Curves are saved in {results.save_dir}")
            except Exception as e:
                print(f"Could not parse final metrics from results object. Saved to {results.save_dir}")
                
        except RuntimeError as e:
            err_msg = str(e).lower()
            if "out of memory" in err_msg or "vram" in err_msg or "allocate" in err_msg:
                print(f"\n[!] VRAM OOM Error detected with {weights_to_use} at batch size {TRAIN_KWARGS['batch']}: {e}")
                
                if TRAIN_KWARGS["batch"] > 1:
                    TRAIN_KWARGS["batch"] = int(TRAIN_KWARGS["batch"] / 2)
                    print(f"[*] Fallback activated! Reducing batch size to: {TRAIN_KWARGS['batch']}")
                    time.sleep(3) # allow vram to clear
                elif model_idx + 1 < len(MODELS):
                    model_idx += 1
                    weights_to_use = MODELS[model_idx]
                    TRAIN_KWARGS["batch"] = 2 # Reset batch size for new model
                    print(f"[*] Fallback activated! Switching to smaller model: {weights_to_use}")
                    time.sleep(3) # allow vram to clear
                else:
                    print("[X] All fallback models failed. VRAM is insufficient even for YOLOv8n.")
                    break
            else:
                print(f"\n[!] Non-VRAM RuntimeError: {e}")
                break
        except Exception as e:
            print(f"\n[!] Unexpected Error: {e}")
            break
            
    stop_event.set()
    watchdog_thread.join(timeout=2)
    
if __name__ == '__main__':
    main()
