import os
from ultralytics import YOLO

def main():
    # Path to the best trained weights (to be updated after training)
    # Using a placeholder path here that the user will update
    weights_path = r"c:\Users\Pushkar\OneDrive\Documents\Military Camouflage Detector\camouflage_detection_system\training\runs\camouflage_yolov8m_seg\weights\best.pt"
    dataset_yaml = r"c:\Users\Pushkar\OneDrive\Documents\Military Camouflage Detector\camouflage_detection_system\dataset\data.yaml"
    
    if not os.path.exists(weights_path):
        print(f"Warning: Model weights not found at {weights_path}")
        print("Please train the model first or update the path.")
        return

    print("Loading model...")
    model = YOLO(weights_path)

    print("Starting evaluation on the test set...")
    # Validate on the test split
    metrics = model.val(
        data=dataset_yaml,
        split='test',
        plots=True,   # Generates confusion matrices, PR curves, etc.
        save_json=True
    )
    
    print("\n--- Evaluation Results ---")
    # Ultralytics val metrics object contains box and seg metrics
    
    # Bounding Box Metrics
    print("\nBounding Box Metrics:")
    print(f"Box mAP@50-95: {metrics.box.map:.4f}")
    print(f"Box mAP@50:    {metrics.box.map50:.4f}")
    
    # Segmentation Mask Metrics
    if hasattr(metrics, 'seg'):
        print("\nSegmentation Mask Metrics:")
        print(f"Mask mAP@50-95: {metrics.seg.map:.4f}")
        print(f"Mask mAP@50:    {metrics.seg.map50:.4f}")
        # Precision, Recall are accessible
        print(f"Precision:      {metrics.seg.p[0]:.4f}")
        print(f"Recall:         {metrics.seg.r[0]:.4f}")
        
        # F1 Score is Harmonic Mean of Precision and Recall
        p = metrics.seg.p[0]
        r = metrics.seg.r[0]
        f1 = 2 * (p * r) / (p + r + 1e-6)
        print(f"F1 Score:       {f1:.4f}")
    else:
        print("Segmentation metrics not available (ensure the model is YOLOv8-seg).")
        
    print("\nEvaluation complete. Check the 'runs/val' directory for confusion matrices and charts.")

if __name__ == '__main__':
    main()
