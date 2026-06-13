import os
from pathlib import Path
import glob

# Path to the merged dataset labels
labels_dir = Path(r"c:\Users\Pushkar\OneDrive\Documents\Military Camouflage Detector\camouflage_detection_system\dataset\labels")

def fix_labels():
    print("Checking and fixing labels for YOLOv8 Instance Segmentation...")
    fixed_count = 0
    total_files = 0
    
    # Check all splits
    for split in ['train', 'val', 'test']:
        split_dir = labels_dir / split
        if not split_dir.exists():
            continue
            
        for label_file in split_dir.glob("*.txt"):
            total_files += 1
            needs_fix = False
            new_lines = []
            
            with open(label_file, 'r') as f:
                lines = f.readlines()
                
            for line in lines:
                parts = line.strip().split()
                if len(parts) == 5:
                    # It's a bounding box: class_id, x_center, y_center, width, height
                    needs_fix = True
                    class_id = parts[0]
                    xc, yc, w, h = map(float, parts[1:])
                    
                    # Convert bbox to 4-point polygon (x1 y1 x2 y1 x2 y2 x1 y2)
                    x1 = xc - w / 2
                    y1 = yc - h / 2
                    x2 = xc + w / 2
                    y2 = yc + h / 2
                    
                    # Ensure coordinates are clamped between 0 and 1
                    x1, y1 = max(0.0, x1), max(0.0, y1)
                    x2, y2 = min(1.0, x2), min(1.0, y2)
                    
                    poly_line = f"{class_id} {x1:.6f} {y1:.6f} {x2:.6f} {y1:.6f} {x2:.6f} {y2:.6f} {x1:.6f} {y2:.6f}"
                    new_lines.append(poly_line)
                else:
                    # Already a polygon mask
                    new_lines.append(line.strip())
                    
            if needs_fix:
                with open(label_file, 'w') as f:
                    f.write("\n".join(new_lines) + "\n")
                fixed_count += 1
                
    print(f"Checked {total_files} label files.")
    print(f"Fixed {fixed_count} files that only contained bounding boxes instead of segmentation masks.")

if __name__ == "__main__":
    fix_labels()
