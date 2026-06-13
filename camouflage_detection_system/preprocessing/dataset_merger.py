import os
import shutil
import hashlib
import cv2
import random
import yaml
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict

# Setup paths
BASE_DIR = Path(r"c:\Users\Pushkar\OneDrive\Documents\Military Camouflage Detector")
PROJECT_DIR = BASE_DIR / "camouflage_detection_system"
DATASET_DIR = PROJECT_DIR / "dataset"

SOURCE_DATASETS = [
    BASE_DIR / "Military camouflage dataset 1",
    BASE_DIR / "Military camouflage dataset 2",
    BASE_DIR / "Military camouflage dataset 3",
    BASE_DIR / "Drone surveillance dataset"
]

# Create unified pool directory
UNIFIED_POOL_DIR = PROJECT_DIR / "preprocessing" / "unified_pool"
UNIFIED_IMAGES = UNIFIED_POOL_DIR / "images"
UNIFIED_LABELS = UNIFIED_POOL_DIR / "labels"

def setup_directories():
    print("Setting up directory structure...")
    dirs_to_create = [
        DATASET_DIR / "images" / "train", DATASET_DIR / "images" / "val", DATASET_DIR / "images" / "test",
        DATASET_DIR / "labels" / "train", DATASET_DIR / "labels" / "val", DATASET_DIR / "labels" / "test",
        UNIFIED_IMAGES, UNIFIED_LABELS
    ]
    for d in dirs_to_create:
        d.mkdir(parents=True, exist_ok=True)

def compute_hash(filepath):
    hasher = hashlib.md5()
    with open(filepath, 'rb') as f:
        buf = f.read()
        hasher.update(buf)
    return hasher.hexdigest()

def merge_and_verify():
    print("Starting dataset merging and verification...")
    seen_hashes = set()
    corrupted_count = 0
    duplicate_count = 0
    missing_label_count = 0
    valid_count = 0

    for source_dir in SOURCE_DATASETS:
        if not source_dir.exists():
            print(f"Warning: Source dataset {source_dir} not found.")
            continue
            
        print(f"Processing {source_dir.name}...")
        
        # Datasets have train/valid/test splits inside them
        for split in ['train', 'valid', 'test']:
            split_dir = source_dir / split
            img_dir = split_dir / "images"
            lbl_dir = split_dir / "labels"
            
            if not img_dir.exists() or not lbl_dir.exists():
                continue
                
            for img_path in tqdm(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))):
                lbl_path = lbl_dir / (img_path.stem + ".txt")
                
                if not lbl_path.exists():
                    missing_label_count += 1
                    continue
                
                # Check for empty label file
                if lbl_path.stat().st_size == 0:
                    missing_label_count += 1
                    continue
                    
                # Check for corruption
                img = cv2.imread(str(img_path))
                if img is None:
                    corrupted_count += 1
                    continue
                    
                # Check for duplicates
                img_hash = compute_hash(img_path)
                if img_hash in seen_hashes:
                    duplicate_count += 1
                    continue
                seen_hashes.add(img_hash)
                
                # Normalize label (set class to 0)
                valid_label = False
                normalized_lines = []
                with open(lbl_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5: # class x y w h [mask...]
                            parts[0] = '0' # force class 0
                            normalized_lines.append(" ".join(parts))
                            valid_label = True
                
                if not valid_label:
                    missing_label_count += 1
                    continue
                    
                # Copy image and write normalized label
                target_img_name = f"{source_dir.name.replace(' ', '_')}_{img_path.name}"
                target_lbl_name = f"{source_dir.name.replace(' ', '_')}_{lbl_path.name}"
                
                shutil.copy(img_path, UNIFIED_IMAGES / target_img_name)
                with open(UNIFIED_LABELS / target_lbl_name, 'w') as f:
                    f.write("\n".join(normalized_lines) + "\n")
                    
                valid_count += 1

    print("\n--- Merging Statistics ---")
    print(f"Valid images: {valid_count}")
    print(f"Corrupted images: {corrupted_count}")
    print(f"Duplicates removed: {duplicate_count}")
    print(f"Missing/Invalid labels: {missing_label_count}")
    
    return valid_count

def perform_split():
    print("\nPerforming 70/20/10 split...")
    images = list(UNIFIED_IMAGES.glob("*.*"))
    random.seed(42)
    random.shuffle(images)
    
    total = len(images)
    train_end = int(total * 0.7)
    val_end = int(total * 0.9)
    
    train_imgs = images[:train_end]
    val_imgs = images[train_end:val_end]
    test_imgs = images[val_end:]
    
    splits = [
        ('train', train_imgs),
        ('val', val_imgs),
        ('test', test_imgs)
    ]
    
    for split_name, img_list in splits:
        print(f"Copying {len(img_list)} images to {split_name} split...")
        for img_path in tqdm(img_list):
            lbl_path = UNIFIED_LABELS / (img_path.stem + ".txt")
            
            shutil.copy(img_path, DATASET_DIR / "images" / split_name / img_path.name)
            shutil.copy(lbl_path, DATASET_DIR / "labels" / split_name / lbl_path.name)

def generate_yaml():
    yaml_path = DATASET_DIR / "data.yaml"
    data = {
        'path': str(DATASET_DIR.absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'nc': 1,
        'names': ['camouflage_target']
    }
    with open(yaml_path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False)
    print(f"\nGenerated {yaml_path}")

def generate_statistics():
    print("\nGenerating final statistics...")
    stats = {}
    for split in ['train', 'val', 'test']:
        img_count = len(list((DATASET_DIR / "images" / split).glob("*.*")))
        stats[split] = img_count
    
    print("\n--- Dataset Split Statistics ---")
    for split, count in stats.items():
        print(f"{split.capitalize()}: {count} images ({count/sum(stats.values())*100:.1f}%)")

if __name__ == "__main__":
    setup_directories()
    valid_count = merge_and_verify()
    if valid_count > 0:
        perform_split()
        generate_yaml()
        generate_statistics()
        print("\nDataset preparation complete!")
    else:
        print("\nNo valid images found. Please check source paths.")
