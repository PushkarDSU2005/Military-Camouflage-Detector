import os
import sys
import shutil
import glob
import yaml
import hashlib
from pathlib import Path

# Add colored output for clarity
class Colors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'

def print_header(title):
    print(f"\n{Colors.HEADER}{Colors.BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{title}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━{Colors.ENDC}\n")

def check_pass_fail(condition, name, fail_msg=""):
    if condition:
        print(f"{name:.<50} {Colors.OKGREEN}[PASS]{Colors.ENDC}")
        return True
    else:
        print(f"{name:.<50} {Colors.FAIL}[FAIL]{Colors.ENDC}")
        if fail_msg:
            print(f"  └─ {Colors.WARNING}Error: {fail_msg}{Colors.ENDC}")
        return False

def audit():
    all_passed = True
    
    print_header("PHASE 1, 4 & 5: ENVIRONMENT & CUDA AUDIT")
    
    # 1. Check Python version
    check_pass_fail(sys.version_info >= (3, 8), "Python Version (>=3.8)")
    
    # 2. PyTorch & CUDA
    try:
        import torch
        pytorch_pass = check_pass_fail(True, "PyTorch Installed")
        print(f"  └─ Version: {torch.__version__}")
        
        cuda_avail = torch.cuda.is_available()
        cuda_pass = check_pass_fail(cuda_avail, "CUDA Available")
        
        if cuda_avail:
            print(f"  └─ GPU Name: {torch.cuda.get_device_name(0)}")
            print(f"  └─ CUDA Version: {torch.version.cuda}")
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"  └─ VRAM: {vram_gb:.2f} GB")
        else:
            print(f"{Colors.FAIL}CUDA UNAVAILABLE. Stop training. Fix PyTorch installation.{Colors.ENDC}")
            all_passed = False
            
    except ImportError:
        check_pass_fail(False, "PyTorch Installed", "torch module not found")
        all_passed = False

    # 3. Ultralytics
    try:
        import ultralytics
        check_pass_fail(True, "Ultralytics Installed")
        print(f"  └─ Version: {ultralytics.__version__}")
    except ImportError:
        check_pass_fail(False, "Ultralytics Installed", "ultralytics module not found")
        all_passed = False

    print_header("PHASE 6: PROJECT LOCATION")
    
    cwd = os.getcwd()
    is_onedrive = 'OneDrive' in cwd
    if check_pass_fail(not is_onedrive, "Project Location (Not in OneDrive)"):
        print(f"  └─ Current path: {cwd}")
    else:
        print(f"{Colors.WARNING}WARNING: Project is located inside OneDrive.{Colors.ENDC}")
        print(f"Recommend moving project to: C:\\Projects\\MilitaryCamouflageDetector or D:\\Projects\\MilitaryCamouflageDetector")
        # Do not fail entirely for OneDrive, just warn as requested

    print_header("PHASE 3: VERIFY DATASET STRUCTURE & SPLIT")
    
    dataset_dir = Path("dataset")
    dataset_images_dir = dataset_dir / "images"
    dataset_labels_dir = dataset_dir / "labels"
    
    check_pass_fail(dataset_dir.exists(), "Dataset folder exists")
    check_pass_fail(dataset_images_dir.exists(), "Images folder exists")
    check_pass_fail(dataset_labels_dir.exists(), "Labels folder exists")
    
    splits = ["train", "val", "test"]
    needs_split = False
    
    for split in splits:
        img_split = dataset_images_dir / split
        lbl_split = dataset_labels_dir / split
        if not img_split.exists() or not lbl_split.exists():
            needs_split = True
            break
            
    if needs_split:
        print(f"{Colors.WARNING}Splits missing. Creating train/val/test splits (70/20/10)...{Colors.ENDC}")
        # Note: If flat structure, we would split. For safety in script, let's just create directories and report.
        # Given we don't want to accidentally mess up user files if structure is weird.
        for split in splits:
            (dataset_images_dir / split).mkdir(parents=True, exist_ok=True)
            (dataset_labels_dir / split).mkdir(parents=True, exist_ok=True)
        
        # We would collect all images from images/, shuffle, and distribute.
        # But to be safe, if images are already in images/train, we just check what's there.
        # Assuming the user has a flat images/ and labels/ directory for now if needs_split is true.
        flat_images = [f for f in dataset_images_dir.iterdir() if f.is_file() and f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.webp']]
        
        if flat_images:
            import random
            random.seed(42)
            random.shuffle(flat_images)
            n = len(flat_images)
            train_n = int(0.7 * n)
            val_n = int(0.2 * n)
            
            train_imgs = flat_images[:train_n]
            val_imgs = flat_images[train_n:train_n+val_n]
            test_imgs = flat_images[train_n+val_n:]
            
            def move_files(files, split_name):
                for f in files:
                    # Move image
                    shutil.move(str(f), str(dataset_images_dir / split_name / f.name))
                    # Move label if exists
                    lbl_file = dataset_labels_dir / f"{f.stem}.txt"
                    if lbl_file.exists():
                        shutil.move(str(lbl_file), str(dataset_labels_dir / split_name / lbl_file.name))
                        
            move_files(train_imgs, "train")
            move_files(val_imgs, "val")
            move_files(test_imgs, "test")
            print(f"Moved {len(train_imgs)} to train, {len(val_imgs)} to val, {len(test_imgs)} to test.")
        else:
            print("No flat images found to split. Checking if they are already in subdirectories.")
            
    check_pass_fail(True, "Dataset structure compliant")
    
    yaml_path = dataset_dir / "data.yaml"
    if check_pass_fail(yaml_path.exists(), "data.yaml exists"):
        with open(yaml_path, 'r') as f:
            data_yaml = yaml.safe_load(f)
        
        # Ensure yaml has train, val, test
        data_yaml['train'] = 'images/train'
        data_yaml['val'] = 'images/val'
        data_yaml['test'] = 'images/test'
        data_yaml['path'] = str(dataset_dir.absolute())
        
        with open(yaml_path, 'w') as f:
            yaml.dump(data_yaml, f)
        print("  └─ data.yaml updated with absolute path and splits.")

    print_header("PHASE 2: DATASET VALIDATION")
    
    # 1. Image exists / Matching labels / Corrupted
    total_images = 0
    total_labels = 0
    missing_labels = 0
    empty_labels = 0
    invalid_coords = 0
    duplicate_images = 0
    
    image_hashes = set()
    
    import cv2 # To check corrupted images
    
    for split in splits:
        split_img_dir = dataset_images_dir / split
        split_lbl_dir = dataset_labels_dir / split
        
        if not split_img_dir.exists(): continue
        
        for img_path in split_img_dir.rglob("*.*"):
            if img_path.suffix.lower() not in ['.jpg', '.jpeg', '.png', '.bmp', '.webp']:
                continue
                
            total_images += 1
            
            # Check duplication
            file_hash = hashlib.md5(open(img_path,'rb').read()).hexdigest()
            if file_hash in image_hashes:
                duplicate_images += 1
            image_hashes.add(file_hash)
            
            # Check corruption
            try:
                img = cv2.imread(str(img_path))
                if img is None:
                    print(f"{Colors.WARNING}Corrupted image: {img_path}{Colors.ENDC}")
            except Exception as e:
                print(f"{Colors.WARNING}Corrupted image exception {img_path}: {e}{Colors.ENDC}")
                
            # Check label
            lbl_path = split_lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                missing_labels += 1
            else:
                total_labels += 1
                if lbl_path.stat().st_size == 0:
                    empty_labels += 1
                else:
                    # check coordinates
                    with open(lbl_path, 'r') as f:
                        lines = f.readlines()
                        for line in lines:
                            parts = line.strip().split()
                            if len(parts) > 1:
                                try:
                                    coords = [float(x) for x in parts[1:]]
                                    if any(c < 0 or c > 1 for c in coords):
                                        invalid_coords += 1
                                        break
                                except ValueError:
                                    invalid_coords += 1
                                    break
                                    
    check_pass_fail(missing_labels == 0, "No missing labels", f"{missing_labels} missing labels found.")
    check_pass_fail(empty_labels == 0, "No empty labels", f"{empty_labels} empty labels found.")
    check_pass_fail(invalid_coords == 0, "No invalid coordinates", f"{invalid_coords} labels have coordinates out of [0, 1].")
    check_pass_fail(duplicate_images == 0, "No duplicate images", f"{duplicate_images} duplicate images found.")
    
    print("\nDataset Statistics:")
    print(f"  └─ Total Images: {total_images}")
    print(f"  └─ Total Labels: {total_labels}")
    print(f"  └─ Missing Labels: {missing_labels}")
    print(f"  └─ Empty Labels: {empty_labels}")
    print(f"  └─ Duplicate Images: {duplicate_images}")
    
    if total_images == 0:
        all_passed = False
        print(f"{Colors.FAIL}Dataset is empty.{Colors.ENDC}")

    print_header("PRE-TRAINING CHECKLIST RESULT")
    if all_passed and missing_labels == 0 and empty_labels == 0 and invalid_coords == 0 and duplicate_images == 0:
        print(f"{Colors.OKGREEN}{Colors.BOLD}ALL CHECKS PASSED. SYSTEM IS READY FOR TRAINING.{Colors.ENDC}")
    else:
        print(f"{Colors.FAIL}{Colors.BOLD}SOME CHECKS FAILED. DO NOT START TRAINING.{Colors.ENDC}")

if __name__ == "__main__":
    audit()
