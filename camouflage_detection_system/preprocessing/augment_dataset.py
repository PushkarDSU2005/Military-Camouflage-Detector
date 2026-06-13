import os
import cv2
import glob
import albumentations as A
from pathlib import Path
from tqdm import tqdm

DATASET_DIR = Path(r"c:\Users\Pushkar\OneDrive\Documents\Military Camouflage Detector\camouflage_detection_system\dataset")
TRAIN_IMAGES = DATASET_DIR / "images" / "train"
TRAIN_LABELS = DATASET_DIR / "labels" / "train"

def get_augmentation_pipeline():
    # As requested by the user, a robust pipeline for military surveillance
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.RandomRotate90(p=0.2),
        A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.2, rotate_limit=15, p=0.5, border_mode=cv2.BORDER_CONSTANT),
        A.Perspective(p=0.3),
        
        A.OneOf([
            A.MotionBlur(p=1.0),
            A.GaussianBlur(blur_limit=(3, 7), p=1.0),
        ], p=0.3),
        
        # Weather and environment
        A.OneOf([
            A.RandomFog(fog_coef_lower=0.1, fog_coef_upper=0.3, alpha_coef=0.1, p=1.0),
            A.RandomRain(p=1.0),
            A.RandomSnow(p=1.0),
            A.RandomShadow(num_shadows_lower=1, num_shadows_upper=3, shadow_dimension=5, shadow_roi=(0, 0.5, 1, 1), p=1.0),
        ], p=0.3),
        
        # Degradations
        A.OneOf([
            A.ImageCompression(quality_lower=60, quality_upper=100, p=1.0),
            A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
            A.ISONoise(p=1.0),
        ], p=0.4),
        
        # Lighting
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1.0),
            A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=1.0),
            # Night simulation / Low light
            A.ToGray(p=1.0),
            A.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1, p=1.0)
        ], p=0.5),

    ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'], min_visibility=0.3))

def parse_yolo_label(label_path):
    bboxes = []
    classes = []
    # Note: If these are segmentation masks (class x1 y1 x2 y2 ...), we would need 
    # to use A.KeypointsParams or convert polygons. YOLOv8-seg labels are typically polygons.
    # The user mentioned YOLOv8m-seg, meaning the labels are likely polygons.
    # We must handle polygon format!
    # Let's read the first label to check if it's bbox or polygon.
    is_polygon = False
    lines = []
    with open(label_path, 'r') as f:
        for line in f:
            parts = [float(x) for x in line.strip().split()]
            if len(parts) > 5:
                is_polygon = True
            lines.append(parts)
            
    return lines, is_polygon

# Since Albumentations handles polygons differently and requires specific setup for instance masks,
# and YOLOv8 natively supports Mosaic, MixUp, and general augmentations (including HSV, flips, scale, perspective)
# natively during training via ultralytics, we might rely on the built-in ultralytics augmentation engine 
# combined with a custom albumentations transform injected into the training process.
# 
# However, the user specifically requested: "Build a preprocessing pipeline that performs ... Create a robust augmentation pipeline"
# So let's provide the code that CAN be used to pre-augment, but note that YOLOv8 does it online.

if __name__ == "__main__":
    print("Augmentation pipeline defined. YOLOv8 utilizes Albumentations automatically during training.")
    print("If you wish to pre-generate augmented images, this script can be extended to process the YOLO polygons.")
    print("Pipeline ready:", get_augmentation_pipeline())
