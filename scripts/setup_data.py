"""
Data setup script

Downloads and prepares sample dataset for training.
Supports VisDrone2019 and COCO datasets from Roboflow.
"""

import argparse
import logging
from pathlib import Path
import urllib.request
import zipfile
import shutil

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def download_visdrone_sample():
    """Download a small sample of VisDrone2019 from Roboflow"""
    
    logger.info("Downloading VisDrone2019 sample dataset...")
    
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    # Note: You need to obtain the actual Roboflow dataset URL
    # This is a placeholder - replace with actual dataset URL
    
    logger.info("""
    To download VisDrone2019:
    
    1. Visit https://roboflow.com/datasets/visdrone-2019
    2. Create a free Roboflow account
    3. Download the dataset in YOLOv8 format
    4. Extract to the 'data' directory
    
    Your data structure should be:
    data/
    ├── train/
    │   ├── images/
    │   └── labels/
    ├── val/
    │   ├── images/
    │   └── labels/
    └── data.yaml
    """)


def download_coco_sample():
    """Download a sample of COCO dataset"""
    
    logger.info("Downloading COCO dataset sample...")
    logger.info("""
    For COCO dataset:
    
    1. Visit http://cocodataset.org/
    2. Download COCO 2014 or 2017
    3. Convert to YOLO format using tools like:
       - https://github.com/heartexlabs/roboflow
       - https://github.com/ultralytics/yolov5/blob/master/data/coco.yaml
    
    Or use pre-converted versions:
    - https://github.com/ultralytics/yolov5/blob/master/data/coco.yaml
    """)


def create_dummy_dataset():
    """Create a minimal dummy dataset for testing"""
    
    logger.info("Creating dummy dataset for testing...")
    
    import cv2
    import numpy as np
    
    data_dir = Path("data")
    train_images = data_dir / "train" / "images"
    train_labels = data_dir / "train" / "labels"
    val_images = data_dir / "val" / "images"
    val_labels = data_dir / "val" / "labels"
    
    train_images.mkdir(parents=True, exist_ok=True)
    train_labels.mkdir(parents=True, exist_ok=True)
    val_images.mkdir(parents=True, exist_ok=True)
    val_labels.mkdir(parents=True, exist_ok=True)
    
    # Create 10 training images
    for i in range(10):
        image = np.ones((640, 640, 3), dtype=np.uint8) * 255
        
        # Draw random boxes
        for _ in range(np.random.randint(1, 5)):
            x1 = np.random.randint(0, 500)
            y1 = np.random.randint(0, 500)
            x2 = min(x1 + np.random.randint(50, 200), 640)
            y2 = min(y1 + np.random.randint(50, 200), 640)
            color = (
                np.random.randint(0, 255),
                np.random.randint(0, 255),
                np.random.randint(0, 255)
            )
            cv2.rectangle(image, (x1, y1), (x2, y2), color, -1)
        
        # Save image
        img_path = train_images / f"image_{i:03d}.jpg"
        cv2.imwrite(str(img_path), image)
        
        # Create label file (YOLO format)
        label_path = train_labels / f"image_{i:03d}.txt"
        with open(label_path, 'w') as f:
            # YOLO format: <class_id> <center_x> <center_y> <width> <height> (normalized 0-1)
            # Example: 0 0.5 0.5 0.3 0.3
            for _ in range(np.random.randint(1, 5)):
                cx = np.random.random()
                cy = np.random.random()
                w = np.random.uniform(0.05, 0.3)
                h = np.random.uniform(0.05, 0.3)
                f.write(f"0 {cx:.4f} {cy:.4f} {w:.4f} {h:.4f}\n")
    
    # Create 5 validation images
    for i in range(5):
        image = np.ones((640, 640, 3), dtype=np.uint8) * 200
        
        for _ in range(np.random.randint(1, 3)):
            x1 = np.random.randint(0, 500)
            y1 = np.random.randint(0, 500)
            x2 = min(x1 + np.random.randint(50, 150), 640)
            y2 = min(y1 + np.random.randint(50, 150), 640)
            color = (
                np.random.randint(0, 255),
                np.random.randint(0, 255),
                np.random.randint(0, 255)
            )
            cv2.rectangle(image, (x1, y1), (x2, y2), color, -1)
        
        img_path = val_images / f"image_{i:03d}.jpg"
        cv2.imwrite(str(img_path), image)
        
        label_path = val_labels / f"image_{i:03d}.txt"
        with open(label_path, 'w') as f:
            for _ in range(np.random.randint(1, 3)):
                cx = np.random.random()
                cy = np.random.random()
                w = np.random.uniform(0.05, 0.3)
                h = np.random.uniform(0.05, 0.3)
                f.write(f"0 {cx:.4f} {cy:.4f} {w:.4f} {h:.4f}\n")
    
    logger.info(f"Created dummy dataset in data/")
    logger.info(f"  - 10 training images")
    logger.info(f"  - 5 validation images")


def main(args):
    """Main function"""
    
    if args.type == "visdrone":
        download_visdrone_sample()
    elif args.type == "coco":
        download_coco_sample()
    elif args.type == "dummy":
        create_dummy_dataset()
    else:
        logger.error(f"Unknown dataset type: {args.type}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download and prepare dataset"
    )
    parser.add_argument(
        "--type",
        choices=["visdrone", "coco", "dummy"],
        default="dummy",
        help="Dataset type to download"
    )
    
    args = parser.parse_args()
    main(args)
