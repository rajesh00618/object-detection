"""
API configuration and utilities

Provides common configuration values and helper functions for the API
"""

import os
from pathlib import Path
from typing import Optional
import logging

logger = logging.getLogger(__name__)


# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "output"

# Ensure directories exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Environment variables
def get_env_var(name: str, default: Optional[str] = None, var_type=str):
    """
    Get environment variable with type conversion
    
    Args:
        name: Variable name
        default: Default value if not set
        var_type: Type to convert to (int, float, bool, str)
        
    Returns:
        Converted value or default
    """
    value = os.getenv(name, default)
    
    if value is None:
        return None
    
    if var_type == bool:
        return value.lower() in ('true', '1', 'yes', 'on')
    elif var_type == int:
        return int(value)
    elif var_type == float:
        return float(value)
    else:
        return value


# API Configuration
API_PORT = get_env_var("API_PORT", "8000", int)
API_HOST = get_env_var("API_HOST", "0.0.0.0")
API_WORKERS = get_env_var("API_WORKERS", "1", int)

# Triton Configuration
TRITON_URL = get_env_var("TRITON_URL", "localhost:8001")
MODEL_NAME = get_env_var("MODEL_NAME", "yolov8_onnx")
MODEL_VERSION = get_env_var("MODEL_VERSION", "1")

# Inference Configuration
INFERENCE_IMG_SIZE = get_env_var("INFERENCE_IMG_SIZE", "640", int)
INFERENCE_CONF_THRESHOLD = get_env_var("INFERENCE_CONF_THRESHOLD", "0.45", float)
INFERENCE_IOU_THRESHOLD = get_env_var("INFERENCE_IOU_THRESHOLD", "0.5", float)

# Tracker Configuration
TRACKER_MAX_AGE = get_env_var("TRACKER_MAX_AGE", "30", int)
TRACKER_N_INIT = get_env_var("TRACKER_N_INIT", "3", int)
TRACKER_MAX_DISTANCE = get_env_var("TRACKER_MAX_DISTANCE", "50.0", float)

# Logging Configuration
LOG_LEVEL = get_env_var("LOG_LEVEL", "INFO")


# YOLO Configuration
COCO_CLASSES = [
    "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "sofa", "pottedplant", "bed", "diningtable", "toilet", "tvmonitor",
    "laptop", "mouse", "remote", "keyboard", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush"
]


def get_class_name(class_idx: int) -> str:
    """Get class name by index"""
    if 0 <= class_idx < len(COCO_CLASSES):
        return COCO_CLASSES[class_idx]
    return f"class_{class_idx}"


def log_config():
    """Log current configuration"""
    logger.info("="*60)
    logger.info("API Configuration")
    logger.info("="*60)
    logger.info(f"API Server: {API_HOST}:{API_PORT}")
    logger.info(f"Triton Server: {TRITON_URL}")
    logger.info(f"Model: {MODEL_NAME} v{MODEL_VERSION}")
    logger.info(f"Inference Size: {INFERENCE_IMG_SIZE}x{INFERENCE_IMG_SIZE}")
    logger.info(f"Confidence Threshold: {INFERENCE_CONF_THRESHOLD}")
    logger.info(f"Tracker Max Age: {TRACKER_MAX_AGE}")
    logger.info(f"Output Directory: {OUTPUT_DIR}")
    logger.info("="*60)
