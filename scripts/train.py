"""
YOLOv8 Model Training Script

This script trains a YOLOv8 model on the specified dataset.
The trained model is saved to weights/best.pt
"""

import argparse
import os
from pathlib import Path
import logging

from ultralytics import YOLO

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main(args):
    """
    Main training function
    
    Args:
        args: Command-line arguments
    """
    # Setup paths
    project_root = Path(__file__).parent.parent
    data_config = project_root / "data" / "data.yaml"
    weights_dir = project_root / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    
    # Verify data.yaml exists
    if not data_config.exists():
        raise FileNotFoundError(
            f"Dataset configuration not found at {data_config}. "
            "Please ensure data/data.yaml exists."
        )
    
    logger.info(f"Loading dataset configuration from {data_config}")
    
    # Initialize YOLO model
    # Start with YOLOv8n (nano) for faster training, can use yolov8s or yolov8m for better accuracy
    logger.info(f"Initializing YOLOv8 model size: {args.model_size}")
    model = YOLO(f"yolov8{args.model_size}.pt")
    
    # Train the model
    logger.info(f"Starting training on dataset: {data_config}")
    results = model.train(
        data=str(data_config),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch_size,
        patience=args.patience,
        device=args.device,
        project=str(project_root),
        name="yolov8_training",
        save=True,
        exist_ok=True,
        verbose=True,
        half=args.half,  # Use FP16 precision for faster training
    )
    
    # Save best weights to standard location
    best_model_path = Path(project_root) / "runs" / "detect" / "yolov8_training" / "weights" / "best.pt"
    output_weights_path = weights_dir / "best.pt"
    
    if best_model_path.exists():
        import shutil
        shutil.copy(str(best_model_path), str(output_weights_path))
        logger.info(f"Saved best model weights to {output_weights_path}")
    else:
        logger.warning(f"Best weights not found at {best_model_path}")
    
    logger.info("Training completed successfully!")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 model on custom dataset"
    )
    parser.add_argument(
        "--model-size",
        type=str,
        default="n",
        choices=["n", "s", "m", "l", "x"],
        help="YOLOv8 model size (n=nano, s=small, m=medium, l=large, x=xlarge)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Training batch size"
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Input image size"
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=20,
        help="Early stopping patience (epochs with no improvement)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="Device to use for training (GPU device ID or 'cpu')"
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="Use FP16 precision for faster training (requires compatible GPU)"
    )
    
    args = parser.parse_args()
    main(args)
