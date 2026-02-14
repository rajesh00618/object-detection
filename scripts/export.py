"""
ONNX Model Export Script

This script converts a trained YOLOv8 PyTorch model to ONNX format
for use with Triton Inference Server.
"""

import argparse
import logging
from pathlib import Path

from ultralytics import YOLO

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main(args):
    """
    Main export function
    
    Args:
        args: Command-line arguments
    """
    # Setup paths
    project_root = Path(__file__).parent.parent
    weights_path = project_root / "weights" / args.weights
    output_dir = project_root / "models" / "yolov8_onnx" / "1"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Verify weights file exists
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Weights file not found at {weights_path}. "
            "Please run training script first (scripts/train.py)"
        )
    
    logger.info(f"Loading model from {weights_path}")
    model = YOLO(str(weights_path))
    
    logger.info("Exporting model to ONNX format...")
    
    # Export to ONNX
    # The export method returns the path to the exported model
    export_path = model.export(
        format="onnx",
        imgsz=args.imgsz,
        half=args.half,
        device=args.device,
        verbose=True,
        opset=args.opset,
        dynamic=True,  # Enable dynamic shapes for flexibility
    )
    
    logger.info(f"Model exported to: {export_path}")
    
    # Move to standard location
    output_onnx_path = output_dir / "model.onnx"
    if Path(export_path).exists():
        import shutil
        shutil.move(str(export_path), str(output_onnx_path))
        logger.info(f"Model saved to {output_onnx_path}")
    
    logger.info("Export completed successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Export YOLOv8 model to ONNX format"
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="best.pt",
        help="Path to trained weights (relative to weights/ directory)"
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Input image size"
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="Use FP16 precision"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="Device to use for export"
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=12,
        help="ONNX opset version"
    )
    
    args = parser.parse_args()
    main(args)
