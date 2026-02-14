#!/bin/bash
# Quickstart script for the object detection and tracking system

set -e  # Exit on error

echo "========================================"
echo "Object Detection & Tracking - Quickstart"
echo "========================================"
echo ""

# Check prerequisites
echo "[1/5] Checking prerequisites..."

if ! command -v docker &> /dev/null; then
    echo "ERROR: Docker is not installed"
    exit 1
fi

if ! command -v docker-compose &> /dev/null; then
    echo "ERROR: Docker Compose is not installed"
    exit 1
fi

# Verify GPU
echo "[2/5] Checking GPU availability..."
if ! docker run --rm --gpus all nvidia/cuda:11.8.0-runtime-ubuntu22.04 nvidia-smi &> /dev/null; then
    echo "WARNING: GPU not available, CPU inference will be slow"
fi

# Create environment file
echo "[3/5] Setting up environment..."
if [ ! -f .env ]; then
    cp .env.example .env
    echo "Created .env file (using default values)"
fi

# Check if ONNX model exists
echo "[4/5] Checking for ONNX model..."
if [ ! -f models/yolov8_onnx/1/model.onnx ]; then
    echo "WARNING: ONNX model not found"
    echo "Please train and export a model first:"
    echo "  1. python scripts/train.py"
    echo "  2. python scripts/export.py"
fi

# Start services
echo "[5/5] Starting Docker services..."
docker-compose up -d --build

echo ""
echo "========================================"
echo "Services started successfully!"
echo "========================================"
echo ""
echo "Check service status:"
echo "  docker-compose ps"
echo ""
echo "View logs:"
echo "  docker-compose logs -f api"
echo "  docker-compose logs -f triton"
echo ""
echo "Test API endpoints:"
echo "  curl http://localhost:8000/health"
echo "  curl -X POST -F 'file=@image.jpg' http://localhost:8000/detect/image"
echo ""
echo "Stop services:"
echo "  docker-compose down"
echo ""
