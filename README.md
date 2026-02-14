# End-to-End Object Detection and Tracking System

A production-ready, containerized object detection and tracking pipeline built with YOLOv8, DeepSORT, NVIDIA Triton Inference Server, and FastAPI. This system enables real-time multi-object detection and tracking from video streams.

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Project Structure](#project-structure)
4. [Prerequisites](#prerequisites)
5. [Setup and Installation](#setup-and-installation)
6. [Usage](#usage)
7. [Model Training](#model-training)
8. [Model Export](#model-export)
9. [API Endpoints](#api-endpoints)
10. [Docker Deployment](#docker-deployment)
11. [Evaluation](#evaluation)
12. [Troubleshooting](#troubleshooting)
13. [Performance Optimization](#performance-optimization)
14. [Contributing](#contributing)

## Overview

This project implements a complete MLOps pipeline for object detection and tracking:

- **Object Detection**: Fine-tuned YOLOv8 model for accurate detection
- **Multi-Object Tracking**: DeepSORT algorithm for temporal consistency
- **Inference Optimization**: ONNX export and TensorRT optimization
- **Model Serving**: NVIDIA Triton Inference Server for production deployment
- **API Service**: FastAPI wrapper with multiple endpoints
- **Containerization**: Docker and Docker Compose for easy deployment

### Key Features

- ✅ Real-time video processing with GPU acceleration
- ✅ Multi-object tracking with unique ID assignment
- ✅ WebSocket streaming for live tracking
- ✅ Production-ready containerized deployment
- ✅ Comprehensive health checks and error handling
- ✅ Performance benchmarking and metrics
- ✅ Easy model versioning with Triton

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     FastAPI Service                          │
│  (Image Detection, Video Tracking, WebSocket Streaming)     │
└────────────────────┬────────────────────────────────────────┘
                     │
                     │ gRPC/HTTP
                     │
        ┌────────────▼────────────┐
        │  Triton Inference       │
        │  Server                 │
        │  (ONNX Runtime)         │
        └────────────┬────────────┘
                     │
        ┌────────────▼────────────┐
        │  YOLOv8 ONNX Model      │
        │  (GPU Accelerated)      │
        └────────────────────────┘
```

### Component Details

1. **YOLOv8 Model**: Fast and accurate object detection
2. **Triton Inference Server**: High-performance model serving with batching
3. **DeepSORT Tracker**: Robust multi-object tracking with re-identification
4. **FastAPI**: REST and WebSocket APIs for client interaction
5. **Docker Compose**: Orchestration of microservices

## Project Structure

```
.
├── api/                            # FastAPI application
│   ├── main.py                     # Main API application
│   ├── tracker.py                  # DeepSORT and tracking logic
│   ├── triton_client.py            # Triton inference client
│   ├── Dockerfile                  # API service Dockerfile
│   └── requirements.txt            # Python dependencies
│
├── data/                           # Dataset directory
│   ├── train/                      # Training images
│   ├── val/                        # Validation images
│   └── data.yaml                   # Dataset configuration
│
├── models/                         # Triton model repository
│   └── yolov8_onnx/                # YOLO model directory
│       ├── 1/                      # Model version
│       │   └── model.onnx          # ONNX model file
│       └── config.pbtxt            # Triton configuration
│
├── scripts/                        # Training and utilities
│   ├── train.py                    # Training script
│   ├── export.py                   # ONNX export script
│   └── evaluate.py                 # Evaluation script
│
├── weights/                        # Model weights
│   └── best.pt                     # Best trained model
│
├── output/                         # Evaluation outputs
│   ├── detection_metrics.json
│   ├── tracking_metrics.json
│   └── performance.json
│
├── docker-compose.yml              # Service orchestration
├── .env.example                    # Environment variables template
└── README.md                       # This file
```

## Prerequisites

### System Requirements

- **OS**: Linux (Ubuntu 20.04+ recommended) or Windows with WSL2
- **GPU**: NVIDIA GPU with CUDA Compute Capability 6.1+ (e.g., GTX 1060+)
- **Memory**: 8GB RAM minimum, 16GB+ recommended
- **Disk**: 20GB free space for models and data

### Software Requirements

- Docker 20.10+
- Docker Compose 1.29+
- NVIDIA Container Toolkit
- Python 3.8+ (for local development)
- NVIDIA CUDA 11.8+

### GPU Setup

Verify GPU availability:
```bash
docker run --rm --gpus all nvidia/cuda:11.8.0-runtime-ubuntu22.04 nvidia-smi
```

Install NVIDIA Container Toolkit:
```bash
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
  sudo tee /etc/apt/sources.list.d/nvidia-docker.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker
```

## Setup and Installation

### 1. Clone Repository and Create Environment

```bash
cd /path/to/project
cp .env.example .env
```

Edit `.env` with your configuration:
```bash
nano .env
```

### 2. Prepare Dataset

Download a public dataset (e.g., VisDrone2019 from Roboflow):

```bash
# Create data directories
mkdir -p data/train
mkdir -p data/val

# Download and extract dataset
# For VisDrone: https://roboflow.com/datasets/visdrone-2019
# Place images and labels in appropriate directories
```

Create `data/data.yaml`:
```yaml
path: data  # dataset root
train: train
val: val

nc: 1  # number of classes
names: ['object']  # class names
```

### 3. Install Dependencies (Local Development)

```bash
pip install ultralytics torch torchvision opencv-python numpy
pip install -r api/requirements.txt
```

## Usage

### Training the Model

```bash
# Train YOLOv8 nano model for 100 epochs
python scripts/train.py --model-size n --epochs 100 --batch-size 16

# With other options
python scripts/train.py --model-size s --epochs 50 --batch-size 32 --patience 15 --half
```

**Options**:
- `--model-size`: Model size (n, s, m, l, x) - smaller = faster, larger = more accurate
- `--epochs`: Number of training epochs
- `--batch-size`: Training batch size
- `--imgsz`: Input image size (default: 640)
- `--patience`: Early stopping patience (default: 20)
- `--device`: GPU device ID (default: 0)
- `--half`: Use FP16 precision

**Output**: `weights/best.pt`

### Exporting to ONNX

```bash
# Export best model to ONNX
python scripts/export.py --weights best.pt --imgsz 640

# With FP16 precision
python scripts/export.py --weights best.pt --imgsz 640 --half
```

**Output**: `models/yolov8_onnx/1/model.onnx`

### Running with Docker Compose

```bash
# Build and start services
docker-compose up --build

# Verify services are running
docker-compose ps

# Check logs
docker-compose logs -f api
docker-compose logs -f triton

# Stop services
docker-compose down
```

## API Endpoints

### 1. Health Check

**Endpoint**: `GET /health`

Check if the API and Triton server are operational.

```bash
curl http://localhost:8000/health
```

**Response**:
```json
{
  "status": "healthy"
}
```

### 2. Single Image Detection

**Endpoint**: `POST /detect/image`

Detect objects in a single image.

```bash
curl -X POST -F "file=@image.jpg" http://localhost:8000/detect/image
```

**Response**:
```json
{
  "detections": [
    {
      "box": [100.5, 150.3, 250.7, 320.2],
      "label": "person",
      "confidence": 0.92
    },
    {
      "box": [400.1, 200.4, 550.8, 450.9],
      "label": "car",
      "confidence": 0.87
    }
  ]
}
```

### 3. Video Tracking

**Endpoint**: `POST /track/video`

Track objects across video frames (asynchronous).

```bash
curl -X POST -F "file=@video.mp4" http://localhost:8000/track/video
```

**Response**:
```json
{
  "message": "Video processing started.",
  "output_filename": "tracked_video_abc123.mp4"
}
```

The tracked video is saved to `output/tracked_video_abc123.mp4`.

### 4. WebSocket Streaming

**Endpoint**: `WS /track/ws`

Real-time tracking via WebSocket.

```python
import asyncio
import websockets
import cv2
import numpy as np

async def stream_video():
    uri = "ws://localhost:8000/track/ws"
    async with websockets.connect(uri) as websocket:
        cap = cv2.VideoCapture("video.mp4")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Encode frame to JPEG
            _, buffer = cv2.imencode('.jpg', frame)
            
            # Send frame
            await websocket.send(buffer.tobytes())
            
            # Receive tracking results
            response = await websocket.recv()
            print(response)

asyncio.run(stream_video())
```

**Server Response**:
```json
{
  "frame_index": 0,
  "tracks": [
    {
      "track_id": 1,
      "box": [100.5, 150.3, 250.7, 320.2],
      "label": "person"
    }
  ]
}
```

## Model Training

### Training Process

The training script (`scripts/train.py`) uses YOLOv8 to fine-tune on your dataset:

1. Loads dataset from `data/data.yaml`
2. Initializes YOLOv8 model (nano, small, medium, large, or xlarge)
3. Trains for specified epochs with early stopping
4. Saves best weights to `weights/best.pt`

### Model Size Trade-offs

| Size | Speed | Accuracy | Memory | Recommended Use |
|------|-------|----------|--------|-----------------|
| nano (n) | Very Fast | Good | Low | Mobile, Edge devices |
| small (s) | Fast | Very Good | Medium | Real-time inference |
| medium (m) | Medium | Excellent | Medium | Balanced |
| large (l) | Slow | Best | High | High accuracy required |
| xlarge (x) | Very Slow | Best | Very High | Research, accuracy only |

**Recommendation**: Start with nano (n) for experimentation, upgrade to small (s) for production.

### Hyperparameter Tuning

Key parameters to adjust:
- **Learning Rate**: Modify in YOLOv8 config (default: 0.01)
- **Batch Size**: Larger = more stable but slower (typical: 8-64)
- **Image Size**: 640 is standard; 1280 for more detail but slower
- **Epochs**: Balance between accuracy and training time
- **Data Augmentation**: Enable for better generalization

Example with augmentation:
```bash
python scripts/train.py --model-size s --epochs 100 --batch-size 32 --imgsz 800
```

## Model Export

### ONNX Export

The export script converts PyTorch to ONNX format for Triton:

```bash
python scripts/export.py --weights best.pt --imgsz 640
```

**Output Structure**:
```
models/yolov8_onnx/
├── 1/
│   └── model.onnx
└── config.pbtxt
```

### Export Options

- `--half`: FP16 precision (faster, slightly lower accuracy)
- `--opset`: ONNX opset version (default: 12)
- `--device`: GPU device ID

### Verifying ONNX Model

```python
import onnx
model = onnx.load("models/yolov8_onnx/1/model.onnx")
onnx.checker.check_model(model)
print("ONNX model is valid!")
```

## Docker Deployment

### Docker Architecture

```
docker-compose.yml
├── triton (nvcr.io/nvidia/tritonserver:23.10-py3)
│   └── models/ (ONNX models)
└── api (custom Dockerfile)
    └── FastAPI application
```

### Building the Docker Image

```bash
# Build the API service
docker build -t detection-api:latest api/

# Or let docker-compose build it
docker-compose build
```

### Running Services

```bash
# Start all services
docker-compose up -d

# Check status
docker-compose ps

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

### Health Checks

The docker-compose.yml includes health checks:

```bash
# Check Triton health
docker-compose exec triton curl http://localhost:8001/v2/health/ready

# Check API health
docker-compose exec api curl http://localhost:8000/health
```

### GPU Access in Docker

Ensure GPU runtime is enabled:

```bash
# Test GPU access
docker run --rm --gpus all nvidia/cuda:11.8.0-runtime-ubuntu22.04 nvidia-smi
```

If GPU is not visible, reinstall NVIDIA Container Toolkit.

## Evaluation

### Running Evaluation

```bash
# With default test directory (data/val)
python scripts/evaluate.py

# With custom test directory
python scripts/evaluate.py --test-dir /path/to/test/images

# With custom API URL
python scripts/evaluate.py --api-url http://api-server:8000
```

### Output Files

The evaluation script generates three JSON files in `output/`:

1. **detection_metrics.json**: Detection performance
   ```json
   {
     "mAP_50": 0.85,
     "mAP_50_95": 0.65,
     "precision": 0.92,
     "recall": 0.88
   }
   ```

2. **tracking_metrics.json**: Tracking performance
   ```json
   {
     "mota": 0.80,
     "motp": 0.92,
     "id_switches": 12,
     "mostly_tracked": 85,
     "mostly_lost": 10
   }
   ```

3. **performance.json**: Inference benchmarks
   ```json
   {
     "average_latency_ms": 25.5,
     "fps": 39.2
   }
   ```

### Metrics Explanation

**Detection Metrics**:
- **mAP_50**: Mean average precision at IoU=0.50 (0-1 scale)
- **mAP_50_95**: Mean AP across IoU thresholds (more stringent)
- **Precision**: True positives / (TP + FP)
- **Recall**: True positives / (TP + FN)

**Tracking Metrics**:
- **MOTA**: Multiple Object Tracking Accuracy (-∞ to 1)
- **MOTP**: Multiple Object Tracking Precision (0-1)
- **ID Switches**: Number of identity changes per object
- **Mostly Tracked**: Objects tracked for >80% of frames
- **Mostly Lost**: Objects tracked for <20% of frames

**Performance Metrics**:
- **Average Latency**: Mean inference time per frame (ms)
- **FPS**: Frames per second (higher is better)

## Troubleshooting

### Common Issues

#### 1. Docker GPU Not Available

**Problem**: `could not select device driver`

**Solution**:
```bash
# Reinstall NVIDIA Container Toolkit
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
  sudo tee /etc/apt/sources.list.d/nvidia-docker.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker
```

#### 2. Triton Server Fails to Start

**Problem**: `model load failed`

**Solution**:
```bash
# Check model directory structure
ls -la models/yolov8_onnx/
# Should contain: 1/ and config.pbtxt

# Check config.pbtxt syntax
docker-compose logs triton

# Verify ONNX model
python -c "import onnx; onnx.load('models/yolov8_onnx/1/model.onnx')"
```

#### 3. API Connection Failed

**Problem**: `triton:8001 connection refused`

**Solution**:
```bash
# Wait for Triton to fully start
docker-compose logs triton

# Check Triton health
docker-compose exec triton curl http://localhost:8001/v2/health/ready

# Restart services
docker-compose restart
```

#### 4. Out of Memory

**Problem**: `CUDA out of memory`

**Solution**:
- Reduce batch size
- Use smaller model (nano instead of large)
- Enable memory optimization in inference
- Clear GPU cache: `docker-compose down`

#### 5. Poor Tracking Performance

**Problem**: Many ID switches, dropped tracks

**Solution**:
1. **Improve detection quality**:
   - Train longer (more epochs)
   - Use larger model (m, l, x)
   - Increase training batch size
   - Lower confidence threshold (e.g., 0.3 instead of 0.45)

2. **Tune tracker parameters**:
   ```python
   # In api/main.py, modify tracker initialization:
   tracker = DeepSORTTracker(
       max_age=50,      # Keep track longer without detection
       n_init=1,        # Confirm track sooner
   )
   ```

3. **Use DeepSORT with re-identification**:
   ```bash
   pip install deep-sort-realtime
   ```

## Performance Optimization

### Inference Optimization

1. **ONNX Runtime**: Already enabled in Triton

2. **TensorRT (Optional)**:
   ```bash
   # Convert ONNX to TensorRT (faster on NVIDIA GPUs)
   python -m tensorrt_converter --onnx models/yolov8_onnx/1/model.onnx --output models/yolov8_trt/1/model.plan
   ```

3. **Batch Inference**: Triton handles dynamic batching

### Latency Reduction

1. **Model Size**: nano (n) < small (s) < medium (m)
2. **Input Resolution**: 640 (standard) vs 320 (faster but less accurate)
3. **Confidence Threshold**: Higher = fewer detections (faster post-processing)
4. **Frame Skipping**: Process every Nth frame for real-time streaming

### Throughput Increase

1. **Batch Size**: Increase in Triton config
2. **Multiple GPU Devices**: Run multiple Triton instances
3. **Load Balancing**: Use nginx to distribute requests

## Contributing

Contributions are welcome! Areas for improvement:

- TensorRT optimization
- Custom DeepSORT implementation
- COCO metric evaluation
- Multi-GPU support
- Lightweight models for edge devices
- Test suite

## License

MIT License - See LICENSE file for details

## References

- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [NVIDIA Triton Inference Server](https://github.com/triton-inference-server/server)
- [DeepSORT Tracking](https://github.com/nwojke/deep_sort)
- [ONNX Format](https://onnx.ai/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)

## Support

For issues and questions:
1. Check the [Troubleshooting](#troubleshooting) section
2. Review logs: `docker-compose logs`
3. Create an issue with detailed error messages

---

**Last Updated**: 2026-02-13
**Version**: 1.0.0
