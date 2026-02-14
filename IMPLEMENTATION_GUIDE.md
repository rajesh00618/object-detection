# Implementation Guide

## Overview

This guide provides step-by-step instructions for implementing the end-to-end object detection and tracking system.

## Part 1: Initial Setup

### Step 1.1: Clone/Setup Project

```bash
# Navigate to project directory
cd d:\object detection

# Create environment file
cp .env.example .env
```

### Step 1.2: Prepare Dataset

```bash
# Create dummy dataset for testing
python scripts/setup_data.py --type dummy

# Or download real dataset
# For VisDrone2019: Visit https://roboflow.com/datasets/visdrone-2019
# For COCO: Download from cocodataset.org

# Update data/data.yaml with correct classes and paths
```

### Step 1.3: Verify Environment

```bash
# Check Docker
docker --version
docker-compose --version

# Check GPU
docker run --rm --gpus all nvidia/cuda:11.8.0-runtime-ubuntu22.04 nvidia-smi
```

## Part 2: Model Training and Export

### Step 2.1: Train Model

```bash
# Install dependencies (if running locally)
pip install -r requirements-dev.txt

# Train model
python scripts/train.py --model-size n --epochs 100 --batch-size 16

# This creates weights/best.pt
```

**Expected Output**:
- `weights/best.pt` - Best model weights
- `runs/detect/yolov8_training/` - Training results and metrics

### Step 2.2: Export to ONNX

```bash
# Export model
python scripts/export.py --weights best.pt --imgsz 640

# This creates models/yolov8_onnx/1/model.onnx
```

**Expected Output**:
- `models/yolov8_onnx/1/model.onnx` - ONNX model file

### Step 2.3: Verify Model Export

```bash
# Check ONNX model validity
python -c "
import onnx
model = onnx.load('models/yolov8_onnx/1/model.onnx')
onnx.checker.check_model(model)
print('ONNX model is valid!')
"

# Check directory structure
ls -la models/yolov8_onnx/
# Should show: 1/ and config.pbtxt
```

## Part 3: Docker Deployment

### Step 3.1: Build Docker Image

```bash
# Build API service
docker build -t detection-api:latest api/

# Or let docker-compose build
docker-compose build
```

### Step 3.2: Start Services

```bash
# Start Triton and API services
docker-compose up -d

# Monitor startup
docker-compose logs -f

# Wait for services to become healthy (check Health Status column)
docker-compose ps
```

**Expected Output**:
```
NAME                COMMAND                  SERVICE             STATUS
api-server          python -m uvicorn mai…   api                 running (healthy)
triton-server       tritonserver --model-…   triton              running (healthy)
```

### Step 3.3: Verify Services

```bash
# Check Triton health
curl http://localhost:8001/v2/health/ready

# Check API health
curl http://localhost:8000/health

# Both should return 200 OK
```

## Part 4: API Testing

### Step 4.1: Test Image Detection

```bash
# Create test image
python examples.py create-test

# Run detection
python examples.py image

# Or use curl
curl -X POST -F "file=@test_image.jpg" http://localhost:8000/detect/image
```

### Step 4.2: Test Video Tracking

```bash
# Create test video (or provide your own)
# python examples.py video

# Or upload manually with curl
curl -X POST -F "file=@video.mp4" http://localhost:8000/track/video

# Tracked video will be in ./output/tracked_video_*.mp4
```

### Step 4.3: Test WebSocket

```bash
# Run WebSocket example
python examples.py websocket

# This streams a video through WebSocket and receives tracking results
```

## Part 5: Evaluation

### Step 5.1: Run Evaluation

```bash
# Create test data (if not already done)
python scripts/setup_data.py --type dummy

# Run evaluation with default test directory
python scripts/evaluate.py

# Or with custom directory
python scripts/evaluate.py --test-dir path/to/test/images
```

### Step 5.2: Check Evaluation Results

```bash
# View generated metrics
cat output/detection_metrics.json
cat output/tracking_metrics.json
cat output/performance.json

# All three files should exist with numeric values
```

## Part 6: Production Deployment

### Step 6.1: Scale Services

```bash
# Run multiple API instances
docker-compose up -d --scale api=3

# Monitor scaling
docker-compose ps
```

### Step 6.2: Use Load Balancer (Optional)

Create `nginx.conf`:
```nginx
upstream api {
    server api:8000;
    server api_2:8000;
    server api_3:8000;
}

server {
    listen 80;
    location / {
        proxy_pass http://api;
    }
}
```

### Step 6.3: Optimize Performance

```bash
# Monitor resource usage
docker stats

# Check inference latency
curl -X POST -F "file=@image.jpg" http://localhost:8000/detect/image
# Look for response time
```

## Part 7: Troubleshooting

### GPU Not Available

```bash
# Check NVIDIA Container Toolkit
docker run --rm --gpus all nvidia/cuda:11.8.0-runtime-ubuntu22.04 nvidia-smi

# Reinstall if needed
sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker
```

### Model Not Found

```bash
# Check model directory
ls -la models/yolov8_onnx/1/
# Should contain model.onnx

# Check config.pbtxt
cat models/yolov8_onnx/config.pbtxt
```

### Triton Server Fails to Start

```bash
# View Triton logs
docker-compose logs triton

# Check model validity
python scripts/export.py --weights best.pt

# Restart
docker-compose restart triton
```

### API Connection Errors

```bash
# Verify services are running
docker-compose ps

# Check API logs
docker-compose logs api

# Restart all services
docker-compose restart
```

### Out of Memory

```bash
# Reduce batch size in docker-compose.yml
# Or use smaller model (nano instead of large)
# Or allocate more GPU memory
```

## Part 8: Optimization

### Model Optimization

```bash
# Export with FP16 for faster inference
python scripts/export.py --weights best.pt --half

# Use smaller model
python scripts/train.py --model-size n
```

### Inference Optimization

In `api/main.py`, modify:
```python
# Lower confidence threshold to reduce post-processing time
conf_threshold=0.3  # default was 0.45

# Skip frames for real-time streaming
if frame_index % 2 == 0:  # Process every 2nd frame
    process_frame(frame)
```

### System Optimization

```bash
# Monitor resource usage
docker stats

# Check GPU memory
nvidia-smi

# Profile inference
# Use nvidia-nsys or tensorrt_lab for detailed profiling
```

## Part 9: Advanced Features

### Custom Classes

Edit `data/data.yaml`:
```yaml
nc: 10  # Number of classes
names:
  0: 'person'
  1: 'car'
  2: 'bicycle'
  # ... etc
```

### DeepSORT with Re-identification

```bash
pip install deep-sort-realtime
```

The system will automatically use DeepSORT if available.

### TensorRT Acceleration (Optional)

```bash
# Install TensorRT (requires NVIDIA account)
# https://developer.nvidia.com/tensorrt

# Convert ONNX to TensorRT
python scripts/export.py --format tensorrt --weights best.pt
```

## Part 10: Verification Checklist

Before deployment, verify:

- [ ] All directories created
- [ ] Dataset prepared in data/
- [ ] Model trained: weights/best.pt exists
- [ ] Model exported: models/yolov8_onnx/1/model.onnx exists
- [ ] Triton config exists: models/yolov8_onnx/config.pbtxt
- [ ] Docker image builds successfully
- [ ] Services start and become healthy
- [ ] API health check returns 200 OK
- [ ] Image detection works
- [ ] Video tracking works
- [ ] Evaluation produces metrics files
- [ ] detection_metrics.json has correct structure
- [ ] tracking_metrics.json has correct structure
- [ ] performance.json has correct structure

## File Structure Summary

```
d:\object detection/
├── api/                           # API service
│   ├── main.py                   # FastAPI application
│   ├── config.py                 # Configuration
│   ├── tracker.py                # Tracking logic
│   ├── triton_client.py          # Triton communication
│   ├── Dockerfile                # Container definition
│   └── requirements.txt          # Dependencies
│
├── scripts/                       # Training & utilities
│   ├── train.py                  # Model training
│   ├── export.py                 # ONNX export
│   ├── evaluate.py               # Evaluation
│   └── setup_data.py            # Dataset setup
│
├── models/                        # Model repository
│   └── yolov8_onnx/
│       ├── 1/model.onnx         # ONNX model
│       └── config.pbtxt         # Triton config
│
├── weights/                       # Training weights
│   └── best.pt                  # Trained model
│
├── data/                         # Dataset
│   ├── train/                   # Training images
│   ├── val/                     # Validation images
│   └── data.yaml               # Dataset config
│
├── output/                       # Evaluation results
│   ├── detection_metrics.json
│   ├── tracking_metrics.json
│   └── performance.json
│
├── docker-compose.yml           # Service orchestration
├── .env.example                 # Configuration template
├── README.md                    # Documentation
├── IMPLEMENTATION_GUIDE.md      # This file
├── examples.py                  # Usage examples
└── requirements-dev.txt         # Dev dependencies
```

## Timeline for Implementation

1. **Setup** (30 min)
   - Project structure
   - Environment configuration
   - Dataset preparation

2. **Training** (2-4 hours)
   - Model training depends on dataset size
   - Nano model: ~1-2 hours
   - Small/Medium models: 2-4 hours

3. **Export & Deployment** (30 min)
   - ONNX export: 10 min
   - Docker build: 15 min
   - Service startup: 5 min

4. **Testing** (30 min)
   - API endpoint tests
   - End-to-end testing
   - Evaluation

**Total: 4-6 hours** depending on hardware and dataset

## Next Steps

1. Follow the steps in order
2. Check each milestone before proceeding
3. Refer to README.md for detailed documentation
4. Use examples.py for API testing
5. Monitor docker-compose logs for issues
6. Adjust hyperparameters based on evaluation metrics

---

**Good luck with your implementation!**
