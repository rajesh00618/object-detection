# Getting Started Guide

Quick start guide for the Object Detection and Tracking System.

## 🚀 Quick Setup (5 minutes)

### Prerequisites
- Docker & Docker Compose installed
- NVIDIA GPU with CUDA support
- 20GB disk space
- 8GB+ RAM

### Steps

1. **Clone the project**
   ```bash
   cd d:\object detection
   ```

2. **Setup environment**
   ```bash
   cp .env.example .env
   ```

3. **Create dummy dataset** (for testing)
   ```bash
   python scripts/setup_data.py --type dummy
   ```

4. **Start services**
   ```bash
   docker-compose up -d --build
   ```

5. **Verify services are running**
   ```bash
   docker-compose ps
   # Both should show "healthy"
   ```

6. **Test the API**
   ```bash
   curl http://localhost:8000/health
   # Should return: {"status": "healthy"}
   ```

## 📚 Documentation Files

- **[README.md](README.md)** - Complete documentation (500+ lines)
- **[IMPLEMENTATION_GUIDE.md](IMPLEMENTATION_GUIDE.md)** - Step-by-step guide
- **[PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)** - Technical overview
- **[CHECKLIST.md](CHECKLIST.md)** - Requirements verification

## 📁 Key Files

### API Application
- **[api/main.py](api/main.py)** - FastAPI application with all endpoints
- **[api/tracker.py](api/tracker.py)** - Multi-object tracking logic
- **[api/triton_client.py](api/triton_client.py)** - Triton inference client

### Training & Export
- **[scripts/train.py](scripts/train.py)** - Model training script
- **[scripts/export.py](scripts/export.py)** - ONNX export script
- **[scripts/evaluate.py](scripts/evaluate.py)** - Evaluation metrics

### Configuration
- **[docker-compose.yml](docker-compose.yml)** - Service orchestration
- **[.env.example](.env.example)** - Environment configuration
- **[models/yolov8_onnx/config.pbtxt](models/yolov8_onnx/config.pbtxt)** - Triton config

## 🔧 Common Tasks

### Train a Model
```bash
python scripts/train.py --model-size n --epochs 100 --batch-size 16
```

### Export to ONNX
```bash
python scripts/export.py --weights best.pt
```

### Test Image Detection
```bash
python examples.py create-test
python examples.py image
```

### Run Evaluation
```bash
python scripts/evaluate.py
```

### View Service Logs
```bash
docker-compose logs -f api
docker-compose logs -f triton
```

## 🐳 Docker Commands

```bash
# Start services
docker-compose up -d

# Stop services
docker-compose down

# View status
docker-compose ps

# View logs
docker-compose logs -f

# Rebuild images
docker-compose build --no-cache

# Scale API instances
docker-compose up -d --scale api=3
```

## 🧪 Testing

### Validate Setup
```bash
python test_setup.py
```

### Run Examples
```bash
python examples.py image          # Image detection
python examples.py video          # Video tracking
python examples.py websocket      # WebSocket streaming
```

## 📊 API Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/health` | GET | Health check |
| `/detect/image` | POST | Detect objects in image |
| `/track/video` | POST | Track objects in video |
| `/track/ws` | WS | WebSocket streaming |

## 🎯 Workflow

```
1. Prepare Data (data/)
   ↓
2. Train Model (scripts/train.py)
   → weights/best.pt
   ↓
3. Export to ONNX (scripts/export.py)
   → models/yolov8_onnx/1/model.onnx
   ↓
4. Start Services (docker-compose up)
   → Triton + API
   ↓
5. Make Requests (API endpoints)
   ↓
6. Evaluate (scripts/evaluate.py)
   → output/metrics.json
```

## 🐛 Troubleshooting

### GPU not detected
```bash
docker run --rm --gpus all nvidia/cuda:11.8.0-runtime-ubuntu22.04 nvidia-smi
```

### Services won't start
```bash
docker-compose logs
docker-compose down --remove-orphans
docker-compose up -d --build
```

### Out of memory
```bash
# Use smaller model
python scripts/train.py --model-size n

# Reduce batch size
python scripts/train.py --batch-size 8
```

## 📖 Learning Resources

- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [Triton Server Docs](https://github.com/triton-inference-server/server)
- [FastAPI Guide](https://fastapi.tiangolo.com/)
- [Docker Basics](https://docs.docker.com/get-started/)

## ✅ Verification Checklist

After setup, verify:
- [ ] docker-compose ps shows 2 healthy services
- [ ] curl http://localhost:8000/health returns 200
- [ ] curl http://localhost:8001/v2/health/ready returns 200
- [ ] Test image detection works
- [ ] models/yolov8_onnx/1/model.onnx exists
- [ ] output/ directory exists

## 📝 Project Structure

```
d:\object detection/
├── api/                    # FastAPI application
├── scripts/                # Training & utilities
├── models/                 # Triton model repository
├── data/                   # Dataset directory
├── weights/                # Trained weights
├── output/                 # Evaluation results
├── docker-compose.yml      # Service orchestration
├── .env.example            # Configuration template
├── README.md               # Full documentation
└── IMPLEMENTATION_GUIDE.md # Step-by-step guide
```

## 🚀 Performance Tips

1. **Use smaller models** for faster training (nano → small)
2. **Enable FP16** for faster inference and reduced memory
3. **Increase batch size** for better training efficiency
4. **Use fewer epochs** during development
5. **Monitor GPU** with `nvidia-smi` or `docker stats`

## 🤝 Support

1. Check **README.md** for detailed documentation
2. See **IMPLEMENTATION_GUIDE.md** for step-by-step help
3. Run **test_setup.py** to validate installation
4. Check **docker-compose logs** for error messages

---

**Ready to get started? Begin with the [IMPLEMENTATION_GUIDE.md](IMPLEMENTATION_GUIDE.md)!**
