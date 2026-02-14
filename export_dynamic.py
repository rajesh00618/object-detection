from ultralytics import YOLO

# Load model
model = YOLO("yolov8n.pt")

# Export with dynamic batch
model.export(format="onnx", opset=12, dynamic=True)

print("Dynamic ONNX export complete.")
