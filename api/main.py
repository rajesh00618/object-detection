"""
FastAPI Application for Object Detection and Tracking

Provides endpoints for:
1. Single image detection
2. Video tracking
3. WebSocket real-time tracking
"""

import logging
import os
from pathlib import Path
from typing import List, Optional
import asyncio
import json
from datetime import datetime
import uuid

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
import uvicorn

from tracker import Detection, DeepSORTTracker, SimpleTracker
from triton_client import TritonClient

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(title="Object Detection and Tracking API")

# Initialize tracker
tracker = None
triton_client = None

# Output directory
OUTPUT_DIR = Path("/app/output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    global tracker, triton_client
    
    try:
        # Initialize Triton client
        triton_url = os.getenv("TRITON_URL", "localhost:8001")
        triton_client = TritonClient(triton_url)
        
        # Verify connection
        if not triton_client.health_check():
            logger.warning("Triton server not ready yet, will retry on first request")
        
        # Initialize tracker
        max_age = int(os.getenv("TRACKER_MAX_AGE", "30"))
        n_init = int(os.getenv("TRACKER_N_INIT", "3"))
        tracker = DeepSORTTracker(max_age=max_age, n_init=n_init)
        
        logger.info("Services initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize services: {e}")
        raise


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        if triton_client and triton_client.health_check():
            return JSONResponse(
                status_code=200,
                content={"status": "healthy"}
            )
        else:
            return JSONResponse(
                status_code=503,
                content={"status": "unhealthy", "reason": "Triton server not ready"}
            )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "reason": str(e)}
        )


@app.post("/detect/image")
async def detect_image(file: UploadFile = File(...)):
    """
    Detect objects in a single image
    
    Args:
        file: Image file (JPEG, PNG, etc.)
        
    Returns:
        JSON with detection results
    """
    try:
        if triton_client is None:
            raise HTTPException(
                status_code=503,
                detail="Triton client not initialized"
            )
        
        # Read image
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        # Preprocess
        input_data = preprocess_image(image)
        
        # Infer
        output = triton_client.infer(input_data)
        
        # Post-process
        detections = postprocess_detections(output, image.shape)
        
        # Format response
        response_detections = [
            {
                "box": det.bbox.tolist(),
                "label": det.class_name,
                "confidence": float(det.confidence)
            }
            for det in detections
        ]
        
        return JSONResponse(
            status_code=200,
            content={"detections": response_detections}
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Detection failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/track/video")
async def track_video(file: UploadFile = File(...)):
    """
    Track objects in a video file
    
    Args:
        file: Video file (MP4, AVI, etc.)
        
    Returns:
        JSON with output video filename
    """
    try:
        if triton_client is None:
            raise HTTPException(
                status_code=503,
                detail="Triton client not initialized"
            )
        
        # Save uploaded video
        upload_dir = OUTPUT_DIR / "uploads"
        upload_dir.mkdir(exist_ok=True)
        
        video_path = upload_dir / file.filename
        contents = await file.read()
        with open(video_path, "wb") as f:
            f.write(contents)
        
        # Generate output filename
        output_filename = f"tracked_video_{uuid.uuid4().hex}.mp4"
        output_path = OUTPUT_DIR / output_filename
        
        # Process video in background
        asyncio.create_task(process_video(str(video_path), str(output_path)))
        
        return JSONResponse(
            status_code=200,
            content={
                "message": "Video processing started.",
                "output_filename": output_filename
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Video tracking failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.websocket("/track/ws")
async def websocket_track(websocket: WebSocket):
    """
    WebSocket endpoint for real-time tracking
    
    Client sends binary frames, server responds with tracking results
    """
    await websocket.accept()
    
    try:
        frame_index = 0
        
        while True:
            # Receive frame data
            data = await websocket.receive_bytes()
            
            # Decode frame
            nparr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if frame is None:
                await websocket.send_json({
                    "error": "Invalid frame data",
                    "frame_index": frame_index
                })
                continue
            
            try:
                # Preprocess
                input_data = preprocess_image(frame)
                
                # Infer
                output = triton_client.infer(input_data)
                
                # Post-process
                detections = postprocess_detections(output, frame.shape)
                
                # Update tracker
                tracks = tracker.update(frame, detections)
                
                # Format response
                response_tracks = [
                    {
                        "track_id": int(track.track_id),
                        "box": track.get_bbox(),
                        "label": track.get_class_name()
                    }
                    for track in tracks
                ]
                
                # Send results
                await websocket.send_json({
                    "frame_index": frame_index,
                    "tracks": response_tracks
                })
                
                frame_index += 1
                
            except Exception as e:
                logger.error(f"Frame processing failed: {e}")
                await websocket.send_json({
                    "error": str(e),
                    "frame_index": frame_index
                })
    
    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}", exc_info=True)
        try:
            await websocket.close(code=1000)
        except:
            pass


# Helper functions

def preprocess_image(image: np.ndarray) -> np.ndarray:
    """
    Preprocess image for YOLOv8 inference
    
    Args:
        image: Input image in BGR format (from OpenCV)
        
    Returns:
        Preprocessed image tensor of shape (1, 3, 640, 640)
    """
    # Resize to 640x640
    h, w = image.shape[:2]
    target_size = 640
    scale = min(target_size / h, target_size / w)
    new_h, new_w = int(h * scale), int(w * scale)
    
    resized = cv2.resize(image, (new_w, new_h))
    
    # Pad to 640x640
    padded = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    top = (target_size - new_h) // 2
    left = (target_size - new_w) // 2
    padded[top:top+new_h, left:left+new_w] = resized
    
    # Normalize to [0, 1]
    normalized = padded.astype(np.float32) / 255.0
    
    # Convert BGR to RGB and transpose to (3, 640, 640)
    rgb = cv2.cvtColor(normalized.astype(np.uint8), cv2.COLOR_BGR2RGB)
    rgb = rgb.astype(np.float32) / 255.0
    transposed = np.transpose(rgb, (2, 0, 1))
    
    # Add batch dimension
    batched = np.expand_dims(transposed, axis=0)
    
    return batched


def postprocess_detections(output: np.ndarray, image_shape: tuple,
                          conf_threshold: float = 0.45) -> List[Detection]:
    """
    Post-process model output to get detections
    
    Args:
        output: Model output of shape (1, 25200, 85)
        image_shape: Original image shape (H, W, C)
        conf_threshold: Confidence threshold for filtering
        
    Returns:
        List of Detection objects
    """
    # COCO classes
    CLASSES = [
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
    
    detections = []
    output = output[0]  # Remove batch dimension
    
    # Filter by confidence and NMS
    for row in output:
        # row format: [x, y, w, h, objectness, class0_prob, ..., class79_prob]
        x, y, w, h = row[:4]
        objectness = row[4]
        class_probs = row[5:]
        
        if objectness < conf_threshold:
            continue
        
        # Get class with highest probability
        class_idx = np.argmax(class_probs)
        class_conf = class_probs[class_idx]
        
        if class_conf < conf_threshold:
            continue
        
        # Convert to corner coordinates
        x1 = x - w / 2
        y1 = y - h / 2
        x2 = x + w / 2
        y2 = h / 2
        
        # Clip to image bounds
        h_img, w_img = image_shape[:2]
        x1 = max(0, min(w_img - 1, x1))
        y1 = max(0, min(h_img - 1, y1))
        x2 = max(0, min(w_img - 1, x2))
        y2 = max(0, min(h_img - 1, y2))
        
        if x1 >= x2 or y1 >= y2:
            continue
        
        bbox = np.array([x1, y1, x2, y2])
        class_name = CLASSES[class_idx] if class_idx < len(CLASSES) else f"class_{class_idx}"
        
        detection = Detection(
            bbox=bbox,
            confidence=float(class_conf),
            class_name=class_name
        )
        detections.append(detection)
    
    # Simple NMS
    detections = apply_nms(detections, iou_threshold=0.5)
    
    return detections


def apply_nms(detections: List[Detection], iou_threshold: float = 0.5) -> List[Detection]:
    """
    Apply Non-Maximum Suppression
    
    Args:
        detections: List of Detection objects
        iou_threshold: IoU threshold for suppression
        
    Returns:
        Filtered list of Detection objects
    """
    if not detections:
        return []
    
    # Sort by confidence
    detections = sorted(detections, key=lambda d: d.confidence, reverse=True)
    
    keep = []
    while detections:
        current = detections.pop(0)
        keep.append(current)
        
        # Remove detections with high IoU
        remaining = []
        for det in detections:
            if compute_iou(current.bbox, det.bbox) < iou_threshold:
                remaining.append(det)
        detections = remaining
    
    return keep


def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    Compute Intersection over Union
    
    Args:
        box1: [x1, y1, x2, y2]
        box2: [x1, y1, x2, y2]
        
    Returns:
        IoU value
    """
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    # Intersection
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    
    if inter_x_min >= inter_x_max or inter_y_min >= inter_y_max:
        return 0.0
    
    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    
    # Union
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0


async def process_video(video_path: str, output_path: str):
    """
    Process video file for object tracking
    
    Args:
        video_path: Path to input video
        output_path: Path to save output video
    """
    try:
        logger.info(f"Starting video processing: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Failed to open video: {video_path}")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            try:
                # Preprocess
                input_data = preprocess_image(frame)
                
                # Infer
                output = triton_client.infer(input_data)
                
                # Post-process
                detections = postprocess_detections(output, frame.shape)
                
                # Update tracker
                tracks = tracker.update(frame, detections)
                
                # Draw on frame
                for track in tracks:
                    x1, y1, x2, y2 = [int(c) for c in track.get_bbox()]
                    track_id = int(track.track_id)
                    label = track.get_class_name()
                    
                    # Draw bounding box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    # Draw track ID
                    text = f"ID: {track_id} {label}"
                    cv2.putText(
                        frame, text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
                    )
                
                # Write frame
                out.write(frame)
                
                if frame_count % 30 == 0:
                    logger.info(f"Processed {frame_count} frames")
                
            except Exception as e:
                logger.error(f"Error processing frame {frame_count}: {e}")
                out.write(frame)  # Write unprocessed frame
        
        cap.release()
        out.release()
        
        logger.info(f"Video processing completed: {output_path} ({frame_count} frames)")
        
    except Exception as e:
        logger.error(f"Video processing failed: {e}", exc_info=True)


if __name__ == "__main__":
    port = int(os.getenv("API_PORT", "8000"))
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port,
        log_level="info"
    )
