"""
Example client for the Object Detection and Tracking API

This module demonstrates how to use the API endpoints for:
1. Image detection
2. Video tracking  
3. WebSocket streaming
"""

import asyncio
import requests
import json
from pathlib import Path
import cv2
import numpy as np
from typing import Dict, List


class DetectionAPIClient:
    """Client for Object Detection API"""
    
    def __init__(self, api_url: str = "http://localhost:8000"):
        """
        Initialize API client
        
        Args:
            api_url: Base URL of the API server
        """
        self.api_url = api_url
        self.session = requests.Session()
    
    def health_check(self) -> Dict:
        """Check API health status"""
        response = self.session.get(f"{self.api_url}/health")
        return response.json()
    
    def detect_image(self, image_path: str) -> Dict:
        """
        Detect objects in image
        
        Args:
            image_path: Path to image file
            
        Returns:
            Detection results
        """
        with open(image_path, 'rb') as f:
            files = {'file': f}
            response = self.session.post(
                f"{self.api_url}/detect/image",
                files=files
            )
        
        return response.json()
    
    def track_video(self, video_path: str) -> Dict:
        """
        Track objects in video (async)
        
        Args:
            video_path: Path to video file
            
        Returns:
            Response with output filename
        """
        with open(video_path, 'rb') as f:
            files = {'file': f}
            response = self.session.post(
                f"{self.api_url}/track/video",
                files=files
            )
        
        return response.json()
    
    async def stream_video_websocket(self, video_path: str):
        """
        Stream video via WebSocket and get tracking results
        
        Args:
            video_path: Path to video file
        """
        try:
            import websockets
        except ImportError:
            print("Install websockets: pip install websockets")
            return
        
        cap = cv2.VideoCapture(video_path)
        frame_count = 0
        
        uri = f"ws://{self.api_url.split('//')[1]}/track/ws"
        
        async with websockets.connect(uri) as websocket:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Encode frame
                _, buffer = cv2.imencode('.jpg', frame)
                
                # Send frame
                await websocket.send(buffer.tobytes())
                
                # Receive results
                response = await websocket.recv()
                result = json.loads(response)
                
                print(f"Frame {result['frame_index']}: {len(result.get('tracks', []))} tracks")
                
                frame_count += 1
                if frame_count > 100:  # Demo: process first 100 frames
                    break
        
        cap.release()


def example_image_detection():
    """Example: Detect objects in an image"""
    print("\n=== Image Detection Example ===\n")
    
    client = DetectionAPIClient()
    
    # Check health
    print("1. Checking API health...")
    health = client.health_check()
    print(f"   Status: {health['status']}\n")
    
    # Detect image
    image_path = "test_image.jpg"
    if not Path(image_path).exists():
        print(f"   Image '{image_path}' not found")
        print("   Create a test image first\n")
        return
    
    print(f"2. Detecting objects in {image_path}...")
    results = client.detect_image(image_path)
    
    print(f"\n   Found {len(results['detections'])} detections:")
    for i, det in enumerate(results['detections']):
        print(f"   {i+1}. {det['label']} (confidence: {det['confidence']:.2f})")
        print(f"      Box: {det['box']}")


def example_video_tracking():
    """Example: Track objects in a video"""
    print("\n=== Video Tracking Example ===\n")
    
    client = DetectionAPIClient()
    
    video_path = "test_video.mp4"
    if not Path(video_path).exists():
        print(f"Video '{video_path}' not found")
        print("Provide a test video file\n")
        return
    
    print(f"1. Uploading {video_path}...")
    result = client.track_video(video_path)
    
    print(f"   Message: {result['message']}")
    print(f"   Output file: {result['output_filename']}\n")
    
    print("2. Processing video...")
    print("   Check output/tracked_*.mp4 after processing completes")


async def example_websocket_streaming():
    """Example: Stream video via WebSocket"""
    print("\n=== WebSocket Streaming Example ===\n")
    
    video_path = "test_video.mp4"
    if not Path(video_path).exists():
        print(f"Video '{video_path}' not found\n")
        return
    
    client = DetectionAPIClient()
    
    print(f"1. Connecting to WebSocket server...")
    print(f"2. Streaming {video_path}...\n")
    
    await client.stream_video_websocket(video_path)
    print("\nStreaming completed!")


def create_test_image():
    """Create a simple test image for demonstration"""
    print("Creating test image...")
    
    # Create a simple image with colored shapes
    image = np.ones((480, 640, 3), dtype=np.uint8) * 255
    
    # Draw some shapes
    cv2.rectangle(image, (100, 100), (300, 300), (0, 255, 0), -1)  # Green box
    cv2.circle(image, (500, 250), 50, (0, 0, 255), -1)  # Red circle
    cv2.putText(image, "Test Image", (150, 450), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 2)
    
    cv2.imwrite("test_image.jpg", image)
    print("Created test_image.jpg")


def main():
    """Main function with examples"""
    print("\n" + "="*50)
    print("Object Detection & Tracking API Client")
    print("="*50)
    
    import sys
    
    if len(sys.argv) > 1:
        example = sys.argv[1]
        
        if example == "image":
            example_image_detection()
        elif example == "video":
            example_video_tracking()
        elif example == "websocket":
            asyncio.run(example_websocket_streaming())
        elif example == "create-test":
            create_test_image()
        else:
            print(f"Unknown example: {example}\n")
            print("Usage: python examples.py [image|video|websocket|create-test]")
    else:
        print("\nUsage: python examples.py [example_name]\n")
        print("Examples:")
        print("  - image         : Detect objects in an image")
        print("  - video         : Track objects in a video")
        print("  - websocket     : Stream video via WebSocket")
        print("  - create-test   : Create a test image")
        print("\nExample:")
        print("  python examples.py create-test  # Create test image")
        print("  python examples.py image        # Run image detection\n")


if __name__ == "__main__":
    main()
