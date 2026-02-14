"""
Triton Inference Client

Handles communication with NVIDIA Triton Inference Server
"""

import logging
import numpy as np
from typing import Tuple, List
import os

logger = logging.getLogger(__name__)


class TritonClient:
    """Client for communicating with Triton Inference Server"""
    
    def __init__(self, triton_url: str = "localhost:8001", 
                 model_name: str = "yolov8_onnx",
                 model_version: str = "1"):
        """
        Initialize Triton client
        
        Args:
            triton_url: Triton server URL (host:port)
            model_name: Name of the model to query
            model_version: Version of the model
        """
        self.triton_url = triton_url
        self.model_name = model_name
        self.model_version = model_version
        
        try:
            import tritonclient.http as httpclient
            self.client = httpclient.InferenceServerClient(
                url=triton_url,
                verbose=False
            )
            logger.info(f"Connected to Triton server at {triton_url}")
        except Exception as e:
            logger.error(f"Failed to connect to Triton server: {e}")
            raise
    
    def infer(self, input_data: np.ndarray) -> np.ndarray:
        """
        Perform inference on input data
        
        Args:
            input_data: Input tensor of shape (1, 3, 640, 640)
            
        Returns:
            Output tensor from model
        """
        try:
            import tritonclient.http as httpclient
            
            # Check input shape
            if len(input_data.shape) != 4:
                raise ValueError(
                    f"Expected 4D input, got shape {input_data.shape}"
                )
            
            # Prepare input
            input_data = input_data.astype(np.float32)
            
            # Create input object
            inputs = [
                httpclient.InferInput(
                    "images",
                    input_data.shape,
                    "FP32"
                )
            ]
            inputs[0].set_data_from_numpy(input_data)
            
            # Create output object
            outputs = [
                httpclient.InferRequestedOutput("output0")
            ]
            
            # Perform inference
            response = self.client.infer(
                model_name=self.model_name,
                model_version=self.model_version,
                inputs=inputs,
                outputs=outputs
            )
            
            # Get output
            result = response.get_response()
            output_data = response.get_raw_output("output0")
            
            # Parse output
            output_array = np.frombuffer(output_data, dtype=np.float32)
            
            # Reshape to expected output shape
            # YOLOv8 output: (batch, num_detections, 85)
            # where 85 = 4 bbox coords + 1 objectness + 80 classes
            output_shape = (1, 25200, 85)
            output_array = output_array.reshape(output_shape)
            
            return output_array
            
        except Exception as e:
            logger.error(f"Inference failed: {e}")
            raise
    
    def health_check(self) -> bool:
        """
        Check if Triton server is healthy
        
        Returns:
            True if server is ready, False otherwise
        """
        try:
            is_live = self.client.is_server_live()
            is_ready = self.client.is_server_ready()
            model_ready = self.client.is_model_ready(
                self.model_name,
                self.model_version
            )
            
            return is_live and is_ready and model_ready
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return False


def create_triton_client(triton_url: str = None) -> TritonClient:
    """
    Factory function to create Triton client
    
    Args:
        triton_url: Triton server URL. If None, reads from TRITON_URL env var
        
    Returns:
        TritonClient instance
    """
    if triton_url is None:
        triton_url = os.getenv("TRITON_URL", "localhost:8001")
    
    return TritonClient(triton_url)
