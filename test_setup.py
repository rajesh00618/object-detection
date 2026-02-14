"""
Test suite for Object Detection and Tracking system

Validates that all components are properly implemented
"""

import json
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple
import sys


class TestSuite:
    """Comprehensive test suite for the system"""
    
    def __init__(self):
        self.project_root = Path(__file__).parent
        self.passed = 0
        self.failed = 0
        self.errors = []
    
    def test(self, name: str, condition: bool, message: str = ""):
        """
        Record test result
        
        Args:
            name: Test name
            condition: True if test passed
            message: Additional message if failed
        """
        if condition:
            print(f"✓ {name}")
            self.passed += 1
        else:
            print(f"✗ {name}")
            if message:
                print(f"  {message}")
            self.failed += 1
            self.errors.append((name, message))
    
    def run_all(self):
        """Run all tests"""
        print("\n" + "="*60)
        print("Object Detection & Tracking System - Test Suite")
        print("="*60 + "\n")
        
        self.test_directory_structure()
        print()
        self.test_configuration_files()
        print()
        self.test_scripts()
        print()
        self.test_api_code()
        print()
        self.test_docker_setup()
        print()
        self.test_model_config()
        print()
        
        self.print_summary()
    
    def test_directory_structure(self):
        """Test that all required directories exist"""
        print("Testing Directory Structure...")
        
        required_dirs = [
            "api",
            "scripts",
            "data",
            "models/yolov8_onnx/1",
            "weights",
            "output",
            "notebooks"
        ]
        
        for dir_path in required_dirs:
            full_path = self.project_root / dir_path
            self.test(
                f"Directory: {dir_path}",
                full_path.is_dir(),
                f"Missing directory: {full_path}"
            )
    
    def test_configuration_files(self):
        """Test configuration files"""
        print("Testing Configuration Files...")
        
        files_to_check = [
            (".env.example", "Environment variables template"),
            ("docker-compose.yml", "Docker Compose configuration"),
            ("README.md", "Documentation"),
            ("data/data.yaml", "Dataset configuration"),
            ("models/yolov8_onnx/config.pbtxt", "Triton model configuration"),
        ]
        
        for file_path, description in files_to_check:
            full_path = self.project_root / file_path
            self.test(
                f"Config: {description}",
                full_path.is_file(),
                f"Missing file: {full_path}"
            )
    
    def test_scripts(self):
        """Test training and utility scripts"""
        print("Testing Scripts...")
        
        scripts = [
            "scripts/train.py",
            "scripts/export.py",
            "scripts/evaluate.py",
            "scripts/setup_data.py",
        ]
        
        for script in scripts:
            full_path = self.project_root / script
            self.test(
                f"Script: {script}",
                full_path.is_file(),
                f"Missing script: {full_path}"
            )
            
            # Check that it contains reasonable content
            if full_path.is_file():
                content = full_path.read_text()
                self.test(
                    f"  ├─ Has content",
                    len(content) > 100,
                    "File is too small or empty"
                )
                self.test(
                    f"  └─ Has docstring",
                    '"""' in content or "'''" in content,
                    "Missing docstring"
                )
    
    def test_api_code(self):
        """Test API application code"""
        print("Testing API Code...")
        
        api_files = [
            "api/main.py",
            "api/tracker.py",
            "api/triton_client.py",
            "api/config.py",
            "api/Dockerfile",
            "api/requirements.txt",
        ]
        
        for api_file in api_files:
            full_path = self.project_root / api_file
            self.test(
                f"API File: {api_file}",
                full_path.is_file(),
                f"Missing file: {full_path}"
            )
        
        # Check main.py has required endpoints
        main_py = self.project_root / "api" / "main.py"
        if main_py.is_file():
            content = main_py.read_text()
            
            self.test(
                f"  ├─ /health endpoint",
                "/health" in content,
                "Missing health check endpoint"
            )
            self.test(
                f"  ├─ /detect/image endpoint",
                "/detect/image" in content,
                "Missing image detection endpoint"
            )
            self.test(
                f"  ├─ /track/video endpoint",
                "/track/video" in content,
                "Missing video tracking endpoint"
            )
            self.test(
                f"  └─ /track/ws endpoint",
                "/track/ws" in content,
                "Missing WebSocket endpoint"
            )
    
    def test_docker_setup(self):
        """Test Docker configuration"""
        print("Testing Docker Configuration...")
        
        docker_compose = self.project_root / "docker-compose.yml"
        if docker_compose.is_file():
            content = docker_compose.read_text()
            
            self.test(
                "Docker Compose: exists",
                docker_compose.is_file(),
                "Missing docker-compose.yml"
            )
            self.test(
                "Docker Compose: triton service",
                "triton:" in content,
                "Missing triton service definition"
            )
            self.test(
                "Docker Compose: api service",
                "api:" in content,
                "Missing api service definition"
            )
            self.test(
                "Docker Compose: health checks",
                "healthcheck:" in content and content.count("healthcheck:") >= 2,
                "Missing health checks for services"
            )
            self.test(
                "Docker Compose: GPU runtime",
                "runtime: nvidia" in content,
                "Missing nvidia runtime configuration"
            )
            self.test(
                "Docker Compose: depends_on",
                "depends_on:" in content,
                "Missing service dependency configuration"
            )
        
        # Check Dockerfile
        dockerfile = self.project_root / "api" / "Dockerfile"
        if dockerfile.is_file():
            content = dockerfile.read_text()
            
            self.test(
                "Dockerfile: uses CUDA base",
                "nvidia/cuda" in content or "cuda" in content,
                "Dockerfile should use NVIDIA CUDA base image"
            )
            self.test(
                "Dockerfile: installs dependencies",
                "pip install" in content or "requirements" in content,
                "Dockerfile should install dependencies"
            )
            self.test(
                "Dockerfile: has health check",
                "HEALTHCHECK" in content,
                "Dockerfile should include health check"
            )
    
    def test_model_config(self):
        """Test model configuration"""
        print("Testing Model Configuration...")
        
        config_file = self.project_root / "models" / "yolov8_onnx" / "config.pbtxt"
        if config_file.is_file():
            content = config_file.read_text()
            
            self.test(
                "Triton Config: name field",
                'name:' in content,
                "Missing 'name' field in config.pbtxt"
            )
            self.test(
                "Triton Config: platform field",
                'platform:' in content,
                "Missing 'platform' field in config.pbtxt"
            )
            self.test(
                "Triton Config: input definition",
                'input' in content and '[' in content,
                "Missing input definition in config.pbtxt"
            )
            self.test(
                "Triton Config: output definition",
                'output' in content and '[' in content,
                "Missing output definition in config.pbtxt"
            )
    
    def print_summary(self):
        """Print test summary"""
        print("\n" + "="*60)
        print("Test Summary")
        print("="*60)
        print(f"Passed: {self.passed}")
        print(f"Failed: {self.failed}")
        print(f"Total:  {self.passed + self.failed}")
        
        if self.failed > 0:
            print("\nFailed Tests:")
            for name, message in self.errors:
                print(f"  ✗ {name}")
                if message:
                    print(f"    {message}")
        
        print("="*60 + "\n")
        
        if self.failed == 0:
            print("✓ All tests passed!")
            return 0
        else:
            print(f"✗ {self.failed} test(s) failed")
            return 1


def test_docker_images():
    """Test if Docker images can be built"""
    print("\nTesting Docker Image Build...")
    print("(This may take several minutes)\n")
    
    try:
        result = subprocess.run(
            ["docker", "build", "-t", "detection-api:test", "api/"],
            cwd=Path(__file__).parent,
            capture_output=True,
            timeout=600
        )
        
        if result.returncode == 0:
            print("✓ Docker image built successfully")
            return True
        else:
            print("✗ Docker image build failed")
            print(result.stderr.decode())
            return False
    except Exception as e:
        print(f"✗ Docker test error: {e}")
        return False


def main():
    """Run all tests"""
    
    suite = TestSuite()
    suite.run_all()
    
    # Ask if user wants to test Docker build
    print("\nAdditional Tests:")
    print("1. Run Docker image build test (slow, ~5-10 minutes)? (y/n)")
    response = input("> ").strip().lower()
    
    if response == 'y':
        if test_docker_images():
            suite.passed += 1
        else:
            suite.failed += 1
        
        print(f"\nFinal Score: {suite.passed}/{suite.passed + suite.failed} tests passed")
    
    return 0 if suite.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
