# Use official Python runtime as base image

# Use CUDA 11.8 with Python 3.8
FROM nvidia/cuda:11.8.0-runtime-ubuntu22.04

# Set working directory
WORKDIR /app

# Install system dependencies

# Install Python 3.10 (default) and pip
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgl1 \
    libglib2.0-0 \
    wget \
    curl \
    && rm -rf /var/lib/apt/lists/*


# Set python3 as default
RUN ln -sf /usr/bin/python3 /usr/bin/python

# Upgrade pip
RUN python3 -m pip install --upgrade pip setuptools wheel

# Copy requirements
COPY api/requirements.txt .

# Install Python dependencies
RUN pip install -r requirements.txt

# Copy application code
COPY api/main.py .
COPY api/tracker.py .
COPY api/triton_client.py .

# Create output directory
RUN mkdir -p /app/output

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV TRITON_URL=triton:8001
ENV API_PORT=8000
ENV NVIDIA_VISIBLE_DEVICES=all

# Health check
HEALTHCHECK --interval=10s --timeout=5s --retries=5 --start-period=20s \
    CMD curl -f http://localhost:8000/health || exit 1

# Run application
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
