"""
DeepSORT Tracking Module

Integrates DeepSORT algorithm for multi-object tracking.
This module wraps the tracking logic and provides a clean interface.
"""

import logging
from typing import List, Tuple, Dict
import numpy as np
from collections import defaultdict
import cv2

logger = logging.getLogger(__name__)


class Detection:
    """Represents a single detection with bounding box and features"""
    
    def __init__(self, bbox: np.ndarray, confidence: float, class_name: str, 
                 feature: np.ndarray = None):
        """
        Initialize a detection
        
        Args:
            bbox: [x1, y1, x2, y2] format
            confidence: Detection confidence score
            class_name: Class name of detected object
            feature: Optional feature vector for re-identification
        """
        self.bbox = bbox
        self.confidence = confidence
        self.class_name = class_name
        self.feature = feature
    
    def get_center(self) -> Tuple[float, float]:
        """Get center point of bounding box"""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)
    
    def get_area(self) -> float:
        """Get area of bounding box"""
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)


class Track:
    """Represents a tracked object across multiple frames"""
    
    next_id = 0
    
    def __init__(self, detection: Detection, n_init: int = 3):
        """
        Initialize a track
        
        Args:
            detection: Initial detection
            n_init: Number of consecutive detections to confirm track
        """
        self.track_id = Track.next_id
        Track.next_id += 1
        
        self.detections: List[Detection] = [detection]
        self.age = 1
        self.hits = 1
        self.n_init = n_init
        self.is_confirmed = (self.hits >= self.n_init)
        self.time_since_last_update = 0
    
    def update(self, detection: Detection) -> None:
        """Update track with new detection"""
        self.detections.append(detection)
        self.age += 1
        self.hits += 1
        self.time_since_last_update = 0
        self.is_confirmed = (self.hits >= self.n_init)
    
    def mark_missed(self) -> None:
        """Mark track as not updated in current frame"""
        self.time_since_last_update += 1
    
    def get_latest_detection(self) -> Detection:
        """Get most recent detection"""
        return self.detections[-1]
    
    def get_bbox(self) -> List[float]:
        """Get latest bounding box"""
        return self.get_latest_detection().bbox.tolist()
    
    def get_class_name(self) -> str:
        """Get class name"""
        return self.get_latest_detection().class_name


class SimpleTracker:
    """
    Simple centroid-based tracker (SORT-like)
    
    This is a lightweight alternative to full DeepSORT.
    For production, use: pip install deep-sort-realtime
    """
    
    def __init__(self, max_age: int = 30, n_init: int = 3, 
                 max_distance: float = 50):
        """
        Initialize tracker
        
        Args:
            max_age: Maximum frames to keep track without detection
            n_init: Minimum consecutive detections to confirm track
            max_distance: Maximum distance for centroid matching
        """
        self.max_age = max_age
        self.n_init = n_init
        self.max_distance = max_distance
        self.tracks: List[Track] = []
        self.frame_count = 0
    
    def update(self, detections: List[Detection]) -> List[Track]:
        """
        Update tracks with new detections
        
        Args:
            detections: List of Detection objects
            
        Returns:
            List of confirmed Track objects
        """
        self.frame_count += 1
        
        # Match detections to existing tracks
        matched_indices = self._match_detections_to_tracks(detections)
        
        # Update matched tracks
        unmatched_detection_indices = set(range(len(detections)))
        unmatched_track_indices = set(range(len(self.tracks)))
        
        for det_idx, track_idx in matched_indices:
            self.tracks[track_idx].update(detections[det_idx])
            unmatched_detection_indices.discard(det_idx)
            unmatched_track_indices.discard(track_idx)
        
        # Mark unmatched tracks
        for track_idx in unmatched_track_indices:
            self.tracks[track_idx].mark_missed()
        
        # Create new tracks from unmatched detections
        for det_idx in unmatched_detection_indices:
            new_track = Track(detections[det_idx], self.n_init)
            self.tracks.append(new_track)
        
        # Remove dead tracks
        self.tracks = [
            t for t in self.tracks 
            if t.time_since_last_update <= self.max_age
        ]
        
        # Return confirmed tracks
        confirmed_tracks = [t for t in self.tracks if t.is_confirmed]
        return confirmed_tracks
    
    def _match_detections_to_tracks(self, detections: List[Detection]):
        """
        Match detections to existing tracks using centroid distance
        
        Returns:
            List of (detection_idx, track_idx) tuples
        """
        if not self.tracks or not detections:
            return []
        
        # Calculate distance matrix
        distances = self._compute_distance_matrix(detections)
        
        # Simple greedy matching
        matches = []
        used_detections = set()
        used_tracks = set()
        
        # Sort by distance
        dist_pairs = []
        for i, j in np.ndindex(distances.shape):
            dist_pairs.append((distances[i, j], i, j))
        dist_pairs.sort()
        
        for dist, det_idx, track_idx in dist_pairs:
            if dist > self.max_distance:
                break
            if det_idx not in used_detections and track_idx not in used_tracks:
                matches.append((det_idx, track_idx))
                used_detections.add(det_idx)
                used_tracks.add(track_idx)
        
        return matches
    
    def _compute_distance_matrix(self, detections: List[Detection]) -> np.ndarray:
        """
        Compute distance matrix between detections and tracks
        
        Returns:
            Distance matrix of shape (len(detections), len(tracks))
        """
        distances = np.zeros((len(detections), len(self.tracks)))
        
        for i, detection in enumerate(detections):
            det_center = detection.get_center()
            for j, track in enumerate(self.tracks):
                track_center = track.get_latest_detection().get_center()
                dist = np.linalg.norm(
                    np.array(det_center) - np.array(track_center)
                )
                distances[i, j] = dist
        
        return distances


class DeepSORTTracker:
    """
    DeepSORT-based tracker wrapper
    
    Requires: pip install deep-sort-realtime
    This is a more advanced tracker with re-identification features.
    """
    
    def __init__(self, max_age: int = 30, n_init: int = 3):
        """
        Initialize DeepSORT tracker
        
        Args:
            max_age: Maximum frames to keep track without detection
            n_init: Minimum consecutive detections to confirm track
        """
        self.max_age = max_age
        self.n_init = n_init
        self.tracks = []
        
        try:
            # Try to import deep_sort_realtime
            from deep_sort_realtime.deepsort import DeepSort  # type: ignore
            self.deepsort = DeepSort(
                model_name="osnet_x0_25",
                max_age=max_age,
                n_init=n_init,
                embedder_gpu=True,  # Use GPU if available
            )
            self.use_deepsort = True
            logger.info("DeepSORT initialized successfully")
        except ImportError:
            logger.warning(
                "deep-sort-realtime not installed. Falling back to SimpleTracker. "
                "Install with: pip install deep-sort-realtime"
            )
            self.tracker = SimpleTracker(max_age, n_init)
            self.use_deepsort = False
    
    def update(self, frame: np.ndarray, detections: List[Detection]) -> List[Track]:
        """
        Update tracker with frame and detections
        
        Args:
            frame: Current frame
            detections: List of Detection objects
            
        Returns:
            List of confirmed Track objects
        """
        if self.use_deepsort:
            return self._update_deepsort(frame, detections)
        else:
            return self._update_simple(detections)
    
    def _update_deepsort(self, frame: np.ndarray, 
                        detections: List[Detection]) -> List[Track]:
        """Update using DeepSORT"""
        # Convert detections to DeepSort format
        deep_detections = []
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            bbox = ([x1, y1, x2, y2], det.confidence, det.class_name)
            deep_detections.append(bbox)
        
        # Update DeepSort
        tracks = self.deepsort.update_tracks(deep_detections, frame=frame)
        
        # Convert back to our Track format
        result_tracks = []
        for track in tracks:
            if track.is_confirmed():
                # Create a Detection object
                bbox = np.array(track.bbox)
                detection = Detection(
                    bbox=bbox,
                    confidence=track.get_det_conf(),
                    class_name="object"
                )
                # Create Track object
                track_obj = Track(detection)
                track_obj.track_id = track.track_id
                result_tracks.append(track_obj)
        
        return result_tracks
    
    def _update_simple(self, detections: List[Detection]) -> List[Track]:
        """Update using SimpleTracker fallback"""
        return self.tracker.update(detections)
