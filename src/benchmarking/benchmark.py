"""
Benchmark engine - Core benchmarking functionality.
Uses BaseONNXModel to eliminate duplicated session creation.
"""

import time
import tracemalloc
import numpy as np
import logging
import cv2
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict

from ..core.base import BaseONNXModel
from ..preprocessing.preprocessor import preprocess_image
from ..core.config import BENCHMARK_CONFIG

logger = logging.getLogger(__name__)


@dataclass
class InferenceMetrics:
    """Data class to store inference metrics."""
    model_name: str
    model_path: str
    model_size_mb: float
    
    # Latency metrics (milliseconds)
    avg_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    std_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    
    # Throughput metrics
    throughput_fps: float
    total_time_sec: float
    
    # Memory metrics
    peak_memory_mb: float
    avg_memory_mb: float
    
    # Additional info
    num_iterations: int
    num_images: int
    warmup_iterations: int


class BenchmarkEngine(BaseONNXModel):
    """
    Benchmark engine for ONNX models.
    Extends BaseONNXModel to add benchmarking capabilities.
    """
    
    def __init__(
        self,
        model_path: Path,
        model_name: str,
        providers: Optional[List[str]] = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ):
        """
        Initialize benchmark engine.
        
        Args:
            model_path: Path to ONNX model
            model_name: Name for logging
            providers: ONNX Runtime providers
            conf_threshold: Confidence threshold
            iou_threshold: IoU threshold
        """
        super().__init__(model_path, providers, conf_threshold, iou_threshold)
        self.model_name = model_name
    
    def preprocess_image(self, image_path: Path, input_size: int = 640) -> np.ndarray:
        """
        Preprocess image for benchmarking.
        
        Args:
            image_path: Path to image
            input_size: Model input size
            
        Returns:
            Preprocessed tensor
        """
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Cannot read: {image_path}")
        
        dtype = self.get_input_dtype()
        return preprocess_image(img, input_size=input_size, dtype=dtype)
    
    def run_inference(self, input_tensor: np.ndarray) -> np.ndarray:
        """
        Run inference and return primary output.
        
        Args:
            input_tensor: Preprocessed input tensor
            
        Returns:
            Primary output tensor
        """
        outputs = self.run(input_tensor)
        return outputs[0]
    
    def benchmark(
        self,
        image_paths: List[Path],
        warmup: int = 10,
        iterations: int = 100,
        input_size: int = 640
    ) -> InferenceMetrics:
        """
        Run benchmark on model.
        
        Args:
            image_paths: List of image paths
            warmup: Number of warmup iterations
            iterations: Number of benchmark iterations
            input_size: Model input size
            
        Returns:
            InferenceMetrics with benchmark results
        """
        logger.info(f"Benchmarking {self.model_name}: {len(image_paths)} images, {iterations} iters")
        
        # Warmup
        warmup_img = self.preprocess_image(image_paths[0], input_size)
        for _ in range(warmup):
            self.run_inference(warmup_img)
        
        # Metrics storage
        latencies = []
        memory_peaks = []
        
        tracemalloc.start()
        
        # Benchmark loop
        for idx in range(iterations):
            img_path = image_paths[idx % len(image_paths)]
            tensor = self.preprocess_image(img_path, input_size)
            
            t0 = time.perf_counter()
            self.run_inference(tensor)
            t1 = time.perf_counter()
            
            latencies.append((t1 - t0) * 1000)
            
            # Track memory
            current, peak = tracemalloc.get_traced_memory()
            memory_peaks.append(peak / 1024**2)
        
        tracemalloc.stop()
        
        lat = np.array(latencies)
        mem = np.array(memory_peaks)
        
        return InferenceMetrics(
            model_name=self.model_name,
            model_path=str(self.model_path),
            model_size_mb=self.model_path.stat().st_size / 1024**2,
            
            avg_latency_ms=float(np.mean(lat)),
            min_latency_ms=float(np.min(lat)),
            max_latency_ms=float(np.max(lat)),
            std_latency_ms=float(np.std(lat)),
            p95_latency_ms=float(np.percentile(lat, 95)),
            p99_latency_ms=float(np.percentile(lat, 99)),
            
            throughput_fps=1000.0 / float(np.mean(lat)),
            total_time_sec=float(np.sum(lat) / 1000),
            
            peak_memory_mb=float(np.max(mem)),
            avg_memory_mb=float(np.mean(mem)),
            
            num_iterations=iterations,
            num_images=len(image_paths),
            warmup_iterations=warmup,
        )


def load_test_images(dataset_dir: Path, annotation_file: Path = None, max_images: int = 1000) -> List[Path]:
    """
    Find image files in dataset directory.
    
    Args:
        dataset_dir: Directory containing images
        annotation_file: Optional COCO annotation file
        max_images: Maximum number of images to load
        
    Returns:
        List of image paths
    """
    from pycocotools.coco import COCO
    
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_dir}")
    
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    
    # If annotation file provided, use COCO-based selection
    if annotation_file and Path(annotation_file).exists():
        coco = COCO(str(annotation_file))
        
        # Get all image IDs sorted
        img_ids = sorted(coco.getImgIds())
        
        # Limit to max_images
        if max_images > 0:
            img_ids = img_ids[:max_images]
        
        # Load image paths in the same order as COCO image IDs
        images = []
        for img_id in img_ids:
            img_info = coco.loadImgs(img_id)[0]
            img_path = dataset_dir / img_info["file_name"]
            if img_path.exists():
                images.append(img_path)
            else:
                logger.warning(f"Image not found: {img_path}")
        return images
    
    images = sorted(
        p for e in exts for p in list(dataset_dir.glob(f"*{e}")) + list(dataset_dir.glob(f"*{e.upper()}"))
    )
    if not images:
        raise ValueError(f"No images in {dataset_dir}")
    if len(images) > max_images:
        images = images[:max_images]
    
    return images


def compare_benchmarks(metrics_a: InferenceMetrics, metrics_b: InferenceMetrics) -> Dict[str, float]:
    """
    Compare two benchmark results.
    
    Args:
        metrics_a: First model metrics
        metrics_b: Second model metrics
        
    Returns:
        Dictionary with comparison metrics
    """
    if metrics_a is None or metrics_b is None:
        return {
            "latency_speedup": 0,
            "latency_reduction_pct": 0,
            "throughput_improvement": 0,
            "size_reduction_pct": 0,
        }
    
    return {
        "latency_speedup": round(metrics_a.avg_latency_ms / metrics_b.avg_latency_ms, 4),
        "latency_reduction_pct": round(
            (metrics_a.avg_latency_ms - metrics_b.avg_latency_ms) / metrics_a.avg_latency_ms * 100, 2
        ),
        "throughput_improvement": round(
            metrics_b.throughput_fps / metrics_a.throughput_fps, 4
        ),
        "size_reduction_pct": round(
            (metrics_a.model_size_mb - metrics_b.model_size_mb) / metrics_a.model_size_mb * 100, 2
        ),
    }