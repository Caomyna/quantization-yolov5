"""
Non-Maximum Suppression implementation.
Single implementation used by all modules.
"""

import numpy as np
from typing import List
import logging

logger = logging.getLogger(__name__)


def compute_iou(box1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """
    Compute IoU between one box and multiple boxes.
    
    Args:
        box1: Single box [4] in format [x1, y1, x2, y2]
        boxes2: Multiple boxes [N, 4] in format [x1, y1, x2, y2]
        
    Returns:
        IoU values [N]
    """
    # Cast to float64 for numerical stability
    box1 = np.asarray(box1, dtype=np.float64)
    boxes2 = np.asarray(boxes2, dtype=np.float64)
    
    # Validate box1 - check for NaN/Inf
    if np.any(np.isnan(box1)) or np.any(np.isinf(box1)):
        return np.zeros(len(boxes2), dtype=np.float64)
    
    # Ensure valid coordinates (x2 > x1, y2 > y1)
    if box1[2] <= box1[0] or box1[3] <= box1[1]:
        return np.zeros(len(boxes2), dtype=np.float64)
    
    # Clip to reasonable bounds to prevent overflow
    box1 = np.clip(box1, 0, 10000)
    
    # Area of box1 (use float64 to prevent overflow)
    area1 = float(box1[2] - box1[0]) * float(box1[3] - box1[1])
    
    # Validate and clip boxes2
    boxes2 = np.clip(boxes2, 0, 10000)
    
    # Calculate widths and heights
    widths = boxes2[:, 2] - boxes2[:, 0]
    heights = boxes2[:, 3] - boxes2[:, 1]
    
    # Filter invalid boxes (width <= 0, height <= 0, NaN, or Inf)
    valid_mask = (widths > 0) & (heights > 0) & \
                 ~np.isnan(widths) & ~np.isnan(heights) & \
                 ~np.isinf(widths) & ~np.isinf(heights)
    
    # Calculate areas (set to 0 for invalid boxes)
    areas2 = np.where(valid_mask, widths * heights, 0.0)
    
    # Intersection coordinates
    x1 = np.maximum(box1[0], boxes2[:, 0])
    y1 = np.maximum(box1[1], boxes2[:, 1])
    x2 = np.minimum(box1[2], boxes2[:, 2])
    y2 = np.minimum(box1[3], boxes2[:, 3])
    
    # Intersection area (only for valid boxes)
    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    intersection = inter_w * inter_h
    
    # IoU with numerical stability (avoid division by zero)
    union = area1 + areas2 - intersection
    iou = np.where(
        union > 1e-6,
        intersection / union,
        0.0
    )
    
    # Clean up any remaining NaN/Inf values
    iou = np.nan_to_num(iou, nan=0.0, posinf=0.0, neginf=0.0)
    
    return iou


def apply_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float = 0.45
) -> List[int]:
    """
    Apply Non-Maximum Suppression (NMS) to detections.
    
    Args:
        boxes: Bounding boxes [N, 4] in format [x1, y1, x2, y2]
        scores: Confidence scores [N]
        class_ids: Class IDs [N]
        iou_threshold: IoU threshold for NMS
        
    Returns:
        List of indices to keep
    """
    if len(boxes) == 0:
        return []
    
    # Convert to float64 for numerical stability
    boxes = np.asarray(boxes, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    class_ids = np.asarray(class_ids, dtype=np.int32)
    
    # Validate boxes - filter out invalid detections
    valid_mask = np.ones(len(boxes), dtype=bool)
    
    for i, box in enumerate(boxes):
        # Check for NaN or Inf
        if np.any(np.isnan(box)) or np.any(np.isinf(box)):
            valid_mask[i] = False
            continue
        
        # Check valid coordinates (x2 > x1, y2 > y1)
        if box[2] <= box[0] or box[3] <= box[1]:
            valid_mask[i] = False
            continue
        
        # Check reasonable bounds (within 10000x10000)
        if np.any(np.abs(box) > 10000):
            valid_mask[i] = False
            continue
    
    # Filter valid boxes only
    boxes = boxes[valid_mask]
    scores = scores[valid_mask]
    class_ids = class_ids[valid_mask]
    
    if len(boxes) == 0:
        return []
    
    # Sort by score (descending)
    indices = np.argsort(-scores)
    
    keep = []
    while len(indices) > 0:
        # Pick the box with highest score
        current = indices[0]
        keep.append(current)
        
        if len(indices) == 1:
            break
        
        # Get IoU with remaining boxes
        ious = compute_iou(boxes[current], boxes[indices[1:]])
        
        # Keep boxes with IoU below threshold (and same class)
        same_class = class_ids[indices[1:]] == class_ids[current]
        keep_indices = np.where((ious < iou_threshold) | ~same_class)[0]
        
        # Update indices (skip first element which we kept)
        indices = indices[keep_indices + 1]
    
    return keep