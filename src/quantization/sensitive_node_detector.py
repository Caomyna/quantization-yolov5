"""
Hybrid Sensitivity Detection Algorithm for YOLOv5 Quantization
Implements 4-phase algorithm from docs/sensitive_node_detection_algorithm.md

Phase 1: Structural Analysis (~1s)
Phase 2: Activation Error Analysis - ALL nodes (~10min)
Phase 3: Sensitivity Classification (~1s)
Phase 4: Strategy Generation (~1s)

Output: logs/sensitive_node_detection_results.json
"""

import sys
from pathlib import Path
import time
import logging
import json
from typing import Dict, List, Optional

import onnx
import onnxruntime as ort
import numpy as np
from tqdm import tqdm

# Setup Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.core.config import LOGS_DIR, DATASET_DIR
from src.quantization.int8_ptq import CocoCalibrationDataReader

# CONFIGURATION 
FP32_MODEL = Path("weights/Baseline/yolov5s.onnx")
INT8_MODEL = Path("weights/INT8_PTQ/yolov5s_int8_full.onnx")
CALIB_DIR = Path("dataset/coco2017/val2017")
MAX_SAMPLES = 100
INPUT_SIZE = 640
RMSE_THRESHOLD = 0.05
COSINE_THRESHOLD = 0.98
OUTPUT_FILE = LOGS_DIR / "sensitive_node_detection_results.json"

# Setup logging
logger = logging.getLogger(__name__)

# PHASE 1: Structural Analysis

def structural_analysis(model: onnx.ModelProto) -> List[Dict]:
    """
    Phase 1: Identify candidate nodes based on YOLOv5 architecture.
    
    Pattern matching to find critical regions:
    - Priority 1.0: Detection head
    - Priority 0.9: Post-processing ops after Sigmoid
    - Priority 0.7: Concat (mixes different ranges)
    - Priority 0.5: Reshape/Transpose
    
    Args:
        model: ONNX model
        
    Returns:
        List of candidates with priority scores (~30 candidates)
    """
    candidates = []
    
    # Build node map for tracing
    node_map = {}
    for node in model.graph.node:
        for output in node.output:
            node_map[output] = node
    
    for node in model.graph.node:
        # Priority 1.0: Detection head
        if "24" in node.name or "Detect" in node.name:
            candidates.append({
                'name': node.name,
                'op_type': node.op_type,
                'priority': 1.0,
                'reason': 'detection_head'
            })
        
        # Priority 0.9: Post-processing ops (Mul/Add/Pow after Sigmoid)
        elif node.op_type in ['Mul', 'Add', 'Pow']:
            if is_after_sigmoid(node, node_map):
                candidates.append({
                    'name': node.name,
                    'op_type': node.op_type,
                    'priority': 0.9,
                    'reason': 'post_processing_after_sigmoid'
                })
        
        # Priority 0.7: Concat (mixes different ranges)
        elif node.op_type == 'Concat':
            candidates.append({
                'name': node.name,
                'op_type': node.op_type,
                'priority': 0.7,
                'reason': 'mixes_different_ranges'
            })
        
        # Priority 0.5: Reshape/Transpose
        elif node.op_type in ['Reshape', 'Transpose']:
            candidates.append({
                'name': node.name,
                'op_type': node.op_type,
                'priority': 0.5,
                'reason': 'shape_operations'
            })
    
    return candidates


def is_after_sigmoid(node: onnx.NodeProto, node_map: Dict) -> bool:
    """
    Check if node is after Sigmoid activation.
    
    Args:
        node: Current node
        node_map: Dictionary mapping tensor names to nodes
        
    Returns:
        True if any input comes from Sigmoid/Silu node
    """
    for input_name in node.input:
        if input_name in node_map:
            prev_node = node_map[input_name]
            if prev_node.op_type in ['Sigmoid', 'Silu', 'HardSigmoid']:
                return True
    return False


# PHASE 2: Activation Error Analysis

def get_all_intermediate_tensors(model: onnx.ModelProto) -> List[str]:
    """
    Get ALL intermediate tensor names from model.
    
    Args:
        model: ONNX model
        
    Returns:
        List of tensor names (with duplicates removed)
    """
    names = []
    for node in model.graph.node:
        for output in node.output:
            names.append(output)
    return list(dict.fromkeys(names))  # Remove duplicates while preserving order


def compute_tensor_metrics(fp32_tensor: np.ndarray, int8_tensor: np.ndarray) -> tuple:
    """
    Compute RMSE and Cosine similarity between tensors.
    
    Args:
        fp32_tensor: FP32 tensor
        int8_tensor: INT8 tensor
        
    Returns:
        Tuple of (rmse, cosine_similarity)
    """
    # RMSE
    mse = np.mean((fp32_tensor - int8_tensor) ** 2)
    rmse = np.sqrt(mse)
    
    # Cosine similarity
    fp32_flat = fp32_tensor.flatten()
    int8_flat = int8_tensor.flatten()
    
    norm_fp32 = np.linalg.norm(fp32_flat)
    norm_int8 = np.linalg.norm(int8_flat)
    
    if norm_fp32 > 1e-8 and norm_int8 > 1e-8:
        cosine = np.dot(fp32_flat, int8_flat) / (norm_fp32 * norm_int8)
    else:
        cosine = 1.0
    
    return rmse, cosine


def find_tensor_proto(model: onnx.ModelProto, tensor_name: str) -> Optional[onnx.ValueInfoProto]:
    """
    Find tensor info from model.
    
    Args:
        model: ONNX model
        tensor_name: Name of tensor to find
        
    Returns:
        Tensor proto or None
    """
    # Check value_info
    for value_info in model.graph.value_info:
        if value_info.name == tensor_name:
            return value_info
    
    # Check inputs
    for inp in model.graph.input:
        if inp.name == tensor_name:
            return inp
    
    # Check outputs
    for out in model.graph.output:
        if out.name == tensor_name:
            return out
    
    return None


def create_session_with_outputs(model_path: Path, output_names: List[str]) -> ort.InferenceSession:
    """
    Create ONNX Runtime session with specific outputs.
    
    Args:
        model_path: Path to ONNX model
        output_names: List of tensor names to expose as outputs
        
    Returns:
        ONNX Runtime inference session
    """
    model = onnx.load(str(model_path))
    
    # Clear existing outputs
    while len(model.graph.output) > 0:
        model.graph.output.pop()
    
    # Add requested outputs
    for tensor_name in output_names:
        tensor_proto = find_tensor_proto(model, tensor_name)
        if tensor_proto is not None:
            model.graph.output.append(tensor_proto)
    
    return ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])


def verify_tensor_alignment(fp32_session: ort.InferenceSession, int8_session: ort.InferenceSession) -> None:
    """
    Verify FP32 and INT8 have same output tensors.
    
    Args:
        fp32_session: FP32 ONNX Runtime session
        int8_session: INT8 ONNX Runtime session
    """
    fp32_names = set(o.name for o in fp32_session.get_outputs())
    int8_names = set(o.name for o in int8_session.get_outputs())
    
    missing_in_int8 = fp32_names - int8_names
    missing_in_fp32 = int8_names - fp32_names
    
    if missing_in_int8:
        logger.warning(f"Tensors in FP32 but not INT8: {missing_in_int8}")
    if missing_in_fp32:
        logger.warning(f"Tensors in INT8 but not FP32: {missing_in_fp32}")


def activation_error_analysis(
    fp32_path: Path,
    int8_path: Path,
    calib_reader: CocoCalibrationDataReader
) -> Dict:
    """
    Phase 2: Measure quantization error at ALL intermediate tensors.
    
    Args:
        fp32_path: Path to FP32 model
        int8_path: Path to INT8 model
        calib_reader: Calibration data reader
        
    Returns:
        Dictionary with metrics for all intermediate tensors
    """
    # Load models
    fp32_model = onnx.load(str(fp32_path))
    
    # Get ALL intermediate tensor names
    intermediate_names = get_all_intermediate_tensors(fp32_model)
    logger.info(f"Found {len(intermediate_names)} intermediate tensors")
    
    # Create sessions with ALL outputs
    logger.info("Creating inference sessions...")
    fp32_session = create_session_with_outputs(fp32_path, intermediate_names)
    int8_session = create_session_with_outputs(int8_path, intermediate_names)
    
    # Verify alignment
    verify_tensor_alignment(fp32_session, int8_session)
    
    # Get output names
    output_names = [o.name for o in fp32_session.get_outputs()]
    
    # Collect calibration samples
    calib_reader.rewind()
    samples = []
    while True:
        sample = calib_reader.get_next()
        if sample is None:
            break
        samples.append(sample)
    
    logger.info(f"Running inference on {len(samples)} calibration samples...")
    
    # Run inference with progress bar
    node_metrics = {}
    
    for i, sample in enumerate(tqdm(samples, desc="Processing samples")):
        try:
            fp32_outputs = fp32_session.run(None, sample)
            int8_outputs = int8_session.run(None, sample)
        except Exception as e:
            logger.warning(f"Inference failed at sample {i}: {e}")
            continue
        
        # Compare outputs
        for name, fp32_tensor, int8_tensor in zip(output_names, fp32_outputs, int8_outputs):
            if name not in node_metrics:
                node_metrics[name] = {'rmse_list': [], 'cosine_list': []}
            
            # Skip if shapes don't match
            if fp32_tensor.shape != int8_tensor.shape:
                continue
            
            # Compute metrics
            rmse, cosine = compute_tensor_metrics(fp32_tensor, int8_tensor)
            
            node_metrics[name]['rmse_list'].append(rmse)
            node_metrics[name]['cosine_list'].append(cosine)
    
    # Aggregate metrics
    result = {}
    for name, metrics in node_metrics.items():
        avg_rmse = np.mean(metrics['rmse_list']) if metrics['rmse_list'] else 0
        avg_cosine = np.mean(metrics['cosine_list']) if metrics['cosine_list'] else 1.0
        
        # Compute sensitivity score
        rmse_score = min(avg_rmse / 0.5, 1.0)  # Normalize to 0-1
        cosine_score = 1.0 - avg_cosine  # Invert: lower cosine = higher score
        sensitivity_score = 0.6 * rmse_score + 0.4 * cosine_score
        
        result[name] = {
            'rmse': float(avg_rmse),
            'cosine_similarity': float(avg_cosine),
            'sensitivity_score': float(sensitivity_score)
        }
    
    return result



# PHASE 3: Sensitivity Classification
def classify_sensitive_nodes(
    structural_candidates: List[Dict],
    activation_metrics: Dict,
    rmse_threshold: float = 0.05,
    cosine_threshold: float = 0.98
) -> List[Dict]:
    """
    Phase 3: Classify nodes using 3 rules.
    
    Classification Rules:
    1. priority >= 0.9 → structural_high_priority
    2. rmse > threshold OR cosine < threshold → high_activation_error
    3. priority >= 0.7 AND sensitivity > 0.3 → combined_medium
    
    Args:
        structural_candidates: List of structural candidates from Phase 1
        activation_metrics: Dictionary of activation metrics from Phase 2
        rmse_threshold: RMSE threshold for classification
        cosine_threshold: Cosine similarity threshold for classification
        
    Returns:
        List of sensitive nodes sorted by sensitivity_score (descending)
    """
    sensitive_nodes = []
    
    for candidate in structural_candidates:
        name = candidate['name']
        priority = candidate['priority']
        
        # Get activation metrics
        if name in activation_metrics:
            rmse = activation_metrics[name]['rmse']
            cosine = activation_metrics[name]['cosine_similarity']
            sensitivity_score = activation_metrics[name]['sensitivity_score']
        else:
            rmse = 0
            cosine = 1.0
            sensitivity_score = priority
        
        # Classification rules
        is_sensitive = False
        reason = None
        
        # Rule 1: High structural priority (detection head)
        if priority >= 0.9:
            is_sensitive = True
            reason = 'structural_high_priority'
        
        # Rule 2: High activation error
        elif rmse > rmse_threshold or cosine < cosine_threshold:
            is_sensitive = True
            reason = 'high_activation_error'
        
        # Rule 3: Medium structural + medium activation
        elif priority >= 0.7 and sensitivity_score > 0.3:
            is_sensitive = True
            reason = 'combined_medium'
        
        if is_sensitive:
            sensitive_nodes.append({
                'name': name,
                'op_type': candidate['op_type'],
                'priority': priority,
                'rmse': rmse,
                'cosine_similarity': cosine,
                'sensitivity_score': sensitivity_score,
                'reason': reason
            })
    
    # Sort by sensitivity score (descending)
    sensitive_nodes.sort(key=lambda x: x['sensitivity_score'], reverse=True)
    
    return sensitive_nodes

# PHASE 4: Strategy Generation
def generate_exclusion_strategies(sensitive_nodes: List[Dict]) -> Dict:
    """
    Phase 4: Generate 3 exclusion strategies.
    
    Strategies:
    - Conservative: Top 10 nodes with priority >= 0.9
    - Moderate: Top 20 nodes with sensitivity > 0.3
    - Aggressive: All sensitive nodes
    
    Args:
        sensitive_nodes: List of sensitive nodes from Phase 3
        
    Returns:
        Dictionary with 3 strategies
    """
    strategies = {}
    
    # Conservative: Only highest priority (detection head)
    strategies['conservative'] = [
        node['name'] for node in sensitive_nodes
        if node['priority'] >= 0.9
    ][:10]
    
    # Moderate: High sensitivity score
    strategies['moderate'] = [
        node['name'] for node in sensitive_nodes
        if node['sensitivity_score'] > 0.3
    ][:20]
    
    # Aggressive: All sensitive nodes
    strategies['aggressive'] = [
        node['name'] for node in sensitive_nodes
    ]
    
    return strategies


# Main Function
def main():
    """Main entry point."""
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[logging.StreamHandler()]
    )
    
    start_time = time.time()
    
    # Header
    logger.info("=" * 70)
    logger.info("HYBRID SENSITIVITY DETECTION - YOLOv5 QUANTIZATION")
    logger.info("=" * 70)
    logger.info(f"FP32: {FP32_MODEL}")
    logger.info(f"INT8: {INT8_MODEL}")
    logger.info(f"Calib: {CALIB_DIR} ({MAX_SAMPLES} samples)")
    logger.info(f"Thresholds: RMSE>{RMSE_THRESHOLD}, Cosine<{COSINE_THRESHOLD}")
    logger.info("=" * 70)
    
    # Load models
    logger.info("\nLoading ONNX models...")
    fp32_model = onnx.load(str(FP32_MODEL))
    int8_model = onnx.load(str(INT8_MODEL))
    
    # ========================================================================
    # PHASE 1: Structural Analysis
    # ========================================================================
    logger.info("\n[Phase 1/4] Structural Analysis")
    structural_candidates = structural_analysis(fp32_model)
    logger.info(f"  -> Found {len(structural_candidates)} candidate nodes")
    
    # Count by priority
    for priority in [1.0, 0.9, 0.7, 0.5]:
        count = sum(1 for c in structural_candidates if c['priority'] == priority)
        if count > 0:
            logger.info(f"  -> Priority {priority}: {count} nodes")
    
    # ========================================================================
    # PHASE 2: Activation Error Analysis
    # ========================================================================
    logger.info("\n[Phase 2/4] Activation Error Analysis")
    calib_reader = CocoCalibrationDataReader(
        dataset_dir=CALIB_DIR,
        input_size=INPUT_SIZE,
        max_samples=MAX_SAMPLES,
        input_name=fp32_model.graph.input[0].name
    )
    
    activation_metrics = activation_error_analysis(FP32_MODEL, INT8_MODEL, calib_reader)
    logger.info(f"  -> Analyzed {len(activation_metrics)} intermediate tensors")
    
    # ========================================================================
    # PHASE 3: Sensitivity Classification
    # ========================================================================
    logger.info("\n[Phase 3/4] Sensitivity Classification")
    sensitive_nodes = classify_sensitive_nodes(
        structural_candidates,
        activation_metrics,
        RMSE_THRESHOLD,
        COSINE_THRESHOLD
    )
    logger.info(f"  -> Found {len(sensitive_nodes)} sensitive nodes")
    
    # Count by reason
    reasons = {}
    for node in sensitive_nodes:
        reason = node['reason']
        reasons[reason] = reasons.get(reason, 0) + 1
    for reason, count in reasons.items():
        logger.info(f"  -> {reason}: {count} nodes")
    
    # ========================================================================
    # PHASE 4: Strategy Generation
    # ========================================================================
    logger.info("\n[Phase 4/4] Strategy Generation")
    strategies = generate_exclusion_strategies(sensitive_nodes)
    for name, nodes in strategies.items():
        logger.info(f"  -> {name}: {len(nodes)} nodes")
    
    # Calculate execution time
    execution_time = time.time() - start_time
    
    # ========================================================================
    # Print Summary
    # ========================================================================
    print("\n" + "=" * 80)
    print("SENSITIVE NODE DETECTION RESULTS")
    print("=" * 80)
    print(f"\nTotal nodes analyzed: {len(activation_metrics)}")
    print(f"Sensitive nodes found: {len(sensitive_nodes)}")
    print(f"Execution time: {execution_time:.1f}s")
    
    print("\n### Top 10 Sensitive Nodes ###")
    for i, node in enumerate(sensitive_nodes[:10], 1):
        print(f"{i:2d}. {node['name']:50s} score={node['sensitivity_score']:.3f} "
              f"(RMSE={node['rmse']:.6f}, Cosine={node['cosine_similarity']:.6f})")
    
    # ========================================================================
    # Save Results
    # ========================================================================
    results = {
        'config': {
            'fp32_model': str(FP32_MODEL),
            'int8_model': str(INT8_MODEL),
            'calib_dir': str(CALIB_DIR),
            'max_samples': MAX_SAMPLES,
            'input_size': INPUT_SIZE,
            'rmse_threshold': RMSE_THRESHOLD,
            'cosine_threshold': COSINE_THRESHOLD
        },
        'phase1_structural': {
            'total_candidates': len(structural_candidates),
            'candidates': structural_candidates
        },
        'phase2_activation': {
            'total_tensors': len(activation_metrics),
            'metrics': activation_metrics
        },
        'phase3_classification': {
            'total_sensitive': len(sensitive_nodes),
            'sensitive_nodes': sensitive_nodes
        },
        'phase4_strategies': strategies,
        'summary': {
            'total_nodes_analyzed': len(activation_metrics),
            'sensitive_nodes_found': len(sensitive_nodes),
            'execution_time_seconds': round(execution_time, 1)
        }
    }
    
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "=" * 80)
    logger.info(f"Results saved: {OUTPUT_FILE}")
    print("=" * 80)
    
    return 0


if __name__ == "__main__":
    exit(main())