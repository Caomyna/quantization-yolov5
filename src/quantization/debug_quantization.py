"""
Sử dụng OnnxQuantizationDebugger để xác định nodes nhạy cảm.

Yêu cầu:
- FP32 model và INT8 model đã có sẵn
- OnnxQuantizationDebugger từ onnxruntime.quantization

Usage:
    python src/quantization/debug_quantization.py \
        --fp32 weights/Baseline/yolov5s.onnx \
        --int8 weights/INT8_PTQ/yolov5s_int8_full.onnx \
        --calib-dir dataset/coco2017/val2017 \
        --max-samples 100
"""

from pathlib import Path
import argparse
import logging
import json
from typing import Dict

import onnx
import onnxruntime as ort
import numpy as np

# Setup Python path
exec(open(Path(__file__).resolve().parent.parent.parent / 'src' / 'core' / 'path_setup.py').read())

from src.core.config import LOGS_DIR, DATASET_DIR
from src.quantization.int8_ptq import CocoCalibrationDataReader

logger = logging.getLogger(__name__)


def main():
    """Main entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[logging.StreamHandler()]
    )
    
    parser = argparse.ArgumentParser(
        description="Use OnnxQuantizationDebugger to find sensitive nodes"
    )
    parser.add_argument(
        "--fp32",
        type=Path,
        required=True,
        help="Path to FP32 ONNX model"
    )
    parser.add_argument(
        "--int8",
        type=Path,
        required=True,
        help="Path to INT8 ONNX model"
    )
    parser.add_argument(
        "--calib-dir",
        type=Path,
        default=None,
        help="Calibration images directory"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=100,
        help="Max calibration samples"
    )
    parser.add_argument(
        "--rmse-threshold",
        type=float,
        default=0.05,
        help="RMSE threshold (default: 0.05)"
    )
    parser.add_argument(
        "--cosine-threshold",
        type=float,
        default=0.98,
        help="Cosine similarity threshold (default: 0.98)"
    )
    
    args = parser.parse_args()
    
    # Validate
    if not args.fp32.exists():
        logger.error(f"FP32 model not found: {args.fp32}")
        return 1
    
    if not args.int8.exists():
        logger.error(f"INT8 model not found: {args.int8}")
        return 1
    
    calib_dir = args.calib_dir or DATASET_DIR
    if not calib_dir.exists():
        logger.error(f"Calibration directory not found: {calib_dir}")
        return 1
    
    logger.info("=" * 60)
    logger.info("OnnxQuantizationDebugger - Sensitive Node Analysis")
    logger.info("=" * 60)
    logger.info(f"FP32: {args.fp32}")
    logger.info(f"INT8: {args.int8}")
    logger.info(f"Calib: {calib_dir} ({args.max_samples} samples)")
    logger.info(f"Thresholds: RMSE>{args.rmse_threshold}, Cosine<{args.cosine_threshold}")
    logger.info("=" * 60)
    
    # Create calibration reader
    logger.info("\n[1/3] Preparing calibration data...")
    calib_reader = CocoCalibrationDataReader(
        dataset_dir=calib_dir,
        input_size=640,
        max_samples=args.max_samples,
        input_name="images"
    )
    
    # Run manual debugger (since OnnxQuantizationDebugger not available)
    logger.info("\n[2/3] Running quantization debugger...")
    node_summary = run_manual_debugger(args.fp32, args.int8, calib_reader)
    
    logger.info(f"Analyzed {len(node_summary)} nodes")
    
    # Analyze sensitivity
    logger.info("\n[3/3] Analyzing sensitivity...")
    nodes_to_exclude = []
    node_metrics = {}
    
    for node_name, metrics in node_summary.items():
        rmse = metrics.get('rmse', 0)
        cosine = metrics.get('cosine_similarity', 1)
        
        node_metrics[node_name] = {
            'rmse': float(rmse),
            'cosine_similarity': float(cosine)
        }
        
        if rmse > args.rmse_threshold or cosine < args.cosine_threshold:
            nodes_to_exclude.append(node_name)
            logger.info(
                f"Sensitive: {node_name:50s} | "
                f"RMSE: {rmse:.6f} | Cosine: {cosine:.6f}"
            )
    
    # Sort by RMSE
    nodes_to_exclude.sort(
        key=lambda n: node_metrics[n]['rmse'],
        reverse=True
    )
    
    # Print summary
    print("\n" + "=" * 80)
    print("QUANTIZATION DEBUGGER RESULTS")
    print("=" * 80)
    print(f"\nTotal nodes analyzed: {len(node_summary)}")
    print(f"Sensitive nodes found: {len(nodes_to_exclude)}")
    print(f"Thresholds: RMSE > {args.rmse_threshold}, Cosine < {args.cosine_threshold}")
    
    print("\n### Top 20 Sensitive Nodes ###")
    for i, node in enumerate(nodes_to_exclude[:20], 1):
        m = node_metrics[node]
        print(f"{i:2d}. {node:50s} RMSE={m['rmse']:.6f} Cosine={m['cosine_similarity']:.6f}")
    
    # Generate strategies
    strategies = {
        "conservative": nodes_to_exclude[:10],
        "moderate": nodes_to_exclude[:20],
        "aggressive": nodes_to_exclude
    }
    
    print("\n### Exclusion Strategies ###")
    for strategy_name, nodes in strategies.items():
        print(f"\n{strategy_name.upper()}: {len(nodes)} nodes")
        print(f"  {', '.join(nodes[:5])}")
        if len(nodes) > 5:
            print(f"  ... and {len(nodes) - 5} more")
    
    # Save results
    timestamp = Path(__file__).stem
    
    # Full metrics
    metrics_path = LOGS_DIR / f"debug_metrics_{timestamp}.json"
    with open(metrics_path, 'w') as f:
        json.dump(node_metrics, f, indent=2)
    logger.info(f"\nMetrics saved: {metrics_path}")
    
    # NODES_TO_EXCLUDE
    nodes_path = LOGS_DIR / f"nodes_to_exclude_{timestamp}.json"
    with open(nodes_path, 'w') as f:
        json.dump(strategies, f, indent=2)
    logger.info(f"NODES_TO_EXCLUDE saved: {nodes_path}")
    
    print("\n" + "=" * 80)
    
    return 0


def run_manual_debugger(
    fp32_path: Path,
    int8_path: Path,
    calib_reader
) -> Dict:
    """
    Manual implementation of quantization debugger.
    Extracts intermediate outputs and compares FP32 vs INT8.
    
    Args:
        fp32_path: FP32 model path
        int8_path: INT8 model path
        calib_reader: Calibration data reader
        
    Returns:
        Dictionary with node metrics
    """
    
    # Load ONNX models
    logger.info("Loading ONNX models...")
    fp32_model = onnx.load(str(fp32_path))
    int8_model = onnx.load(str(int8_path))
    
    # Get all intermediate tensor names from FP32 model
    intermediate_names = []
    for node in fp32_model.graph.node:
        for output in node.output:
            intermediate_names.append(output)
    
    # Remove duplicates
    intermediate_names = list(dict.fromkeys(intermediate_names))
    
    logger.info(f"Found {len(intermediate_names)} intermediate tensors")
    
    # Create modified models with all intermediates as outputs
    def create_session_with_outputs(model_path, output_names):
        """Create ONNX Runtime session with specific outputs."""
        model = onnx.load(str(model_path))
        
        # Clear existing outputs
        while len(model.graph.output) > 0:
            model.graph.output.pop()
        
        # Add requested outputs
        for tensor_name in output_names:
            # Find tensor info
            tensor_proto = None
            for value_info in model.graph.value_info:
                if value_info.name == tensor_name:
                    tensor_proto = value_info
                    break
            
            if tensor_proto is None:
                # Check inputs
                for inp in model.graph.input:
                    if inp.name == tensor_name:
                        tensor_proto = inp
                        break
            
            if tensor_proto is None:
                # Check outputs
                for out in model.graph.output:
                    if out.name == tensor_name:
                        tensor_proto = out
                        break
            
            if tensor_proto is not None:
                model.graph.output.append(tensor_proto)
        
        return ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    
    # Create sessions
    logger.info("Creating inference sessions...")
    fp32_session = create_session_with_outputs(fp32_path, intermediate_names[:50])  # Test first 50
    int8_session = create_session_with_outputs(int8_path, intermediate_names[:50])
    
    # Get output names
    fp32_output_names = [o.name for o in fp32_session.get_outputs()]
    
    # Collect metrics
    node_metrics = {}
    calib_reader.rewind()
    
    logger.info("Running inference and comparing outputs...")
    sample_count = 0
    
    while True:
        # Get next sample
        sample = calib_reader.get_next()
        if sample is None:
            break
        
        # Run inference
        try:
            fp32_outputs = fp32_session.run(None, sample)
            int8_outputs = int8_session.run(None, sample)
        except Exception as e:
            logger.warning(f"Inference failed: {e}")
            continue
        
        # Compare outputs
        for name, fp32_tensor, int8_tensor in zip(fp32_output_names, fp32_outputs, int8_outputs):
            if name not in node_metrics:
                node_metrics[name] = {
                    'rmse_list': [],
                    'cosine_list': []
                }
            
            # Skip if shapes don't match
            if fp32_tensor.shape != int8_tensor.shape:
                continue
            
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
            
            node_metrics[name]['rmse_list'].append(rmse)
            node_metrics[name]['cosine_list'].append(cosine)
        
        sample_count += 1
        if sample_count % 10 == 0:
            logger.info(f"  Processed {sample_count} samples")
    
    # Aggregate metrics
    result = {}
    for name, metrics in node_metrics.items():
        avg_rmse = np.mean(metrics['rmse_list']) if metrics['rmse_list'] else 0
        avg_cosine = np.mean(metrics['cosine_list']) if metrics['cosine_list'] else 1.0
        
        result[name] = {
            'rmse': float(avg_rmse),
            'cosine_similarity': float(avg_cosine)
        }
    
    logger.info(f"Completed analysis on {sample_count} samples")
    
    return result


if __name__ == "__main__":
    exit(main())
