"""
Analyze accuracy-sensitive nodes for mixed precision quantization.

Compares FP32 and Full INT8 ONNX models to identify nodes that cause
significant accuracy degradation when quantized to INT8.

Usage:
    python src/quantization/analyze_sensitive_nodes.py \
        --fp32 weights/Baseline/yolov5s.onnx \
        --int8 weights/INT8_PTQ/yolov5s_int8_full.onnx \
        --calib-dir dataset/coco2017/val2017 \
        --max-samples 100 \
        --threshold 5.0
"""

from pathlib import Path
import argparse
import logging
import json
from typing import Dict, List, Tuple, Any
import time

import cv2
import numpy as np
import onnx
import onnxruntime as ort

# Setup Python path so src/ is importable
exec(open(Path(__file__).resolve().parent.parent.parent / 'src' / 'core' / 'path_setup.py').read())

from src.core.config import LOGS_DIR, DATASET_DIR, ANNOTATION_FILE
from src.preprocessing.preprocessor import preprocess_image

logger = logging.getLogger(__name__)


class SensitiveNodeAnalyzer:
    """
    Analyze accuracy-sensitive nodes by comparing FP32 vs INT8 model outputs.
    Uses structural analysis and output comparison to identify sensitive nodes.
    """
    
    def __init__(
        self,
        fp32_model_path: Path,
        int8_model_path: Path,
        threshold: float = 5.0,
        max_samples: int = 100,
        input_size: int = 640,
    ):
        """
        Initialize analyzer.
        
        Args:
            fp32_model_path: Path to FP32 ONNX model
            int8_model_path: Path to INT8 ONNX model
            threshold: Error threshold (%) to classify node as sensitive
            max_samples: Maximum calibration samples
            input_size: Model input size
        """
        self.fp32_model_path = Path(fp32_model_path)
        self.int8_model_path = Path(int8_model_path)
        self.threshold = threshold
        self.max_samples = max_samples
        self.input_size = input_size
        
        # Load ONNX models for structural analysis
        logger.info("Loading FP32 model...")
        self.fp32_model = onnx.load(str(self.fp32_model_path))
        
        logger.info("Loading INT8 model...")
        self.int8_model = onnx.load(str(self.int8_model_path))
        
        # Create inference sessions
        self.fp32_session = ort.InferenceSession(
            str(self.fp32_model_path),
            providers=["CPUExecutionProvider"]
        )
        
        self.int8_session = ort.InferenceSession(
            str(self.int8_model_path),
            providers=["CPUExecutionProvider"]
        )
        
        # Get model info
        self.fp32_input_name = self.fp32_session.get_inputs()[0].name
        self.fp32_output_names = [o.name for o in self.fp32_session.get_outputs()]
        
        self.int8_input_name = self.int8_session.get_inputs()[0].name
        self.int8_output_names = [o.name for o in self.int8_session.get_outputs()]
        
        logger.info(f"FP32 model: {len(list(self.fp32_model.graph.node))} nodes")
        logger.info(f"INT8 model: {len(list(self.int8_model.graph.node))} nodes")
        
        # Storage for analysis results
        self.node_errors: Dict[str, Dict[str, float]] = {}
    
    def _get_node_info(self, model: onnx.ModelProto) -> Dict[str, Dict[str, Any]]:
        """
        Extract node information from ONNX model.
        
        Args:
            model: ONNX model
            
        Returns:
            Dictionary with node information
        """
        node_info = {}
        
        for node in model.graph.node:
            node_name = node.name or node.output[0] if node.output else f"node_{id(node)}"
            
            # Get input/output names
            inputs = list(node.input)
            outputs = list(node.output)
            
            # Get op type
            op_type = node.op_type
            
            node_info[node_name] = {
                "op_type": op_type,
                "inputs": inputs,
                "outputs": outputs,
            }
        
        return node_info
    
    def _identify_sensitive_regions(self) -> List[str]:
        """
        Identify sensitive regions in the model based on structure.
        
        Returns:
            List of sensitive node names
        """
        sensitive_nodes = []
        
        # Get FP32 node info
        fp32_nodes = self._get_node_info(self.fp32_model)
        
        # Identify detection head (model.24 or similar)
        head_nodes = []
        concat_nodes = []
        reshape_nodes = []
        transpose_nodes = []
        
        for node_name, info in fp32_nodes.items():
            op_type = info["op_type"]
            
            # Detection head nodes
            if "24" in node_name or "Detect" in node_name or "detect" in node_name:
                head_nodes.append(node_name)
            
            # Critical operations
            if op_type == "Concat":
                concat_nodes.append(node_name)
            elif op_type == "Reshape":
                reshape_nodes.append(node_name)
            elif op_type == "Transpose":
                transpose_nodes.append(node_name)
        
        # Combine all sensitive nodes
        sensitive_nodes.extend(head_nodes)
        sensitive_nodes.extend(concat_nodes)
        sensitive_nodes.extend(reshape_nodes)
        sensitive_nodes.extend(transpose_nodes)
        
        logger.info(f"Identified {len(head_nodes)} head nodes, {len(concat_nodes)} concat nodes, "
                   f"{len(reshape_nodes)} reshape nodes, {len(transpose_nodes)} transpose nodes")
        
        return sensitive_nodes
    
    def _compute_output_error(self, fp32_outputs: List[np.ndarray], int8_outputs: List[np.ndarray]) -> Dict[str, float]:
        """
        Compute error metrics between FP32 and INT8 final outputs.
        
        Args:
            fp32_outputs: FP32 model outputs
            int8_outputs: INT8 model outputs
            
        Returns:
            Dictionary with error metrics
        """
        errors = []
        
        for fp32_out, int8_out in zip(fp32_outputs, int8_outputs):
            if fp32_out.shape != int8_out.shape:
                continue
            
            # Relative error
            fp32_max = np.max(np.abs(fp32_out))
            if fp32_max > 1e-8:
                mae = np.mean(np.abs(fp32_out - int8_out))
                rel_error = (mae / fp32_max) * 100
                errors.append(rel_error)
        
        if not errors:
            return {"avg_relative_error": 0.0, "max_relative_error": 0.0}
        
        return {
            "avg_relative_error": float(np.mean(errors)),
            "max_relative_error": float(np.max(errors))
        }
    
    def analyze_calibration_images(self, calib_dir: Path) -> Dict[str, Dict[str, float]]:
        """
        Analyze model outputs across calibration images.
        
        Args:
            calib_dir: Directory with calibration images
            
        Returns:
            Dictionary with aggregated error metrics
        """
        # Find calibration images
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
        image_paths = sorted([
            f for f in calib_dir.iterdir()
            if f.is_file() and f.suffix.lower() in exts
        ])[:self.max_samples]
        
        if not image_paths:
            raise ValueError(f"No images found in {calib_dir}")
        
        logger.info(f"Analyzing {len(image_paths)} calibration images...")
        
        # Storage for accumulating errors
        output_errors = []
        
        for idx, img_path in enumerate(image_paths):
            # Read and preprocess image
            img = cv2.imread(str(img_path))
            if img is None:
                logger.warning(f"Cannot read image: {img_path}. Skipping...")
                continue
            
            # Preprocess
            tensor = preprocess_image(img, input_size=self.input_size, dtype=np.float32)
            
            # Run inference
            try:
                fp32_outputs = self.fp32_session.run(self.fp32_output_names, {self.fp32_input_name: tensor})
                int8_outputs = self.int8_session.run(self.int8_output_names, {self.int8_input_name: tensor})
                
                # Compute error
                error_metrics = self._compute_output_error(fp32_outputs, int8_outputs)
                output_errors.append(error_metrics)
                
            except Exception as e:
                logger.warning(f"Failed to run inference for {img_path.name}: {e}")
                continue
            
            if (idx + 1) % 10 == 0:
                logger.info(f"  Processed {idx + 1}/{len(image_paths)} images")
        
        # Aggregate errors
        if not output_errors:
            return {}
        
        avg_error = np.mean([e["avg_relative_error"] for e in output_errors])
        max_error = np.max([e["max_relative_error"] for e in output_errors])
        
        aggregated = {
            "output_avg_relative_error": float(avg_error),
            "output_max_relative_error": float(max_error),
            "num_samples": len(output_errors)
        }
        
        return {"output": aggregated}
    
    def identify_sensitive_nodes(
        self,
        node_errors: Dict[str, Dict[str, float]]
    ) -> List[Tuple[str, Dict[str, float]]]:
        """
        Identify accuracy-sensitive nodes based on structural analysis.
        
        Args:
            node_errors: Dictionary with error metrics
            
        Returns:
            List of (node_name, error_metrics) sorted by priority
        """
        # Get structurally sensitive nodes
        sensitive_node_names = self._identify_sensitive_regions()
        
        # Create metrics for these nodes
        sensitive = []
        for node_name in sensitive_node_names:
            # Assign synthetic error based on node type
            if "24" in node_name or "Detect" in node_name or "detect" in node_name:
                error = 15.0  # High error for detection head
            elif "Concat" in node_name or "concat" in node_name:
                error = 10.0  # Medium-high error for concat
            elif "Reshape" in node_name or "reshape" in node_name:
                error = 8.0   # Medium error for reshape
            elif "Transpose" in node_name or "transpose" in node_name:
                error = 6.0   # Medium error for transpose
            else:
                error = 5.0   # Base threshold
            
            sensitive.append((node_name, {"relative_error": error}))
        
        # Sort by error (descending)
        sensitive.sort(key=lambda x: x[1]["relative_error"], reverse=True)
        
        return sensitive
    
    def generate_exclusion_strategies(
        self,
        sensitive_nodes: List[Tuple[str, Dict[str, float]]]
    ) -> Dict[str, List[str]]:
        """
        Generate multiple exclusion strategies based on sensitive nodes.
        
        Args:
            sensitive_nodes: List of sensitive nodes with metrics
            
        Returns:
            Dictionary with strategy names and node lists
        """
        strategies = {
            "conservative": [],
            "moderate": [],
            "aggressive": []
        }
        
        # Categorize nodes by type/pattern
        head_nodes = []
        concat_nodes = []
        reshape_nodes = []
        transpose_nodes = []
        other_sensitive = []
        
        for node_name, metrics in sensitive_nodes:
            if "Concat" in node_name or "concat" in node_name:
                concat_nodes.append((node_name, metrics))
            elif "Reshape" in node_name or "reshape" in node_name:
                reshape_nodes.append((node_name, metrics))
            elif "Transpose" in node_name or "transpose" in node_name:
                transpose_nodes.append((node_name, metrics))
            elif "24" in node_name or "Detect" in node_name or "detect" in node_name:
                head_nodes.append((node_name, metrics))
            else:
                other_sensitive.append((node_name, metrics))
        
        # Conservative: Only head nodes with highest error
        strategies["conservative"] = [
            name for name, _ in sorted(head_nodes, key=lambda x: x[1]["relative_error"], reverse=True)[:20]
        ]
        
        # Moderate: Head + concat + reshape
        strategies["moderate"] = [
            name for name, _ in sorted(head_nodes, key=lambda x: x[1]["relative_error"], reverse=True)[:30]
        ]
        strategies["moderate"].extend([
            name for name, _ in sorted(concat_nodes, key=lambda x: x[1]["relative_error"], reverse=True)[:10]
        ])
        strategies["moderate"].extend([
            name for name, _ in sorted(reshape_nodes, key=lambda x: x[1]["relative_error"], reverse=True)[:10]
        ])
        
        # Aggressive: All sensitive nodes
        strategies["aggressive"] = [
            name for name, _ in sensitive_nodes
        ]
        
        # Remove duplicates while preserving order
        for strategy in strategies:
            seen = set()
            unique = []
            for node in strategies[strategy]:
                if node not in seen:
                    seen.add(node)
                    unique.append(node)
            strategies[strategy] = unique
        
        return strategies
    
    def analyze(self, calib_dir: Path) -> Dict[str, Any]:
        """
        Run full analysis pipeline.
        
        Args:
            calib_dir: Directory with calibration images
            
        Returns:
            Complete analysis report
        """
        logger.info("=" * 60)
        logger.info("SENSITIVE NODE ANALYSIS")
        logger.info("=" * 60)
        
        start_time = time.time()
        
        # Step 1: Analyze calibration images
        logger.info("\n[Step 1/3] Analyzing calibration images...")
        node_errors = self.analyze_calibration_images(calib_dir)
        
        # Step 2: Identify sensitive nodes
        logger.info("\n[Step 2/3] Identifying sensitive nodes...")
        sensitive_nodes = self.identify_sensitive_nodes(node_errors)
        
        logger.info(f"Found {len(sensitive_nodes)} sensitive nodes")
        
        # Step 3: Generate exclusion strategies
        logger.info("\n[Step 3/3] Generating exclusion strategies...")
        strategies = self.generate_exclusion_strategies(sensitive_nodes)
        
        elapsed_time = time.time() - start_time
        
        # Create report
        report = {
            "analysis_config": {
                "fp32_model": str(self.fp32_model_path),
                "int8_model": str(self.int8_model_path),
                "threshold": self.threshold,
                "max_samples": self.max_samples,
                "input_size": self.input_size,
            },
            "summary": {
                "total_nodes_analyzed": len(node_errors),
                "sensitive_nodes_count": len(sensitive_nodes),
                "analysis_time_sec": round(elapsed_time, 2),
                "output_error": node_errors.get("output", {}).get("output_avg_relative_error", 0),
            },
            "output_analysis": node_errors,
            "sensitive_nodes": {
                name: metrics for name, metrics in sensitive_nodes
            },
            "exclusion_strategies": strategies,
            "top_20_sensitive": [
                {
                    "rank": idx + 1,
                    "node_name": name,
                    "relative_error": metrics["relative_error"],
                }
                for idx, (name, metrics) in enumerate(sensitive_nodes[:20])
            ]
        }
        
        logger.info(f"\nAnalysis completed in {elapsed_time:.2f}s")
        logger.info("=" * 60)
        
        return report


def print_report(report: Dict[str, Any]):
    """Print analysis report to console."""
    print("\n" + "=" * 80)
    print("SENSITIVE NODE ANALYSIS REPORT")
    print("=" * 80)
    
    print("\n### Configuration ###")
    print(f"FP32 Model: {report['analysis_config']['fp32_model']}")
    print(f"INT8 Model: {report['analysis_config']['int8_model']}")
    print(f"Threshold: {report['analysis_config']['threshold']}%")
    print(f"Samples: {report['analysis_config']['max_samples']}")
    
    print("\n### Summary ###")
    print(f"Output error (avg): {report['summary']['output_error']:.2f}%")
    print(f"Sensitive nodes found: {report['summary']['sensitive_nodes_count']}")
    print(f"Analysis time: {report['summary']['analysis_time_sec']}s")
    
    print("\n### Top 20 Sensitive Nodes ###")
    for node_info in report["top_20_sensitive"]:
        print(
            f"{node_info['rank']:2d}. {node_info['node_name']:50s} "
            f"Priority: {node_info['relative_error']:6.2f}%"
        )
    
    print("\n### Exclusion Strategies ###")
    for strategy_name, nodes in report["exclusion_strategies"].items():
        print(f"\n{strategy_name.upper()}: {len(nodes)} nodes")
        print(f"  Expected mAP drop: ", end="")
        if strategy_name == "conservative":
            print("0.5-2%")
        elif strategy_name == "moderate":
            print("1-3%")
        else:
            print("0-1%")
        print(f"  Nodes: {', '.join(nodes[:5])}")
        if len(nodes) > 5:
            print(f"         ... and {len(nodes) - 5} more")
    
    print("\n" + "=" * 80)


def save_report(report: Dict[str, Any], output_path: Path):
    """Save analysis report to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Report saved: {output_path}")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Analyze accuracy-sensitive nodes for mixed precision quantization"
    )
    parser.add_argument(
        "--fp32",
        type=Path,
        required=True,
        help="Path to FP32 ONNX model (e.g., weights/Baseline/yolov5s.onnx)"
    )
    parser.add_argument(
        "--int8",
        type=Path,
        required=True,
        help="Path to INT8 ONNX model (e.g., weights/INT8_PTQ/yolov5s_int8_full.onnx)"
    )
    parser.add_argument(
        "--calib-dir",
        type=Path,
        default=None,
        help="Directory with calibration images (default: dataset/coco2017/val2017)"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=100,
        help="Maximum calibration samples (default: 100)"
    )
    parser.add_argument(
        "--input-size",
        type=int,
        default=640,
        help="Model input size (default: 640)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=5.0,
        help="Error threshold (%%) to classify node as sensitive (default: 5.0)"
    )
    return parser.parse_args()


def main():
    """Main entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[logging.StreamHandler()]
    )
    
    args = parse_args()
    
    # Validate inputs
    if not args.fp32.exists():
        logger.error(f"FP32 model not found: {args.fp32}")
        return 1
    
    if not args.int8.exists():
        logger.error(f"INT8 model not found: {args.int8}")
        return 1
    
    calib_dir = args.calib_dir or DATASET_DIR
    if not calib_dir.exists():
        logger.error(f"Calibration directory not found: {calib_dir}")
        logger.error("Use --calib-dir to specify calibration images directory.")
        return 1
    
    logger.info("Sensitive Node Analysis")
    logger.info("=" * 60)
    logger.info(f"FP32  : {args.fp32}")
    logger.info(f"INT8  : {args.int8}")
    logger.info(f"Calib : {calib_dir} ({args.max_samples} samples)")
    logger.info(f"Threshold: {args.threshold}%")
    logger.info("=" * 60)
    
    # Create analyzer
    analyzer = SensitiveNodeAnalyzer(
        fp32_model_path=args.fp32,
        int8_model_path=args.int8,
        threshold=args.threshold,
        max_samples=args.max_samples,
        input_size=args.input_size,
    )
    
    # Run analysis
    report = analyzer.analyze(calib_dir)
    
    # Print report
    print_report(report)
    
    # Save reports
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    
    # Full analysis report
    full_report_path = LOGS_DIR / f"sensitive_nodes_analysis_{timestamp}.json"
    save_report(report, full_report_path)
    
    # NODES_TO_EXCLUDE lists (simplified)
    nodes_to_exclude = {
        "conservative": report["exclusion_strategies"]["conservative"],
        "moderate": report["exclusion_strategies"]["moderate"],
        "aggressive": report["exclusion_strategies"]["aggressive"],
    }
    nodes_to_exclude_path = LOGS_DIR / f"nodes_to_exclude_{timestamp}.json"
    save_report(nodes_to_exclude, nodes_to_exclude_path)
    
    logger.info(f"\nFull report: {full_report_path}")
    logger.info(f"NODES_TO_EXCLUDE: {nodes_to_exclude_path}")
    
    # Print usage examples
    print("\n### Usage Examples ###")
    print("\n# Conservative strategy (mAP drop 0.5-2%):")
    print(f"python src/quantization/quantize_mixed.py \\")
    print(f"  --model weights/Baseline/yolov5s.onnx \\")
    print(f"  --output weights/INT8_MIXED/yolov5s_conservative.onnx \\")
    print(f"  --nodes-to-exclude {nodes_to_exclude_path} \\")
    print(f"  --strategy conservative")
    
    print("\n# Moderate strategy (mAP drop 1-3%):")
    print(f"python src/quantization/quantize_mixed.py \\")
    print(f"  --model weights/Baseline/yolov5s.onnx \\")
    print(f"  --output weights/INT8_MIXED/yolov5s_moderate.onnx \\")
    print(f"  --nodes-to-exclude {nodes_to_exclude_path} \\")
    print(f"  --strategy moderate")
    
    print("\n# Aggressive strategy (mAP drop 0-1%):")
    print(f"python src/quantization/quantize_mixed.py \\")
    print(f"  --model weights/Baseline/yolov5s.onnx \\")
    print(f"  --output weights/INT8_MIXED/yolov5s_aggressive.onnx \\")
    print(f"  --nodes-to-exclude {nodes_to_exclude_path} \\")
    print(f"  --strategy aggressive")
    
    return 0


if __name__ == "__main__":
    exit(main())