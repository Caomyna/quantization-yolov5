"""
FP32 → FP16 quantization for ONNX models.

Usage:
    python src/quantization/fp16.py --model weights/<model_name>.onnx
    python src/quantization/fp16.py --model weights/<model_name>.onnx --output weights/<model_name>_fp16.onnx
"""

from pathlib import Path
import argparse
import logging

# Setup Python path so src/ is importable
exec(open(Path(__file__).resolve().parent.parent.parent / 'src' / 'core' / 'path_setup.py').read())

import onnx
from onnx import TensorProto
from onnxconverter_common.float16 import convert_float_to_float16

from src.core.config import DATASET_DIR, ANNOTATION_FILE, REPORTS_DIR, LOGS_DIR
from src.benchmarking.benchmark import BenchmarkEngine, load_test_images, compare_benchmarks
from src.benchmarking.reporter import save_benchmark_results, save_benchmark_excel
from src.evaluation.evaluator import EvaluationEngine
from src.evaluation.reporter import save_evaluation_results, save_evaluation_excel

logger = logging.getLogger(__name__)


def load_model(path: Path) -> onnx.ModelProto:
    """Load ONNX model from file."""
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    logger.info(f"Loaded: {path} ({path.stat().st_size / 1024**2:.2f} MB)")
    return onnx.load(str(path))


def convert_to_fp16(model: onnx.ModelProto) -> onnx.ModelProto:
    """Convert FP32 model to FP16."""
    # Convert all weights and activations to FP16
    fp16_model = convert_float_to_float16(
        model, 
        keep_io_types=False, 
        check_fp16_ready=False,
        
    )

    fp16_model = onnx.shape_inference.infer_shapes(fp16_model)
    logger.info("Converted to FP16 (fixed Cast nodes)")
    return fp16_model


def fix_yolov5_fp16_graph(model: onnx.ModelProto) -> onnx.ModelProto:
    """
    Fix YOLOv5 graph for Full FP16 compliance.
    Fix Cast node 'to' attributes AND fix output type info of Upsample/Resize nodes.
    """
    print("Fixing YOLOv5 graph attributes for Full FP16 compliance...")
    fixed_cast = 0
    fixed_upsample = 0
    fixed_outputs = 0 
    
    # 1. Fix Cast node 'to' attributes
    for node in model.graph.node:
        if node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == TensorProto.FLOAT:
                    attr.i = TensorProto.FLOAT16
                    fixed_cast += 1

    # 2. Fix data type info (Value Info) of intermediate tensors in graph
    # This forces the actual output of Upsample/Resize nodes to be Float16
    for value_info in model.graph.value_info:
        # Find output tensors related to upsample or resize
        if "upsample" in value_info.name or "resize" in value_info.name:
            type_proto = value_info.type
            if type_proto.HasField("tensor_type"):
                # If data type is still FLOAT (1)
                if type_proto.tensor_type.elem_type == TensorProto.FLOAT:
                    type_proto.tensor_type.elem_type = TensorProto.FLOAT16  # Change to FLOAT16 (10)
                    fixed_upsample += 1

    # 3. Fix graph.output 
    for output in model.graph.output:
        type_proto = output.type
        if type_proto.HasField("tensor_type"):
            if type_proto.tensor_type.elem_type == TensorProto.FLOAT:
                type_proto.tensor_type.elem_type = TensorProto.FLOAT16
                fixed_outputs += 1  
                    
    print(f"Graph Fixer Applied: Fixed {fixed_cast} Cast nodes and {fixed_upsample} Upsample/Resize tensors, {fixed_outputs} outputs.")
    return model


def create_fp16_model_path(input_path: Path) -> Path:
    """Create output path for FP16 model."""
    return input_path.parent / f"{input_path.stem}_fp16.onnx"


def save_model(model: onnx.ModelProto, path: Path):
    """Save ONNX model to file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    logger.info(f"Saved: {path} ({path.stat().st_size / 1024**2:.2f} MB)")


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = argparse.ArgumentParser(description="Quantize FP32 ONNX model to FP16")
    parser.add_argument("--model", type=Path, required=True, help="Path to FP32 ONNX model")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output path (default: <model>_fp16.onnx)")
    args = parser.parse_args()

    if not args.model.exists():
        logger.error(f"Model not found: {args.model}")
        return 1

    output_path = args.output or create_fp16_model_path(args.model)

    # Pipeline
    logger.info("Quantize FP32 → FP16")
    logger.info("=" * 55)

    # Step 1: Load FP32 model
    logger.info("\n[Step 1/8] Loading FP32 model")
    model = load_model(args.model)

    # Step 2: Validate FP32 model
    logger.info("\n[Step 2/8] Validating FP32 model")
    try:
        onnx.checker.check_model(model)
        logger.info("FP32 model is valid")
    except onnx.checker.ValidationError as e:
        logger.error(f"FP32 model validation failed: {e}")
        raise ValueError(f"Invalid FP32 model: {e}")

    # Step 3: Convert to FP16
    logger.info("\n[Step 3/8] Converting to FP16")
    fp16_model = convert_to_fp16(model)
    # Apply the fix
    fp16_model = fix_yolov5_fp16_graph(fp16_model)

    # Step 4: Validate FP16 model
    logger.info("\n[Step 4/8] Validating FP16 model")
    try:
        onnx.checker.check_model(fp16_model)
        logger.info("FP16 model is valid")
    except onnx.checker.ValidationError as e:
        logger.error(f"FP16 model validation failed: {e}")
        raise ValueError(f"Invalid FP16 model: {e}")

    # Step 5: Save FP16 model
    logger.info("\n[Step 5/8] Saving FP16 model")
    save_model(fp16_model, output_path)

    # Size comparison
    fp32_mb = args.model.stat().st_size / 1024**2
    fp16_mb = output_path.stat().st_size / 1024**2
    size_reduction = (1 - fp16_mb / fp32_mb) * 100
    logger.info(f"Size: {fp32_mb:.2f} MB → {fp16_mb:.2f} MB (-{size_reduction:.1f}%)")

    # Step 6: Benchmark FP32 vs FP16
    logger.info("\n[Step 6/8] Benchmarking FP32 vs FP16")
    logger.info("Loading test images...")
    images = load_test_images(DATASET_DIR, ANNOTATION_FILE, max_images=1000)
    logger.info(f"Loaded {len(images)} images")

    logger.info("Benchmarking FP32...")
    metrics_fp32 = BenchmarkEngine(args.model, "FP32").benchmark(images, warmup=10, iterations=100)

    logger.info("Benchmarking FP16...")
    metrics_fp16 = BenchmarkEngine(output_path, "FP16").benchmark(images, warmup=10, iterations=100)

    benchmark_cmp = compare_benchmarks(metrics_fp32, metrics_fp16)
    logger.info(f"Latency: {metrics_fp32.avg_latency_ms:.2f}ms → {metrics_fp16.avg_latency_ms:.2f}ms "
                f"({benchmark_cmp['latency_speedup']:.2f}x, {benchmark_cmp['latency_reduction_pct']:.1f}%)")
    logger.info(f"Throughput: {metrics_fp32.throughput_fps:.1f} FPS → {metrics_fp16.throughput_fps:.1f} FPS")
    logger.info(f"Peak memory: {metrics_fp32.peak_memory_mb:.1f} MB → {metrics_fp16.peak_memory_mb:.1f} MB")

    # Save benchmark results (JSON + Excel)
    benchmark_json_path = LOGS_DIR / f"{args.model.stem}_fp16_benchmark.json"
    save_benchmark_results(metrics_fp32, metrics_fp16, benchmark_cmp, benchmark_json_path)
    logger.info(f"Benchmark JSON saved: {benchmark_json_path}")

    benchmark_excel_path = REPORTS_DIR / f"{args.model.stem}_fp16_benchmark.xlsx"
    save_benchmark_excel([{
        "model_name": args.model.stem,
        "fp32": metrics_fp32,
        "fp16": metrics_fp16,
        "comparison_fp16": benchmark_cmp,
    }], benchmark_excel_path)
    logger.info(f"Benchmark Excel saved: {benchmark_excel_path}")

    # Step 7: Evaluate FP32 vs FP16
    logger.info("\n[Step 7/8] Evaluating FP32 vs FP16 (COCO mAP)")
    logger.info("Evaluating FP32...")
    eval_fp32 = EvaluationEngine(args.model, "FP32", DATASET_DIR, ANNOTATION_FILE, max_images=1000).evaluate()

    logger.info("Evaluating FP16...")
    eval_fp16 = EvaluationEngine(output_path, "FP16", DATASET_DIR, ANNOTATION_FILE, max_images=1000).evaluate()

    # Save evaluation results (JSON + Excel)
    eval_json_path = LOGS_DIR / f"{args.model.stem}_fp16_evaluation.json"
    save_evaluation_results({
        "model_name": args.model.stem,
        "fp32_eval": eval_fp32,
        "fp16_eval": eval_fp16,
    }, eval_json_path)
    logger.info(f"Evaluation JSON saved: {eval_json_path}")

    eval_excel_path = REPORTS_DIR / f"{args.model.stem}_fp16_evaluation.xlsx"
    save_evaluation_excel([{
        "model_name": args.model.stem,
        "fp32_eval": eval_fp32,
        "fp16_eval": eval_fp16,
    }], eval_excel_path)
    logger.info(f"Evaluation Excel saved: {eval_excel_path}")

    # Step 8: Compare results
    logger.info("\n[Step 8/8] Results Summary")
    logger.info("=" * 55)

    fp32_map50 = eval_fp32["metrics"]["map50"]
    fp16_map50 = eval_fp16["metrics"]["map50"]
    map50_drop = fp32_map50 - fp16_map50
    map50_drop_pct = (map50_drop / fp32_map50 * 100) if fp32_map50 > 0 else 0

    fp32_map50_95 = eval_fp32["metrics"]["map50_95"]
    fp16_map50_95 = eval_fp16["metrics"]["map50_95"]

    print()
    print(f"{'Metric':<25} {'FP32':<12} {'FP16':<12} {'Change':<12}")
    print("-" * 61)
    print(f"{'Size (MB)':<25} {fp32_mb:<12.2f} {fp16_mb:<12.2f} {-size_reduction:<11.1f}%")
    print(f"{'Avg Latency (ms)':<25} {metrics_fp32.avg_latency_ms:<12.2f} {metrics_fp16.avg_latency_ms:<12.2f} {benchmark_cmp['latency_speedup']:<11.2f}x")
    print(f"{'Throughput (FPS)':<25} {metrics_fp32.throughput_fps:<12.1f} {metrics_fp16.throughput_fps:<12.1f} {metrics_fp16.throughput_fps - metrics_fp32.throughput_fps:<+11.1f}")
    print(f"{'mAP@0.50':<25} {fp32_map50:<12.4f} {fp16_map50:<12.4f} {map50_drop:<+11.4f}")
    print(f"{'mAP@0.50:0.95':<25} {fp32_map50_95:<12.4f} {fp16_map50_95:<12.4f} {fp32_map50_95 - fp16_map50_95:<+11.4f}")

    # Target check
    print()
    if map50_drop_pct <= 2.0:
        logger.info(f"PASS: Accuracy drop {map50_drop_pct:.2f}% ≤ 2% target")
    else:
        logger.warning(f"FAIL: Accuracy drop {map50_drop_pct:.2f}% exceeds 2% target!")

    logger.info("=" * 55)
    logger.info("FP16 quantization complete.")
    logger.info("=" * 55)

    return 0

if __name__ == "__main__":
    exit(main())