"""
INT8 Post-Training Quantization (PTQ) for ONNX models.
Uses ONNX Runtime quantization with calibration data from COCO dataset.

Usage:
    python src/quantization/int8_ptq.py --model weights/Baseline/best_decoded.onnx --output weights/INT8_PTQ/best_decoded.onnx
"""

from pathlib import Path

# Setup Python path so src/ is importable
exec(open(Path(__file__).resolve().parent.parent.parent / 'src' / 'core' / 'path_setup.py').read())

import argparse
import logging
from typing import Optional, List
import json
import cv2
import numpy as np
import onnx
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType

from src.core.config import LOGS_DIR, DATASET_DIR, ANNOTATION_FILE, REPORTS_DIR
from src.preprocessing.preprocessor import preprocess_image
from src.benchmarking.benchmark import BenchmarkEngine, load_test_images, compare_benchmarks
from src.benchmarking.reporter import save_benchmark_results, save_benchmark_excel
from src.evaluation.evaluator import EvaluationEngine
from src.evaluation.reporter import save_evaluation_results, save_evaluation_excel

logger = logging.getLogger(__name__)

NODES_TO_EXCLUDE = [
    "node_conv2d_24",
      "node_Sigmoid_24",
      "node_silu_24",
      "node_silu",
      "node_silu_1",
      "node_silu_2",
      "node_silu_5",
      "node_silu_3",
      "node_silu_4",
      "node_silu_6",
      "node_silu_7",
      "node_silu_8",
      "node_silu_13",
      "node_silu_9",
      "node_silu_10",
      "node_silu_11",
      "node_silu_12",
      "node_silu_14",
      "node_silu_15",
      "node_silu_16",
      "node_silu_23",
      "node_silu_17",
      "node_silu_18",
      "node_silu_19",
      "node_silu_20",
      "node_silu_21",
      "node_silu_22",
      "node_silu_25",
      "node_silu_26",
      "node_silu_29",
      "node_silu_27",
      "node_silu_28",
      "node_silu_30",
      "node_silu_31",
      "node_silu_32",
      "node_silu_33",
      "node_silu_34",
      "node_silu_37",
      "node_silu_35",
      "node_silu_36",
      "node_silu_38",
      "node_silu_39",
      "node_silu_40",
      "node_silu_43",
      "node_silu_41",
      "node_silu_42",
      "node_silu_44",
      "node_silu_45",
      "node_silu_46",
      "node_silu_49",
      "node_silu_47",
      "node_silu_48",
      "node_silu_50",
      "node_silu_51",
      "node_silu_52",
      "node_silu_55",
      "node_silu_53",
      "node_silu_54",
      "node_silu_56",
      "node_cat",
      "node_cat_1",
      "node_cat_2",
      "node_cat_3",
      "node_cat_4",
      "node_cat_5",
      "node_cat_6",
      "node_cat_7",
      "node_cat_8",
      "node_cat_9",
      "node_cat_13",
      "node_cat_10",
      "node_cat_11",
      "node_cat_14",
      "node_cat_12",
      "node_cat_15",
      "node_cat_16"
    ]


class CocoCalibrationDataReader(CalibrationDataReader):
    """
    Calibration data reader using COCO dataset images.
    Reads images from dataset directory and preprocesses them.
    Optimized: Preloads images into memory to avoid repeated disk I/O.
    """
    
    def __init__(
        self,
        dataset_dir: Path,
        input_size: int = 640,
        max_samples: int = 1000,
        input_name: str = "images"
    ):
        """
        Initialize calibration data reader.
        
        Args:
            dataset_dir: Directory containing calibration images
            input_size: Model input size (default: 640)
            max_samples: Maximum number of calibration samples (default: 1000)
            input_name: ONNX model input node name
        """
        self.dataset_dir = Path(dataset_dir)
        self.input_size = input_size
        self.max_samples = max_samples
        self.input_name = input_name
        
        # Find all images
        logger.info("Finding calibration images...")
        self.image_paths = self._find_images()        
        self.current_index = 0
        
        logger.info(f"Calibration data ready: {len(self.image_paths)} images from {dataset_dir}")
    
    def _find_images(self) -> List[Path]:
        """Find all image files in dataset directory (optimized: scan once)."""
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

        if not self.dataset_dir.exists():
            raise FileNotFoundError(f"Directory not found: {self.dataset_dir}")
        
        # Scan directory ONCE (instead of 12 times with glob)
        # try:
        #     all_files = list(self.dataset_dir.iterdir())
        # except Exception as e:
        #     raise ValueError(f"Cannot read directory {self.dataset_dir}: {e}")
        
        # Filter by extension
        images = sorted([
            f for f in self.dataset_dir.iterdir()
            if f.is_file() and f.suffix.lower() in exts
        ])
        
        if not images:
            raise ValueError(f"No images found in {self.dataset_dir}")
        
        # Limit to max_samples
        if len(images) > self.max_samples:
            images = images[:self.max_samples]
        
        return images
    
    
    def get_next(self) -> Optional[dict]:
        """
        Get next calibration sample.
        
        Returns:
            Dictionary with input name and preprocessed tensor
        """
        while self.current_index < len(self.image_paths):
            img_path = self.image_paths[self.current_index]
            
            self.current_index += 1
            
            # Read image from disk on-the-fly
            img = cv2.imread(str(img_path))
            if img is None:
                logger.warning(f"Cannot read image: {img_path}. Skipping...")
                continue  # Move to the next image in the loop
            
            # Preprocess the successfully read image
            tensor = preprocess_image(img, input_size=self.input_size)
            return {self.input_name: tensor}
            
        # Return None to signal ONNX Runtime that calibration data is exhausted
        return None
    
    def rewind(self):
        """Reset iterator to beginning."""
        self.current_index = 0


def load_model(path: Path) -> onnx.ModelProto:
    """Load ONNX model from file."""
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    logger.info(f"Loaded: {path} ({path.stat().st_size / 1024**2:.2f} MB)")
    return onnx.load(str(path))


def validate_model(model: onnx.ModelProto, model_name: str = "FP32"):
    """Validate ONNX model according to ONNX standard."""
    logger.info(f"Validating {model_name} model (ONNX checker)")
    try:
        onnx.checker.check_model(model)
        logger.info(f"{model_name} model is valid")
    except onnx.checker.ValidationError as e:
        logger.error(f"{model_name} model validation failed: {e}")
        raise ValueError(f"Invalid {model_name} model: {e}")


def prepare_calibration_reader(
    dataset_dir: Path,
    input_size: int,
    max_samples: int,
    input_name: str
) -> CocoCalibrationDataReader:
    """
    Prepare calibration data reader for static quantization.
    
    Uses ~1000 samples from test-dataset to calibrate activations 
    (calculate scale & zero_point).
    """
    logger.info("Preparing Calibration Data Reader")
    calib_reader = CocoCalibrationDataReader(
        dataset_dir=dataset_dir,
        input_size=input_size,
        max_samples=max_samples,
        input_name=input_name,
    )
    logger.info(f"Calibration data ready: {len(calib_reader.image_paths)} images")
    return calib_reader


def quantize_int8_ptq(
    input_path: Path,
    output_path: Path,
    calib_reader: CocoCalibrationDataReader
) -> Path:
    """
    Config and perform PTQ (Post Training Quantization) to INT8 
    with quantize_static from onnxruntime.
    """
    logger.info("Running INT8 PTQ (Post-Training Quantization)")
    logger.info(f"Quantizing with {len(calib_reader.image_paths)} calibration samples...")
    
    quantize_static(
        str(input_path),
        str(output_path),
        calibration_data_reader=calib_reader,
        per_channel=True,  
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        # op_types_to_quantize=["Conv"],
        nodes_to_exclude=NODES_TO_EXCLUDE,  # Disabled to avoid excluding output0
    )

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Quantize FP32 ONNX model to INT8 (PTQ)")
    parser.add_argument("--model", type=Path, required=True,
                        help="Path to FP32 ONNX model (e.g. weights/Baseline/best_decoded.onnx)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Path for output INT8 ONNX model (default: <model>_int8.onnx)")
    parser.add_argument("--calib-dir", type=Path, default=None,
                        help="Directory with calibration images (default: dataset/coco2017/val2017)")
    parser.add_argument("--input-size", type=int, default=640,
                        help="Model input size (default: 640)")
    parser.add_argument("--max-samples", type=int, default=1000,
                        help="Maximum calibration samples (default: 1000)")
    return parser.parse_args()


def main():
    """Main entry point for INT8 PTQ."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", handlers=[logging.StreamHandler()])
    
    args = parse_args()

    input_path = args.model.resolve()
    output_path = args.output or input_path.parent / f"{input_path.stem}_int8.onnx"
    output_path = output_path.resolve()

    if not input_path.exists():
        logger.error(f"FP32 model not found: {input_path}")
        logger.error("Use --model to specify full path to ONNX model.")
        return 1

    # Calibration data directory
    calib_dir = args.calib_dir or DATASET_DIR
    if not calib_dir.exists():
        logger.error(f"Calibration dataset not found: {calib_dir}")
        logger.error("Use --calib-dir to specify calibration images directory.")
        return 1

    logger.info("Quantize FP32 → INT8 (PTQ)")
    logger.info("=" * 55)
    logger.info(f"Input  : {input_path}")
    logger.info(f"Output : {output_path}")
    logger.info(f"Calib  : {calib_dir} ({args.max_samples} samples)")

    # Step 1: Load FP32 model
    logger.info("\n[Step 1/7] Loading FP32 model")
    fp32_model = load_model(input_path)
    input_name = fp32_model.graph.input[0].name

    # Step 2: Check FP32 model according to ONNX standard
    logger.info("\n[Step 2/7] Validating FP32 model (ONNX checker)")
    validate_model(fp32_model, "FP32")

    # Step 3: Prepare Calibration Data Reader for static quantization
    logger.info("\n[Step 3/7] Preparing Calibration Data Reader")
    calib_reader = prepare_calibration_reader(
        dataset_dir=calib_dir,
        input_size=args.input_size,
        max_samples=args.max_samples,
        input_name=input_name,
    )

    # Step 4: Config and perform PTQ to INT8 with quantize_static
    logger.info("\n[Step 4/7] Running INT8 PTQ (Post-Training Quantization)")
    quantize_int8_ptq(input_path, output_path, calib_reader)

    # Get size reduction
    fp32_mb = input_path.stat().st_size / 1024**2
    int8_mb = output_path.stat().st_size / 1024**2
    size_reduction = (1 - int8_mb / fp32_mb) * 100

    # Step 5: Load and check INT8 model according to ONNX standard
    logger.info("\n[Step 5/7] Validating INT8 model (ONNX checker)")
    int8_model = load_model(output_path)
    validate_model(int8_model, "INT8")

    # Step 6: Benchmark FP32 vs INT8 (if not skipped)
    logger.info("\n[Step 6/7] Benchmarking FP32 vs INT8")
    logger.info("Loading test images...")
    images = load_test_images(DATASET_DIR, ANNOTATION_FILE, max_images=1000)
    logger.info(f"Loaded {len(images)} images")

    logger.info("Benchmarking FP32...")
    metrics_fp32 = BenchmarkEngine(input_path, "FP32").benchmark(images, warmup=10, iterations=100)

    logger.info("Benchmarking INT8...")
    metrics_int8 = BenchmarkEngine(output_path, "INT8").benchmark(images, warmup=10, iterations=100)

    benchmark_cmp = compare_benchmarks(metrics_fp32, metrics_int8)
    logger.info(f"Latency: {metrics_fp32.avg_latency_ms:.2f}ms → {metrics_int8.avg_latency_ms:.2f}ms "
                f"({benchmark_cmp['latency_speedup']:.2f}x, {benchmark_cmp['latency_reduction_pct']:.1f}%)")
    logger.info(f"Throughput: {metrics_fp32.throughput_fps:.1f} FPS → {metrics_int8.throughput_fps:.1f} FPS")
    logger.info(f"Peak memory: {metrics_fp32.peak_memory_mb:.1f} MB → {metrics_int8.peak_memory_mb:.1f} MB")

    # Save benchmark results (JSON + Excel)
    benchmark_json_path = LOGS_DIR / f"{input_path.stem}_int8_benchmark.json"
    save_benchmark_results(metrics_fp32, metrics_int8, benchmark_cmp, benchmark_json_path)
    logger.info(f"Benchmark JSON saved: {benchmark_json_path}")

    benchmark_excel_path = REPORTS_DIR / f"{input_path.stem}_int8_benchmark.xlsx"
    save_benchmark_excel([{
        "model_name": input_path.stem,
        "fp32": metrics_fp32,
        "int8": metrics_int8,
        "comparison_int8": benchmark_cmp,
    }], benchmark_excel_path)
    logger.info(f"Benchmark Excel saved: {benchmark_excel_path}")
   

    # Step 7: Evaluate FP32 vs INT8 (COCO mAP)
    logger.info("\n[Step 7/7] Evaluating FP32 vs INT8 (COCO mAP)")
    logger.info("Evaluating FP32...")
    eval_fp32 = EvaluationEngine(input_path, "FP32", DATASET_DIR, ANNOTATION_FILE, max_images=1000).evaluate()

    logger.info("Evaluating INT8...")
    eval_int8 = EvaluationEngine(output_path, "INT8", DATASET_DIR, ANNOTATION_FILE, max_images=1000).evaluate()

    # Save evaluation results (JSON + Excel)
    eval_json_path = LOGS_DIR / f"{input_path.stem}_int8_evaluation.json"
    save_evaluation_results({
        "model_name": input_path.stem,
        "fp32_eval": eval_fp32,
        "int8_eval": eval_int8,
    }, eval_json_path)
    logger.info(f"Evaluation JSON saved: {eval_json_path}")

    eval_excel_path = REPORTS_DIR / f"{input_path.stem}_int8_evaluation.xlsx"
    save_evaluation_excel([{
        "model_name": input_path.stem,
        "fp32_eval": eval_fp32,
        "int8_eval": eval_int8,
    }], eval_excel_path)
    logger.info(f"Evaluation Excel saved: {eval_excel_path}")
   
    # Compare
    fp32_map50 = eval_fp32["metrics"]["map50"]
    int8_map50 = eval_int8["metrics"]["map50"]
    map50_drop = fp32_map50 - int8_map50
    map50_drop_percent = (map50_drop / fp32_map50 * 100) if fp32_map50 > 0 else 0
    
    logger.info(f"FP32 mAP@50:  {fp32_map50:.4f}")
    logger.info(f"INT8 mAP@50:  {int8_map50:.4f}")
    logger.info(f"mAP@50 drop:  {map50_drop:.4f} ({map50_drop_percent:.2f}%)")
    
    if 1.0 <= map50_drop_percent <= 4.0:
        logger.info(f"PASS: Accuracy drop {map50_drop_percent:.2f}% is within 1-4% threshold")
    else:
        logger.warning(f"FAIL: Accuracy drop {map50_drop_percent:.2f}% exceeds 4% threshold!")
        logger.warning("Consider: (1) More calibration data, (2) INT8 QAT, (3) Reduce pruning ratio")

    # Summary
    logger.info("\n" + "=" * 55)
    logger.info("INT8 PTQ COMPLETED")
    logger.info(f"Size: {fp32_mb:.2f} MB → {int8_mb:.2f} MB (-{size_reduction:.1f}%)")
    logger.info("=" * 55)

    return 0


if __name__ == "__main__":
    exit(main())