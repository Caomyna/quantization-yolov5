# YOLOv5 Quantization Pipeline (FP16 + INT8 PTQ)

## Project Overview

This project implements an end-to-end pipeline for quantizing YOLOv5 object detection models from FP32 to reduced precision formats (FP16 and INT8). The pipeline includes model validation, performance benchmarking, accuracy evaluation, sensitive node detection for mixed-precision quantization, and a traffic analysis demo.

### Purpose

- **FP16 Quantization**: Convert FP32 ONNX models to FP16 format via `onnxconverter_common`
- **INT8 PTQ Quantization**: Apply Post-Training Quantization via ONNX Runtime with calibration data
- **Sensitive Node Detection**: Hybrid algorithm combining structural analysis and activation error analysis to identify accuracy-sensitive nodes for mixed-precision quantization
- **Model Validation**: Validate ONNX model correctness via checker, shape inference, and runtime inference
- **Performance Benchmarking**: Measure latency, throughput, and memory usage
- **Accuracy Evaluation**: Evaluate detection accuracy using COCO metrics
- **Traffic Analysis Demo**: Vehicle detection and counting from video input

### Features

- **ONNX Validation**: Validate ONNX models for correctness and runtime compatibility
- **FP16 Quantization**: FP32 → FP16 conversion with YOLOv5 graph fixes
- **INT8 PTQ Quantization**: Static quantization using ONNX Runtime with calibration data
- **Hybrid Sensitivity Detection**: 4-phase algorithm (Structural → Activation Error → Classification → Strategy)
- **Performance Benchmarking**: Measure latency, throughput, and memory with statistical metrics (P95/P99)
- **Accuracy Evaluation**: Compute COCO metrics (Precision, Recall, mAP50, mAP50-95)
- **Batch Processing**: Benchmark and evaluate multiple models automatically
- **Traffic Analysis Demo**: Vehicle detection and counting from video
- **Modular Architecture**: Shared base classes (`BaseONNXModel`) for session creation and metadata extraction

### Technologies

- **Python 3.11**
- **ONNX 1.15+** - Model interchange format
- **ONNX Runtime** - Model inference and validation
- **onnxconverter-common** - FP16 quantization
- **OpenCV** - Image and video processing
- **pycocotools** - COCO dataset evaluation
- **pandas / openpyxl** - Excel report generation
- **tqdm** - Progress bars

---

## Project Structure

```
quantization-yolov5/
├── src/                            # Source code
│   ├── core/                       # Core utilities
│   │   ├── __init__.py
│   │   ├── config.py               # Centralized configuration (paths, params, COCO classes)
│   │   ├── path_setup.py           # Python path setup for direct script execution
│   │   └── base.py                 # BaseONNXModel - shared session creation & metadata extraction
│   │
│   ├── quantization/               # Quantization module
│   │   ├── __init__.py
│   │   ├── fp16.py                 # FP32 → FP16 conversion (8-step pipeline)
│   │   ├── validator.py            # ONNX model validation (checker + shape inference + runtime)
│   │   ├── int8_ptq.py             # INT8 Post-Training Quantization (7-step pipeline)
│   │   └── sensitive_node_detector.py  # Hybrid sensitivity detection (4-phase)
│   │
│   ├── benchmarking/               # Benchmarking module
│   │   ├── __init__.py
│   │   ├── benchmark.py            # BenchmarkEngine (extends BaseONNXModel)
│   │   └── reporter.py             # Report generation (JSON/Excel)
│   │
│   ├── evaluation/                 # Evaluation module
│   │   ├── __init__.py
│   │   ├── evaluator.py            # EvaluationEngine (extends BaseONNXModel)
│   │   └── reporter.py             # Report generation (JSON/Excel)
│   │
│   ├── inference/                  # Inference utilities
│   │   ├── __init__.py
│   │   ├── detector.py             # YOLODetector (extends BaseONNXModel)
│   │   ├── counter.py              # VehicleCounter - per-class tracking
│   │   └── video_utils.py          # VideoProcessor + draw_detections + draw_counts
│   │
│   ├── preprocessing/              # Preprocessing
│   │   ├── __init__.py
│   │   └── preprocessor.py         # preprocess_image (letterbox resize, normalize)
│   │
│   └── postprocessing/             # Postprocessing
│       ├── __init__.py
│       ├── detections.py           # postprocess_detections, convert_3output, filter_vehicles
│       └── nms.py                  # apply_nms (class-aware NMS with numerical stability)
│
├── app/                            # Demo application
│   └── run_demo.py                 # Traffic analysis demo entry point
│
├── weights/                        # Model weights directory
│   ├── Baseline/                   # FP32 baseline models
│   │   ├── best_decoded.onnx       # Best decoded model (FP32)
│   │   ├── magnitude_0.3_decoded.onnx
│   │   ├── magnitude_0.5_decoded.onnx
│   │   ├── magnitude_0.7_decoded.onnx
│   │   └── yolov5s.onnx           # Standard YOLOv5s (FP32)
│   │
│   ├── FP16/                       # FP16 quantized models
│   │   ├── best_decoded_fp16.onnx
│   │   ├── magnitude_0.3_decoded_fp16.onnx
│   │   ├── magnitude_0.5_decoded_fp16.onnx
│   │   └── magnitude_0.7_decoded_fp16.onnx
│   │   └── ...                     # Additional FP16 models
│   │
│   └── INT8_PTQ/                   # INT8 quantized models
│       ├── yolov5s_int8_full.onnx       # Full INT8 (all ops)
│       ├── yolov5s_int8_conv_only.onnx  # INT8 Conv-only
│       └── yolov5s_int8_mixed.onnx      # Mixed precision
│
├── reports/                        # Output reports
│   ├── benchmark_summary.xlsx
│   ├── evaluation_summary.xlsx
│   ├── int8_ptq_quick_benchmark.json
│   ├── int8_ptq_quick_benchmark.xlsx
│   └── *.json                      # Individual model reports
│
├── logs/                           # Pipeline logs
│   ├── *_validation_report.json    # ONNX validation reports
│   └── sensitive_node_detection_results.json  # Sensitivity detection results
│
├── output/                         # Traffic analysis output
│   └── *.mp4                       # Annotated videos
│
├── docs/
│   └── sensitive_node_detection_algorithm.md  # Algorithm documentation
│
├── sensitive_node_detection_algorithm.md  # Algorithm overview (top-level)
├── requirement.yml                 # Conda environment specification
├── .gitignore                      # Git ignore rules
└── README.md                       # This file
```

---

## Workflow

```
Project
│
├── Stage 1: Validate ONNX FP32 (checker + shape inference + runtime inference)
│
├── Stage 2: Quantize
│   ├── Option A: FP32 → FP16 (python src/quantization/fp16.py)
│   └── Option B: FP32 → INT8 (python src/quantization/int8_ptq.py)
│
├── Stage 3: Validate Quantized Model
│
├── Stage 4: Benchmark FP32 vs Quantized (latency, throughput, memory)
│
├── Stage 5: Evaluate Accuracy (COCO mAP metrics)
│
├── Stage 6 (Optional): Sensitive Node Detection
│   ├── Phase 1: Structural Analysis
│   ├── Phase 2: Activation Error Analysis
│   ├── Phase 3: Sensitivity Classification
│   └── Phase 4: Strategy Generation
│
└── Stage 7: Traffic Analysis Demo (vehicle detection and counting)
```

---

## Execution

### Prerequisites

1. **Conda environment** (recommended):
   ```bash
   conda env create -f requirement.yml
   conda activate .venv-quant
   ```

2. **Additional dependencies**:
   ```bash
   pip install opencv-python pandas openpyxl tqdm
   ```

3. **Dataset** (for benchmarking and evaluation):
   - Place test images in `dataset/coco2017/val2017/`
   - Place COCO annotations in `dataset/coco2017/annotations/instances_val2017.json`
   - Supported formats: .jpg, .jpeg, .png, .bmp, .tiff, .webp

### 1. Validate ONNX Model

Validate any ONNX model with checker, shape inference, and runtime inference:

```bash
python src/quantization/validator.py --model weights/Baseline/best_decoded.onnx
```

Custom output path:
```bash
python src/quantization/validator.py --model weights/Baseline/best_decoded.onnx --output logs/my_validation.json
```

**Validation checks**:
- ONNX checker (structural validity)
- Shape inference (tensor shape propagation)
- Runtime inference (dummy forward pass with ONNX Runtime, returns output shape/dtype/min/max/mean)
- Graph metadata extraction (nodes, inputs, outputs, opset)

Output: `logs/{model}_validation_report.json`

---

### 2. Quantize Models

#### FP16 Quantization (8-step pipeline)

Convert FP32 → FP16 with full validation, benchmarking, and evaluation:

```bash
python src/quantization/fp16.py --model weights/Baseline/best_decoded.onnx
```

Custom output:
```bash
python src/quantization/fp16.py --model weights/Baseline/best_decoded.onnx --output weights/FP16/best_decoded_fp16.onnx
```

**Pipeline steps**:
1. Load FP32 model
2. Validate FP32 (ONNX checker)
3. Convert to FP16 (`convert_float_to_float16`)
4. Fix YOLOv5 graph (Cast nodes + Upsample/Resize value info + graph outputs)
5. Validate FP16 (ONNX checker)
6. Save FP16 model
7. Benchmark FP32 vs FP16
8. Evaluate FP32 vs FP16 (COCO mAP)

Output:
- `weights/FP16/{model}_fp16.onnx` - Quantized FP16 model
- `logs/{model}_fp16_benchmark.json` - Benchmark results
- `reports/{model}_fp16_benchmark.xlsx` - Benchmark Excel
- `logs/{model}_fp16_evaluation.json` - Evaluation results
- `reports/{model}_fp16_evaluation.xlsx` - Evaluation Excel

#### INT8 PTQ Quantization (7-step pipeline)

Static INT8 quantization with calibration data:

```bash
python src/quantization/int8_ptq.py \
    --model weights/Baseline/yolov5s.onnx \
    --output weights/INT8_PTQ/yolov5s_int8_conv_only.onnx
```

**Pipeline steps**:
1. Load FP32 model
2. Validate FP32 (ONNX checker)
3. Prepare calibration data reader (reads images from COCO dataset)
4. Run INT8 PTQ (`quantize_static` with QDQ format, QInt8 weights, QUInt8 activations)
5. Validate INT8 model (ONNX checker)
6. Benchmark FP32 vs INT8
7. Evaluate FP32 vs INT8 (COCO mAP)

**Parameters**:
| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model` | Path to FP32 ONNX model | required |
| `--output` | Path for quantized model | `<model>_int8.onnx` |
| `--calib-dir` | Calibration dataset directory | `dataset/coco2017/val2017` |
| `--max-samples` | Maximum calibration samples | 1000 |
| `--input-size` | Model input size | 640 |

**Note**: For YOLOv5, full INT8 quantization (all ops) can break the model because Q/DQ nodes destroy sigmoid outputs in the detection head. The `int8_ptq.py` script includes a `NODES_TO_EXCLUDE` list that excludes Silu and Concat nodes from quantization. See [Sensitive Node Detection](#4-sensitive-node-detection) for the underlying analysis.

---
### 3. Traffic Analysis Demo

Run vehicle detection and counting on video:

```bash
python app/run_demo.py --video dataset/video.mp4
```

With specific model:
```bash
python app/run_demo.py --video dataset/video.mp4 --model weights/FP16/best_decoded_fp16.onnx
```

With options:
```bash
python app/run_demo.py \
    --video input.mp4 \
    --model weights/FP16/best_decoded_fp16.onnx \
    --output output/my_result.mp4 \
    --conf 0.25 \
    --iou 0.45 \
    --show-preview \
    --max-frames 500
```

**Demo pipeline**:
1. Initialize `YOLODetector` (extends `BaseONNXModel`)
2. Initialize `VideoProcessor` (video I/O)
3. Initialize `VehicleCounter` (per-class tracking)
4. Process frames: detect → count → draw detections → draw counts → write output
5. Print final vehicle count summary

Output:
- `output/traffic_analysis_{video_name}.mp4` - Annotated video with bounding boxes and counts
- Console output with vehicle counts per class

---

### 4. Sensitive Node Detection

Run the 4-phase hybrid sensitivity detection algorithm:

```bash
python src/quantization/sensitive_node_detector.py
```

**Algorithm Phases**:

| Phase | Name | Description |
|-------|------|-------------|
| 1 | Structural Analysis (~1s) | Pattern matching to find ~85 candidate nodes with priority scores |
| 2 | Activation Error Analysis (~10min) | Compare FP32 vs INT8 activations on ~242 intermediate tensors (RMSE + Cosine) |
| 3 | Sensitivity Classification (~1s) | Apply 3 rules to classify ~76 sensitive nodes |
| 4 | Strategy Generation (~1s) | Generate Conservative/Moderate/Aggressive exclusion strategies |

**Phase 1 - Priority Assignments**:
| Priority | Condition | Reason |
|----------|-----------|--------|
| 1.0 | Node name contains "24" or "Detect" | Detection head |
| 0.9 | Mul/Add/Pow after Sigmoid/Silu | Post-processing |
| 0.7 | Concat | Mixes different ranges |
| 0.5 | Reshape/Transpose | Shape operations |

**Phase 3 - Classification Rules**:
| Rule | Condition | Reason |
|------|-----------|--------|
| 1 | priority >= 0.9 | Structural high priority |
| 2 | rmse > 0.05 OR cosine < 0.98 | High activation error |
| 3 | priority >= 0.7 AND sensitivity > 0.3 | Combined medium |

**Configuration** (in `sensitive_node_detector.py`):
```python
FP32_MODEL = Path("weights/Baseline/yolov5s.onnx")
INT8_MODEL = Path("weights/INT8_PTQ/yolov5s_int8_full.onnx")
RMSE_THRESHOLD = 0.05        # RMSE threshold
COSINE_THRESHOLD = 0.98       # Cosine similarity threshold
MAX_SAMPLES = 100             # Calibration samples
```

**Generated Strategies**:
| Strategy | Selection Criteria | Use Case |
|----------|-------------------|----------|
| **Conservative** | Top 10 nodes with priority >= 0.9 | Best accuracy |
| **Moderate** | Top 20 nodes with sensitivity > 0.3 | Balanced |
| **Aggressive** | All sensitive nodes | Maximum size reduction |

Output:
- `logs/sensitive_node_detection_results.json` - Full results with:
  - Phase 1 structural candidates (~85 nodes with priorities)
  - Phase 2 activation metrics (RMSE, Cosine for ~242 tensors)
  - Phase 3 classification results (~76 sensitive nodes with reasons)
  - Phase 4 strategies (node lists for Conservative/Moderate/Aggressive)

For full algorithm details, see:
- `sensitive_node_detection_algorithm.md` (top-level overview)
- `docs/sensitive_node_detection_algorithm.md` (detailed documentation)

---

## Outputs

### Generated Files

#### Benchmark Reports
| File | Description |
|------|-------------|
| `reports/benchmark_summary.xlsx` | Summary of all model benchmarks |
| `reports/{model}_benchmark_results.json` | Individual benchmark results |
| `reports/int8_ptq_quick_benchmark.xlsx` | INT8 PTQ quick benchmark |
| `reports/int8_ptq_quick_benchmark.json` | INT8 PTQ quick benchmark data |

**Excel columns**: Model, Precision, Size (MB), Avg/Min/Max/Std/P95/P99 Latency (ms), FPS, Peak/Avg Memory (MB), Speedup, Latency Reduction (%)

#### Evaluation Reports
| File | Description |
|------|-------------|
| `reports/evaluation_summary.xlsx` | Summary of all model evaluations |
| `reports/{model}_evaluation_results.json` | Individual evaluation results |

**Excel columns**: Model, Precision, Recall, mAP50, mAP50-95, Num Images, Num Predictions, Eval Time, Notes

#### Validation Reports
| File | Description |
|------|-------------|
| `logs/{model}_validation_report.json` | ONNX model validation results |

**Report contents**: Checker status, runtime inference results (output shape, dtype, min/max/mean), graph info (nodes, inputs, outputs, opset)

#### Sensitive Node Detection
| File | Description |
|------|-------------|
| `logs/sensitive_node_detection_results.json` | Full sensitivity detection results |

**Report contents**: Phase 1-4 results with metrics, candidate nodes, and exclusion strategies

#### Traffic Analysis
| File | Description |
|------|-------------|
| `output/traffic_analysis_{video_name}.mp4` | Annotated video with detections and counts |

**Console output**:
```
VEHICLE COUNT SUMMARY
car            :  152
motorcycle     :  287
bus            :   14
truck          :   26
bicycle        :    0
------------------------------------------------------------
TOTAL          :  479
```

---

## Configuration

All configuration is in `src/core/config.py`:

```python
# Project paths
BASE_DIR = Path(__file__).parent.parent.parent.resolve()
MODELS_DIR = BASE_DIR / "weights"
DATASET_DIR = BASE_DIR / "dataset" / "coco2017" / "val2017"
ANNOTATION_FILE = BASE_DIR / "dataset" / "coco2017" / "annotations" / "instances_val2017.json"
LOGS_DIR = BASE_DIR / "logs"
REPORTS_DIR = BASE_DIR / "reports"
OUTPUT_DIR = BASE_DIR / "output"

# Benchmark parameters
BENCHMARK_CONFIG = {
    "warmup_iterations": 10,
    "num_iterations": 100,
    "batch_size": 1,
    "conf_threshold": 0.25,
    "iou_threshold": 0.45,
}

# Model parameters
MODEL_CONFIG = {
    "input_size": 640,
    "num_classes": 80,
    "conf_threshold": 0.25,
    "iou_threshold": 0.45,
}

# COCO class names (80 classes) - full list in config.py
COCO_CLASS_NAMES = ["person", "bicycle", "car", ...]

# Vehicle classes (COCO IDs: bicycle=1, car=2, motorcycle=3, bus=5, truck=7)
VEHICLE_CLASS_IDS = [1, 2, 3, 5, 7]
VEHICLE_CLASS_NAMES = ["bicycle", "car", "motorcycle", "bus", "truck"]

# Traffic analysis configuration
TRAFFIC_CONFIG = {
    "vehicle_class_ids": VEHICLE_CLASS_IDS,
    "conf_threshold": 0.25,
    "iou_threshold": 0.45,
    "colors": {
        "car": (0, 255, 0),
        "truck": (0, 165, 255),
        "bus": (0, 0, 255),
        "motorcycle": (255, 0, 0),
        "bicycle": (255, 255, 0),
    },
}

# ONNX export parameters
ONNX_EXPORT_CONFIG = {
    "opset_version": 14,
    "dynamic_axes": True,
    "simplify": False,
}
```

The `Config` class provides helper methods:
- `get_onnx_providers()` - Auto-detect CUDA/CPU ONNX Runtime providers
- `ensure_directories()` - Create necessary directories
- `get_model_paths(model_name)` - Get FP32/FP16 model paths

---

## Module Descriptions

### src/core/base.py
**Purpose**: Base class for ONNX model wrappers. Eliminates duplicated session creation and metadata extraction.

**Key Components**:
- `ModelMetadata` dataclass - Stores input_name, input_shape, input_type, output_names, model_path, providers
- `BaseONNXModel` class - Session creation, metadata extraction, inference, warmup
  - Auto-detects ONNX Runtime providers (CUDA > CPU)
  - `run()` method for inference with output_names
  - `warmup()` for pre-benchmark warmup

### src/core/config.py
**Purpose**: Centralized configuration management. Contains project paths, benchmark/model/traffic configs, COCO class names, vehicle class IDs, and `Config` singleton class.

### src/core/path_setup.py
**Purpose**: Ensures project root is importable when running scripts directly. Used by all runnable scripts:
```python
exec(open(Path(__file__).resolve().parent.parent / 'core' / 'path_setup.py').read())
```

### src/quantization/fp16.py
**Purpose**: FP32 → FP16 conversion with 8-step pipeline (load → validate → convert → fix → validate → save → benchmark → evaluate).
- `convert_to_fp16()` - Uses `onnxconverter_common`'s `convert_float_to_float16`
- `fix_yolov5_fp16_graph()` - Fixes Cast nodes + Upsample/Resize value info for YOLOv5 FP16 compliance
- Runs benchmark and COCO evaluation automatically after conversion

### src/quantization/int8_ptq.py
**Purpose**: INT8 Post-Training Quantization with 7-step pipeline (load → validate → calibrate → quantize → validate → benchmark → evaluate).
- `CocoCalibrationDataReader` - Calibration data reader extending `CalibrationDataReader` from ONNX Runtime
- `NODES_TO_EXCLUDE` - List of Silu and Concat nodes excluded from quantization
- Uses QDQ format with per-channel quantization, QInt8 weights, QUInt8 activations

### src/quantization/validator.py
**Purpose**: ONNX model validation with 3 checks:
1. ONNX checker (`check_model`)
2. Shape inference (`infer_shapes`)
3. Runtime inference via ONNX Runtime with dummy input
Extracts graph metadata and saves JSON report.

### src/quantization/sensitive_node_detector.py
**Purpose**: 4-phase hybrid sensitivity detection algorithm.
- `structural_analysis()` - Phase 1: priority-based pattern matching
- `activation_error_analysis()` - Phase 2: RMSE + Cosine similarity on all intermediate tensors
- `classify_sensitive_nodes()` - Phase 3: 3-rule classification
- `generate_exclusion_strategies()` - Phase 4: Conservative/Moderate/Aggressive strategies

### src/benchmarking/benchmark.py
**Purpose**: Core benchmarking engine extending `BaseONNXModel`.
- `InferenceMetrics` dataclass - Stores model_size_mb, latency stats (avg/min/max/std/P95/P99), throughput_fps, memory stats
- `BenchmarkEngine.benchmark()` - Runs warmup + timed iterations with tracemalloc memory tracking
- `load_test_images()` - Loads images from COCO dataset or directory glob
- `compare_benchmarks()` - Computes speedup and reduction percentages

### src/benchmarking/reporter.py
**Purpose**: Save benchmark results to JSON and Excel. Handles FP32/FP16/INT8 precision rows with dynamic key assignment.

### src/benchmarking/run_int8_ptq_quick.py
**Purpose**: Quick benchmark for INT8 PTQ models. Auto-detects FP32 + INT8 variants, benchmarks all, prints comparison table, saves JSON + Excel.

### src/evaluation/evaluator.py
**Purpose**: COCO evaluation engine extending `BaseONNXModel`.
- Handles both single-output [N, 85] and 3-output (boxes, scores, class_ids) formats
- `evaluate_dataset()` - Process all images with progress logging
- `compute_metrics()` - Run COCOeval for Precision, Recall, mAP50, mAP50-95, F1-score

### src/evaluation/reporter.py
**Purpose**: Save evaluation results to JSON and Excel with mAP diff calculations.

### src/inference/detector.py
**Purpose**: YOLO detector extending `BaseONNXModel`.
- `detect()` - General object detection with automatic output format handling
- `detect_vehicles()` - Vehicle-only detection with `filter_vehicles()`

### src/inference/counter.py
**Purpose**: Vehicle counting. `VehicleCounter` class tracks per-class counts, provides frame-level and total statistics, formatted summary output.

### src/inference/video_utils.py
**Purpose**: Video I/O and processing.
- `VideoProcessor` - Video reading, writing, frame processing with progress bar
- `draw_detections()` - Draw bounding boxes with labels and confidence scores
- `draw_counts()` - Draw vehicle counts overlay with semi-transparent background

### src/preprocessing/preprocessor.py
**Purpose**: Image preprocessing. `preprocess_image()` does BGR→RGB, letterbox resize, padding, normalization to [0,1], CHW transpose, batch dimension. Supports float16/float32 dtype.

### src/postprocessing/detections.py
**Purpose**: Detection post-processing.
- `postprocess_detections()` - Process [N, 85] format: parse, convert to original coords, filter by conf, apply NMS
- `convert_3output_to_detections()` - Process 3-output format (boxes/scores/class_ids)
- `filter_vehicles()` / `filter_by_class()` - Filter detections by class
- `format_detections()` - Add class_name field

### src/postprocessing/nms.py
**Purpose**: Class-aware NMS with numerical stability (float64, NaN/Inf validation, bounds clipping). `apply_nms()` sorts by score and suppresses same-class boxes above IoU threshold.

### app/run_demo.py
**Purpose**: Traffic analysis demo. Uses `YOLODetector`, `VideoProcessor`, `VehicleCounter` to process video frames, detect vehicles, draw annotations, and print per-class statistics.


