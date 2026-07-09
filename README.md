# YOLOv5 Quantization Pipeline (FP16 + INT8 PTQ)

## Project Overview

This project implements an end-to-end pipeline for quantizing YOLOv5 object detection models from FP32 to reduced precision formats (FP16 and INT8). The pipeline includes model validation, performance benchmarking, accuracy evaluation, sensitive node detection for mixed-precision quantization, and a traffic analysis demo.

### Purpose

- **FP16 Quantization**: Convert FP32 ONNX models to optimized FP16 format with ~50% size reduction
- **INT8 PTQ Quantization**: Apply Post-Training Quantization with ~73% size reduction and ~1.28x speedup
- **Sensitive Node Detection**: Hybrid algorithm combining structural analysis and activation error analysis to identify accuracy-sensitive nodes
- **Model Validation**: Validate model correctness at each stage
- **Performance Benchmarking**: Measure latency, throughput, and memory usage
- **Accuracy Evaluation**: Evaluate detection accuracy using COCO metrics
- **Traffic Analysis Demo**: Vehicle detection and counting from video input
- **Support deployment optimization** for edge devices with GPU acceleration

### Features

- **ONNX Validation**: Validate ONNX models for correctness and runtime compatibility
- **FP16 Quantization**: Convert FP32 ONNX models to FP16 using `onnxconverter_common`
- **INT8 PTQ Quantization**: Static quantization using ONNX Runtime with calibration data
- **Hybrid Sensitivity Detection**: 4-phase algorithm to identify nodes sensitive to quantization
  - Phase 1: Structural Analysis (~1s)
  - Phase 2: Activation Error Analysis (~10min)
  - Phase 3: Sensitivity Classification (~1s)
  - Phase 4: Strategy Generation (~1s)
- **Mixed Precision Strategies**: Conservative, Moderate, and Aggressive exclusion strategies
- **Performance Benchmarking**: Measure latency, throughput, and memory usage
- **Accuracy Evaluation**: Compute COCO metrics (Precision, Recall, mAP50, mAP50-95)
- **Batch Processing**: Benchmark and evaluate multiple models automatically
- **Traffic Analysis Demo**: Vehicle detection and counting from video
- **Modular Architecture**: Clean separation of concerns for easy extension

### Technologies

- **Python 3.9**
- **ONNX 1.15+** - Model interchange format
- **ONNX Runtime** - Model inference and validation
- **onnxconverter-common** - FP16 quantization
- **OpenCV** - Image and video processing
- **pycocotools** - COCO dataset evaluation
- **pandas** - Data manipulation and Excel export
- **Matplotlib** - Visualization (optional)
- **tqdm** - Progress bars

---

## Project Structure

```
quantization-yolov5/
├── src/                            # Source code
│   ├── core/                       # Core utilities
│   │   ├── config.py               # Centralized configuration
│   │   ├── path_setup.py           # Python path setup
│   │   └── base.py                 # Base classes
│   │
│   ├── quantization/               # Quantization module
│   │   ├── fp16.py                 # FP32 → FP16 conversion
│   │   ├── validator.py            # ONNX model validation
│   │   ├── int8_ptq.py             # INT8 Post-Training Quantization
│   │   └── sensitive_node_detector.py  # Hybrid sensitivity detection
│   │
│   ├── benchmarking/               # Benchmarking module
│   │   ├── benchmark.py            # Core benchmarking logic
│   │   ├── reporter.py             # Report generation (JSON/Excel)
│   │   ├── run.py                  # CLI entry point (deprecated)
│   │   └── run_int8_ptq_quick.py   # Quick benchmark for INT8 PTQ models
│   │
│   ├── evaluation/                 # Evaluation module
│   │   ├── evaluator.py            # COCO evaluation metrics
│   │   ├── reporter.py             # Report generation (JSON/Excel)
│   │   └── run.py                  # CLI entry point
│   │
│   ├── inference/                  # Inference utilities
│   │   ├── detector.py             # YOLO model wrapper for inference
│   │   ├── counter.py              # Vehicle counting logic
│   │   └── video_utils.py          # Video I/O and processing
│   │
│   ├── preprocessing/              # Preprocessing
│   │   └── preprocessor.py         # Image preprocessing
│   │
│   └── postprocessing/             # Postprocessing
│       ├── detections.py           # Detection handling
│       └── nms.py                  # Non-maximum suppression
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
│   │
│   └── INT8_PTQ/                   # INT8 quantized models
│       ├── yolov5s_int8_full.onnx     # Full INT8 (all ops)
│       ├── yolov5s_int8_conv_only.onnx  # INT8 Conv-only (recommended)
│       └── yolov5s_int8_mixed.onnx    # Mixed precision (experimental)
│
├── reports/                        # Output reports
│   ├── benchmark_summary.xlsx      # Benchmark results (all models)
│   ├── evaluation_summary.xlsx     # Evaluation results (all models)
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

### High-Level Pipeline

```
Project
│
├── Stage 1: Validate ONNX FP32
│   └── Verify ONNX model correctness
│
├── Stage 2: Quantize
│   ├── Option A: FP32 → FP16 (50% size reduction)
│   └── Option B: FP32 → INT8 (73% size reduction)
│
├── Stage 3: Validate Quantized Model
│   └── Verify quantized model correctness
│
├── Stage 4: Benchmark FP32 vs Quantized
│   └── Measure performance improvements
│
├── Stage 5: Evaluate Accuracy
│   └── Compute COCO metrics (mAP, Precision, Recall)
│
├── Stage 6 (Optional): Sensitive Node Detection
│   ├── Phase 1: Structural Analysis
│   ├── Phase 2: Activation Error Analysis
│   ├── Phase 3: Sensitivity Classification
│   └── Phase 4: Strategy Generation
│
└── Stage 7: Traffic Analysis Demo
    └── Vehicle detection and counting
```

---

## Quantization Options

### FP16 Quantization
- **Size Reduction**: ~50%
- **Accuracy Impact**: Near-zero (usually < 0.1% mAP drop)
- **Hardware Requirement**: CUDA-capable GPU for best performance
- **Use Case**: When accuracy preservation is critical

### INT8 PTQ Quantization
- **Size Reduction**: ~73%
- **Accuracy Impact**: ~0.7% mAP drop (Conv-only mode)
- **Hardware Requirement**: CPU or GPU
- **Use Case**: Edge deployment, maximum speedup

| Feature | FP16 | INT8 (Conv-only) |
|---------|------|-------------------|
| Size Reduction | ~50% | ~73% |
| mAP@50 Drop | < 0.1% | ~0.7% |
| Speedup (CPU) | Slower than FP32 | 1.28x |
| Speedup (GPU) | 1.5-2x | 2-3x |
| Complexity | Low | Medium |

---

## Execution

### Prerequisites

1. **Conda environment** (recommended):
   ```bash
   conda env create -f requirement.yml
   conda activate .venv-quant
   ```

2. **Dataset** (for benchmarking and evaluation):
   - Place test images in `dataset/coco2017/val2017/`
   - Place COCO annotations in `dataset/coco2017/annotations/instances_val2017.json`
   - Supports: .jpg, .jpeg, .png, .bmp, .tiff, .webp

### Running the Pipeline

#### 1. Quantize Models

##### FP16 Quantization

Convert FP32 ONNX models to FP16:

```bash
python src/quantization/run.py --model best_decoded
```

With validation:
```bash
python src/quantization/run.py --model best_decoded --validate
```

Validate existing model:
```bash
python src/quantization/run.py --validate-only weights/baseline/best_decoded.onnx
```

Output:
- `weights/FP16/{model}_fp16.onnx` - Quantized FP16 model
- `logs/{model}_validation_report.json` - Validation report (if --validate used)

##### INT8 PTQ Quantization

Standard INT8 quantization to `weights/INT8_PTQ/`:

```bash
python src/quantization/int8_ptq.py \
    --model weights/Baseline/yolov5s.onnx \
    --output weights/INT8_PTQ/yolov5s_int8_conv_only.onnx \
    --op-types-to-quantize Conv  # Conv-only (recommended)
```

**Important**: For YOLOv5, **Conv-only quantization** is the recommended approach. Full INT8 quantization (all ops) breaks the model (mAP = 0) because Q/DQ nodes destroy sigmoid outputs in the detection head. See [Sensitive Node Detection](#6-sensitive-node-detection-hybrid-algorithm) for details.

**Parameters**:
- `--model`: Path to FP32 ONNX model
- `--output`: Path for quantized model output
- `--op-types-to-quantize`: Types of ops to quantize (default: all). Recommended: `Conv`
- `--calib-dir`: Calibration dataset directory
- `--max-samples`: Maximum calibration samples (default: 100)
- `--input-size`: Input image size (default: 640)

#### 2. Benchmark

##### Benchmark all Models

Scan weights/ directory for all model pairs, run benchmarks, and export results:

```bash
python src/benchmarking/run.py --all
```

Output:
- `reports/*_benchmark_results.json` - Individual benchmark reports
- `reports/benchmark_summary.xlsx` - Summary Excel with all models

##### Benchmark Single Model

```bash
python src/benchmarking/run.py --model best_decoded
```

With custom iterations:
```bash
python src/benchmarking/run.py --model best_decoded --iterations 200 --warmup 20
```

##### Quick Benchmark for INT8 PTQ Models

```bash
python src/benchmarking/run_int8_ptq_quick.py
```

With custom parameters:
```bash
python src/benchmarking/run_int8_ptq_quick.py --iterations 50 --warmup 5 --max-images 500
```

Output:
- `reports/int8_ptq_quick_benchmark.json` - JSON with all metrics
- `reports/int8_ptq_quick_benchmark.xlsx` - Formatted Excel report

#### 3. Evaluate Models

Scan weights/ directory for all model pairs, run COCO evaluation, and export results:

##### Evaluate all models
```bash
python src/evaluation/run.py --all
```

Output:
- `reports/*_evaluation_results.json` - Individual evaluation reports
- `reports/evaluation_summary.xlsx` - Summary Excel with mAP metrics

##### Evaluate Single Model

```bash
python src/evaluation/run.py --model best_decoded
```

With custom thresholds:
```bash
python src/evaluation/run.py --model best_decoded --conf 0.30 --iou 0.50 --max-images 1000
```

#### 4. Traffic Analysis Demo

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

Output:
- Annotated video with bounding boxes and counts
- Console output with vehicle counts per class

#### 5. Sensitive Node Detection (Hybrid Algorithm)

Run the 4-phase hybrid sensitivity detection algorithm:

```bash
python src/quantization/sensitive_node_detector.py
```

**Algorithm Phases**:
1. **Phase 1: Structural Analysis** (~1s) - Pattern matching to find ~85 candidate nodes
2. **Phase 2: Activation Error Analysis** (~10min) - Compare FP32 vs INT8 activations on 242 intermediate tensors
3. **Phase 3: Sensitivity Classification** (~1s) - Apply 3 rules to classify ~76 sensitive nodes
4. **Phase 4: Strategy Generation** (~1s) - Generate 3 exclusion strategies

**Configuration** (in `sensitive_node_detector.py`):
```python
FP32_MODEL = Path("weights/Baseline/yolov5s.onnx")
INT8_MODEL = Path("weights/INT8_PTQ/yolov5s_int8_full.onnx")
RMSE_THRESHOLD = 0.05     # RMSE threshold for classification
COSINE_THRESHOLD = 0.98    # Cosine similarity threshold
MAX_SAMPLES = 100          # Calibration samples
```

Output:
- `logs/sensitive_node_detection_results.json` - Full results with metrics per node

**Generated Strategies**:

| Strategy | # Nodes | Use Case |
|----------|---------|----------|
| **Conservative** | 10 | Best accuracy, only detection head nodes |
| **Moderate** | 20 | Balanced, high sensitivity score nodes |
| **Aggressive** | All sensitive | Maximum size reduction |

For full algorithm details, see:
- `sensitive_node_detection_algorithm.md` (top-level overview)
- `docs/sensitive_node_detection_algorithm.md` (detailed documentation)

---

## Sensitive Node Detection Algorithm

### Problem: Full INT8 Quantization Breaks YOLOv5

When quantizing the entire YOLOv5 model to INT8, the model loses detection capability (mAP = 0):

| Model | mAP@50 | Predictions | Status |
|-------|--------|-------------|--------|
| FP32 | 0.5184 | 6,004 | ✅ Baseline |
| Full INT8 | 0.0000 | 0 | ❌ Broken |

**Root Cause**: Q/DQ nodes mix sigmoid values [0,1] with box values [0,640] in the same tensor, crushing sigmoid channels to zero.

### Solution: Hybrid Sensitivity Detection

Combine structural analysis and activation error analysis to identify nodes that should be excluded from quantization.

```
Sensitivity Score = 0.6 × RMSE_Score + 0.4 × Cosine_Score
```

### Classification Rules

| Rule | Condition | Reason |
|------|-----------|--------|
| 1 | priority >= 0.9 | Detection head / post-processing |
| 2 | rmse > 0.05 OR cosine < 0.98 | High activation error |
| 3 | priority >= 0.7 AND sensitivity > 0.3 | Combined signal |

### Key Finding: Conv-only is Optimal

After extensive experimentation, **Conv-only INT8 quantization** produces the best results:

| Model | mAP@50 | Size | Speedup |
|-------|--------|------|---------|
| FP32 | 0.5184 | 27.99 MB | 1.0x |
| INT8 Conv-only | **0.5113** | **7.55 MB** | **1.28x** |
| INT8 Mixed | 0.5043 | 7.55 MB | 1.19x |
| INT8 Full | 0.0000 | 7.55 MB | - |

**Recommendation**: Always use `op_types_to_quantize=["Conv"]` for YOLOv5 quantization.

---

## Outputs

### Generated Files

#### Benchmark Reports

| File | Description |
|------|-------------|
| `reports/benchmark_summary.xlsx` | Summary of all model benchmarks |
| `reports/{model}_benchmark_results.json` | Individual benchmark results |
| `reports/int8_ptq_quick_benchmark.xlsx` | INT8 PTQ quick benchmark results |
| `reports/int8_ptq_quick_benchmark.json` | INT8 PTQ quick benchmark data |

**Excel Columns:**
- Model, Precision, Size (MB), Avg Latency (ms), Min/Max Latency, Std, P95, P99
- FPS, Peak Memory (MB), Avg Memory (MB), Speedup, Latency Reduction (%)

#### Evaluation Reports

| File | Description |
|------|-------------|
| `reports/evaluation_summary.xlsx` | Summary of all model evaluations |
| `reports/{model}_evaluation_results.json` | Individual evaluation results |

**Excel Columns:**
- Model, Precision, Recall, mAP50, mAP50-95, Num Images, Num Predictions, Eval Time, Notes

#### Validation Reports

| File | Description |
|------|-------------|
| `logs/{model}_validation_report.json` | ONNX model validation results |

**Report Contents:**
- Checker pass/fail status
- Runtime inference test results
- Model metadata (inputs, outputs, opset)

#### Sensitive Node Detection

| File | Description |
|------|-------------|
| `logs/sensitive_node_detection_results.json` | Full sensitivity detection results |

**Report Contents:**
- Phase 1 structural candidates (~85 nodes)
- Phase 2 activation metrics (RMSE, Cosine for ~242 tensors)
- Phase 3 classification results (~76 sensitive nodes)
- Phase 4 strategies (conservative/moderate/aggressive)

#### Traffic Analysis

| File | Description |
|------|-------------|
| `output/traffic_analysis_{video_name}.mp4` | Annotated video with detections and counts |

**Console Output:**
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

### Centralized Configuration

All configuration is in `src/core/config.py`:

```python
# Model paths
MODELS_DIR = "weights"
DATASET_DIR = "dataset/coco2017/val2017"

# Quantization parameters
QUANTIZATION_CONFIG = {
    "min_positive_val": 1e-7,
    "max_finite_val": 3.4e+38,
    "keep_io_types": False,
    "disable_shape_infer": False,
}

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

# Traffic analysis configuration
TRAFFIC_CONFIG = {
    "vehicle_class_ids": [1, 2, 3, 5, 7],  # bicycle, car, motorcycle, bus, truck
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
```

---

## Module Description

### src/core/config.py

**Purpose**: Centralized configuration management.

**Key Components**:
- Project path definitions
- Quantization parameters
- Benchmarking parameters
- Model parameters (YOLOv5, COCO classes)
- Traffic analysis configuration
- ONNX export settings
- ONNX Runtime provider selection
- Utility functions for directory creation

### src/quantization/fp16.py

**Purpose**: FP32 to FP16 model conversion.

**Key Components**:
- `convert_to_fp16()` - Convert FP32 model to FP16 using `onnxconverter_common`
- Shape inference and ONNX checker integration
- Automatic handling of float tensors

### src/quantization/int8_ptq.py

**Purpose**: INT8 Post-Training Quantization.

**Key Components**:
- `quantize_static_int8()` - Static INT8 quantization with calibration
- `CocoCalibrationDataReader` - COCO dataset calibration reader
- Support for selective op quantization (Conv-only recommended)
- Weight quantization options (QInt8 vs QUInt8)

### src/quantization/sensitive_node_detector.py

**Purpose**: Hybrid sensitivity detection for mixed precision.

**Key Components**:
- `structural_analysis()` - Phase 1: Pattern matching for priority nodes
- `activation_error_analysis()` - Phase 2: RMSE + Cosine similarity on all tensors
- `classify_sensitive_nodes()` - Phase 3: 3-rule classification
- `generate_exclusion_strategies()` - Phase 4: Conservative/Moderate/Aggressive strategies

### src/quantization/validator.py

**Purpose**: ONNX model validation.

**Key Components**:
- ONNX checker validation
- Shape inference validation
- Runtime inference validation (CUDA/CPU)
- JSON report generation

### src/benchmarking/benchmark.py

**Purpose**: Core benchmarking engine.

**Key Components**:
- `BenchmarkEngine` class - Model loading and inference timing
- `InferenceMetrics` dataclass - Latency, throughput, memory metrics
- `compare_benchmarks()` - Compare two sets of metrics

### src/benchmarking/run_int8_ptq_quick.py

**Purpose**: Quick benchmark runner for INT8 PTQ models.

**Key Components**:
- `find_int8_ptq_models()` - Auto-detect FP32 + INT8 variants
- `benchmark_single_model()` - Benchmark individual model
- `run_quick_benchmark()` - Full benchmark pipeline
- `print_comparison_table()` - Formatted console output
- Excel and JSON report generation

### src/evaluation/evaluator.py

**Purpose**: COCO evaluation metrics.

**Key Components**:
- COCO metric computation (Precision, Recall, mAP50, mAP50-95)
- `evaluate_model()` - Full evaluation pipeline
- JSON report generation

### src/inference/detector.py

**Purpose**: YOLO model wrapper for inference.

**Key Components**:
- `YOLODetector` class - Model loading and inference
- `detect()` - General object detection
- `detect_vehicles()` - Vehicle-only detection
- Automatic handling of different ONNX output formats

### src/inference/counter.py

**Purpose**: Vehicle counting logic.

**Key Components**:
- `VehicleCounter` class - Track counts per class
- `SimpleCounter` class - Frame-level counting
- Statistics tracking and reporting

### src/inference/video_utils.py

**Purpose**: Video I/O and processing.

**Key Components**:
- `VideoProcessor` class - Video reading/writing
- `draw_detections()` - Draw bounding boxes
- `draw_counts()` - Draw vehicle counts on frame

### app/run_demo.py

**Purpose**: Traffic analysis demo entry point.

**Features**:
- Vehicle detection and counting
- Annotated video output
- Per-class statistics
- Modular design for future extensions

