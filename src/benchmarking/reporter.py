"""
Benchmark reporter - Save benchmark results to JSON and Excel.
"""

import time
import json
import csv
from pathlib import Path
from typing import Dict, List, Any
from dataclasses import asdict

from .benchmark import InferenceMetrics


def save_benchmark_results(
    model_a: InferenceMetrics,
    model_b: InferenceMetrics,
    comparison: Dict[str, float],
    path: Path
):
    """
    Save benchmark results as JSON.
    
    Args:
        model_a: First model metrics (can be any precision)
        model_b: Second model metrics (can be None)
        comparison: Comparison metrics
        path: Output JSON path
    """
    # Determine model types from names
    model_a_name = model_a.model_name.lower() if model_a else None
    model_b_name = model_b.model_name.lower() if model_b else None
    
    # Build dynamic keys based on model names
    data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    
    # Add model_a with appropriate key
    if model_a:
        if "int8" in model_a_name:
            data["int8"] = asdict(model_a)
        elif "fp16" in model_a_name:
            data["fp16"] = asdict(model_a)
        else:
            data["fp32"] = asdict(model_a)
    
    # Add model_b with appropriate key
    if model_b:
        if "int8" in model_b_name:
            data["int8"] = asdict(model_b)
        elif "fp16" in model_b_name:
            data["fp16"] = asdict(model_b)
        else:
            data["fp32"] = asdict(model_b)
    
    data["comparison"] = comparison
    
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    
    import logging
    logger = logging.getLogger(__name__)
    logger.info(f"Results saved: {path}")


def save_benchmark_excel(
    benchmark_results: List[Dict[str, Any]],
    output_path: Path
):
    """
    Save benchmark results as Excel file.
    
    Args:
        benchmark_results: List of benchmark result dictionaries
        output_path: Full path to output Excel file
    """
    import pandas as pd
    from openpyxl.styles import Font, Alignment
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Use provided path directly
    excel_path = output_path
    
    flat_data = []
    for result in benchmark_results:
        model_name = result["model_name"]
        fp32 = result.get("fp32")
        fp16 = result.get("fp16")
        int8 = result.get("int8")
        
        # Get comparison data
        comp_fp16 = result.get("comparison_fp16", {})
        comp_int8 = result.get("comparison_int8", {})
        
        # FP32 row
        if fp32:
            flat_data.append({
                "Model": f"{model_name}.onnx",
                "Precision": "FP32",
                "Size (MB)": fp32.model_size_mb,
                "Avg Latency (ms)": fp32.avg_latency_ms,
                "Min Latency (ms)": fp32.min_latency_ms,
                "Max Latency (ms)": fp32.max_latency_ms,
                "Std Latency (ms)": fp32.std_latency_ms,
                "P95 Latency (ms)": fp32.p95_latency_ms,
                "P99 Latency (ms)": fp32.p99_latency_ms,
                "FPS": fp32.throughput_fps,
                "Peak Memory (MB)": fp32.peak_memory_mb,
                "Avg Memory (MB)": fp32.avg_memory_mb,
                "Num Iterations": fp32.num_iterations,
                "Num Images": fp32.num_images,
                "Warmup Iterations": fp32.warmup_iterations,
                "Notes": "Baseline",
            })
        
        # FP16 row
        if fp16:
            notes = ""
            if comp_fp16:
                notes = f"Size reduction: {comp_fp16.get('size_reduction_pct', 0):.1f}%, " \
                        f"Latency reduction: {comp_fp16.get('latency_reduction_pct', 0):.1f}%, " \
                        f"Speedup: {comp_fp16.get('latency_speedup', 0):.2f}x"
            flat_data.append({
                "Model": f"{model_name}_fp16.onnx",
                "Precision": "FP16",
                "Size (MB)": fp16.model_size_mb,
                "Avg Latency (ms)": fp16.avg_latency_ms,
                "Min Latency (ms)": fp16.min_latency_ms,
                "Max Latency (ms)": fp16.max_latency_ms,
                "Std Latency (ms)": fp16.std_latency_ms,
                "P95 Latency (ms)": fp16.p95_latency_ms,
                "P99 Latency (ms)": fp16.p99_latency_ms,
                "FPS": fp16.throughput_fps,
                "Peak Memory (MB)": fp16.peak_memory_mb,
                "Avg Memory (MB)": fp16.avg_memory_mb,
                "Num Iterations": fp16.num_iterations,
                "Num Images": fp16.num_images,
                "Warmup Iterations": fp16.warmup_iterations,
                "Notes": notes,
            })
        
        # INT8 row
        if int8:
            notes = ""
            if comp_int8:
                notes = f"Size reduction: {comp_int8.get('size_reduction_pct', 0):.1f}%, " \
                        f"Latency reduction: {comp_int8.get('latency_reduction_pct', 0):.1f}%, " \
                        f"Speedup: {comp_int8.get('latency_speedup', 0):.2f}x"
            flat_data.append({
                "Model": f"{model_name}_int8.onnx",
                "Precision": "INT8",
                "Size (MB)": int8.model_size_mb,
                "Avg Latency (ms)": int8.avg_latency_ms,
                "Min Latency (ms)": int8.min_latency_ms,
                "Max Latency (ms)": int8.max_latency_ms,
                "Std Latency (ms)": int8.std_latency_ms,
                "P95 Latency (ms)": int8.p95_latency_ms,
                "P99 Latency (ms)": int8.p99_latency_ms,
                "FPS": int8.throughput_fps,
                "Peak Memory (MB)": int8.peak_memory_mb,
                "Avg Memory (MB)": int8.avg_memory_mb,
                "Num Iterations": int8.num_iterations,
                "Num Images": int8.num_images,
                "Warmup Iterations": int8.warmup_iterations,
                "Notes": notes,
            })
    
    df_flat = pd.DataFrame(flat_data)
    
    # Write to Excel with formatting
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        df_flat.to_excel(writer, sheet_name='Benchmark Results', index=False)
        
        # Get workbook and worksheet
        workbook = writer.book
        worksheet = writer.sheets['Benchmark Results']
        
        # Format headers (bold)
        for cell in worksheet[1]:
            cell.font = Font(bold=True)
            cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        
        # Auto-adjust column widths
        for column in worksheet.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if cell.value:
                        max_length = max(max_length, len(str(cell.value)))
                except:
                    pass
            adjusted_width = min(max(max_length + 2, 12), 30)
            worksheet.column_dimensions[column_letter].width = adjusted_width
        
        # Format cell alignment
        for row in worksheet.iter_rows(min_row=2, max_row=worksheet.max_row):
            for cell in row:
                cell.alignment = Alignment(horizontal='center', vertical='center')
    
    import logging
    logger = logging.getLogger(__name__)
    logger.info(f"Saved Excel summary: {excel_path}")
    logger.info(f"Benchmark Results ({len(df_flat)} rows)")