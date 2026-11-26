"""
Evaluation Module:
Computes comprehensive academic performance metrics and deployment efficiency metrics:
- Predictive Quality: Accuracy, Precision, Recall, F1-Score, Confusion Matrix
- Computational Efficiency: Parameter Count, Model Size (MB), Latency (ms), and FPS
"""

import time
import os
import logging
from typing import Dict, Any, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.models import count_parameters
from src.utils import save_json

logger = logging.getLogger("PlantDiseaseKD")


def evaluate_model_performance(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    class_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Evaluates a trained model on the unseen test dataset.

    Args:
        model: Model to evaluate.
        test_loader: Test DataLoader.
        device: Device (CPU or CUDA).
        class_names: List of class name strings for report generation.

    Returns:
        Dictionary of classification metrics.
    """
    model.eval()
    all_preds: List[int] = []
    all_targets: List[int] = []

    logger.info("Evaluating model on test dataset...")
    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(targets.numpy().tolist())

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)

    acc = float(accuracy_score(y_true, y_pred)) * 100.0
    prec_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0)) * 100.0
    prec_weighted = float(precision_score(y_true, y_pred, average="weighted", zero_division=0)) * 100.0
    rec_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0)) * 100.0
    rec_weighted = float(recall_score(y_true, y_pred, average="weighted", zero_division=0)) * 100.0
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0)) * 100.0
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0)) * 100.0

    conf_mat = confusion_matrix(y_true, y_pred).tolist()

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names if class_names else None,
        output_dict=True,
        zero_division=0
    )

    metrics = {
        "accuracy": round(acc, 3),
        "precision_macro": round(prec_macro, 3),
        "precision_weighted": round(prec_weighted, 3),
        "recall_macro": round(rec_macro, 3),
        "recall_weighted": round(rec_weighted, 3),
        "f1_macro": round(f1_macro, 3),
        "f1_weighted": round(f1_weighted, 3),
        "confusion_matrix": conf_mat,
        "classification_report": report_dict
    }

    logger.info(
        f"Test Evaluation: Acc: {acc:.2f}% | F1 (Macro): {f1_macro:.2f}% | "
        f"Precision (Macro): {prec_macro:.2f}% | Recall (Macro): {rec_macro:.2f}%"
    )
    return metrics


def benchmark_efficiency(
    model: nn.Module,
    device: torch.device,
    image_size: int = 224,
    warmup_runs: int = 15,
    test_runs: int = 50
) -> Dict[str, Any]:
    """
    Measures parameter counts, model memory size, average inference latency, and FPS.

    Args:
        model: PyTorch model.
        device: Device (CPU or CUDA).
        image_size: Input resolution (e.g., 224).
        warmup_runs: Initial iterations to warm up caches and GPU kernels.
        test_runs: Iterations for timing.

    Returns:
        Dictionary of efficiency metrics.
    """
    model.eval()
    model.to(device)

    total_params, trainable_params = count_parameters(model)
    param_size_mb = (total_params * 4) / (1024 * 1024)

    dummy_tensor = torch.randn(1, 3, image_size, image_size, device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(dummy_tensor)

    if device.type == "cuda":
        torch.cuda.synchronize()

    # Latency Timing
    latencies: List[float] = []
    with torch.no_grad():
        for _ in range(test_runs):
            t0 = time.perf_counter()
            _ = model(dummy_tensor)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)  # Convert to milliseconds

    mean_latency = float(np.mean(latencies))
    std_latency = float(np.std(latencies))
    fps = (1000.0 / mean_latency) if mean_latency > 0 else 0.0

    efficiency = {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "approx_model_size_mb": round(param_size_mb, 2),
        "device": str(device),
        "mean_latency_ms": round(mean_latency, 2),
        "std_latency_ms": round(std_latency, 2),
        "fps": round(fps, 1)
    }

    logger.info(
        f"Efficiency Benchmark ({device}): Params: {total_params:,} (~{param_size_mb:.2f} MB) | "
        f"Latency: {mean_latency:.2f} ms | FPS: {fps:.1f}"
    )
    return efficiency
