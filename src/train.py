"""
Training Engine Module:
Provides modular training loops for:
1. Standard model training (Baseline or standalone Student)
2. Knowledge Distillation training (Student guided by frozen Teacher)
3. Validation and checkpoint management with Automatic Mixed Precision (AMP).
"""

import time
import logging
from typing import Dict, Any, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.distillation import KnowledgeDistillationLoss, extract_teacher_predictions
from src.utils import save_checkpoint

logger = logging.getLogger("PlantDiseaseKD")


def train_one_epoch_standard(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
    clip_norm: float = 1.0
) -> Tuple[float, float]:
    """
    Executes one standard training epoch across the dataset.

    Returns:
        (avg_loss, accuracy_percentage)
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    use_amp = (scaler is not None and device.type == "cuda")

    pbar = tqdm(dataloader, desc="Standard Train Epoch", leave=False)
    for images, targets in pbar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.amp.autocast(device_type="cuda"):
                outputs = model(images)
                loss = criterion(outputs, targets)
            scaler.scale(loss).backward()
            if clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            if clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)

        pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{(correct/total)*100:.2f}%"})

    epoch_loss = running_loss / total if total > 0 else 0.0
    epoch_acc = (correct / total) * 100.0 if total > 0 else 0.0
    return epoch_loss, epoch_acc


def train_one_epoch_distillation(
    student: nn.Module,
    teacher: nn.Module,
    dataloader: DataLoader,
    kd_criterion: KnowledgeDistillationLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
    clip_norm: float = 1.0
) -> Tuple[float, float, float, float]:
    """
    Executes one Knowledge Distillation training epoch.
    The teacher model is strictly evaluated in eval mode with no gradients.

    Returns:
        (epoch_total_loss, epoch_hard_loss, epoch_soft_loss, student_accuracy_percentage)
    """
    student.train()
    teacher.eval()  # Freeze teacher runtime mode

    total_loss_sum = 0.0
    hard_loss_sum = 0.0
    soft_loss_sum = 0.0
    correct = 0
    total = 0

    use_amp = (scaler is not None and device.type == "cuda")

    pbar = tqdm(dataloader, desc="KD Train Epoch", leave=False)
    for images, targets in pbar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        # 1. Forward pass on teacher (strictly without gradient computation)
        with torch.no_grad():
            teacher_logits = teacher(images)

        # 2. Forward pass on student (with AMP if enabled)
        if use_amp:
            with torch.amp.autocast(device_type="cuda"):
                student_logits = student(images)
                loss, metrics = kd_criterion(student_logits, teacher_logits, targets)
            scaler.scale(loss).backward()
            if clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            student_logits = student(images)
            loss, metrics = kd_criterion(student_logits, teacher_logits, targets)
            loss.backward()
            if clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(student.parameters(), clip_norm)
            optimizer.step()

        batch_size = images.size(0)
        total_loss_sum += metrics["loss_total"] * batch_size
        hard_loss_sum += metrics["loss_hard"] * batch_size
        soft_loss_sum += metrics["loss_soft"] * batch_size

        _, preds = torch.max(student_logits, 1)
        correct += (preds == targets).sum().item()
        total += batch_size

        pbar.set_postfix({
            "total_loss": f"{metrics['loss_total']:.4f}",
            "hard": f"{metrics['loss_hard']:.4f}",
            "soft": f"{metrics['loss_soft']:.4f}",
            "acc": f"{(correct/total)*100:.2f}%"
        })

    avg_total = total_loss_sum / total if total > 0 else 0.0
    avg_hard = hard_loss_sum / total if total > 0 else 0.0
    avg_soft = soft_loss_sum / total if total > 0 else 0.0
    acc = (correct / total) * 100.0 if total > 0 else 0.0
    return avg_total, avg_hard, avg_soft, acc


def validate_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, float]:
    """
    Evaluates model performance on the validation dataset.

    Returns:
        (val_loss, val_accuracy_percentage)
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, targets)

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)

    val_loss = running_loss / total if total > 0 else 0.0
    val_acc = (correct / total) * 100.0 if total > 0 else 0.0
    return val_loss, val_acc
