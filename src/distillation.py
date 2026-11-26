"""
Knowledge Distillation Module:
Implements the Hinton Knowledge Distillation loss combining:
1. Hard classification loss (CrossEntropyLoss with true labels)
2. Soft distillation loss (KLDivLoss with temperature-softened teacher probabilities scaled by T^2)
"""

import logging
from typing import Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("PlantDiseaseKD")


class KnowledgeDistillationLoss(nn.Module):
    """
    Computes Hinton Knowledge Distillation Loss:
    L_total = alpha * L_hard + (1 - alpha) * (T^2) * L_soft

    Where:
    - L_hard: CrossEntropyLoss between student logits and ground truth labels.
    - L_soft: KLDivLoss between log_softmax(student_logits / T) and softmax(teacher_logits / T).
    - T: Temperature hyperparameter (T > 1 softens the probability distribution).
    - T^2: Scaling factor that keeps gradients balanced when varying temperature.
    - alpha: Weight given to hard ground-truth labels vs softened dark knowledge.
    """
    def __init__(self, temperature: float = 4.0, alpha: float = 0.5):
        super(KnowledgeDistillationLoss, self).__init__()
        if temperature <= 0:
            raise ValueError(f"Temperature must be strictly positive, got {temperature}")
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"Alpha must be in range [0.0, 1.0], got {alpha}")

        self.temperature = float(temperature)
        self.alpha = float(alpha)
        self.ce_loss = nn.CrossEntropyLoss()
        self.kl_loss = nn.KLDivLoss(reduction="batchmean")

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        targets: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Calculates combined distillation loss.

        Args:
            student_logits: Raw prediction tensor from student model [BatchSize, NumClasses].
            teacher_logits: Raw prediction tensor from frozen teacher [BatchSize, NumClasses].
            targets: Ground-truth target indices [BatchSize].

        Returns:
            loss: Total scalar loss tensor (differentiable).
            metrics: Dictionary containing scalar values of L_hard, L_soft, and L_total for logging.
        """
        if student_logits.shape != teacher_logits.shape:
            raise ValueError(
                f"Logit shape mismatch: Student {student_logits.shape} vs Teacher {teacher_logits.shape}. "
                "Ensure both models have identical class heads and ordering."
            )

        # 1. Hard label loss: Standard Cross Entropy
        loss_hard = self.ce_loss(student_logits, targets)

        # 2. Soft label distillation loss: KL Divergence on softened distributions
        # Student: log-probabilities at temperature T
        student_log_probs = F.log_softmax(student_logits / self.temperature, dim=1)
        # Teacher: probabilities at temperature T
        teacher_probs = F.softmax(teacher_logits / self.temperature, dim=1)

        loss_soft = self.kl_loss(student_log_probs, teacher_probs)

        # 3. Total loss with T^2 gradient scaling
        loss_total = (self.alpha * loss_hard) + ((1.0 - self.alpha) * (self.temperature ** 2) * loss_soft)

        metrics = {
            "loss_total": loss_total.item(),
            "loss_hard": loss_hard.item(),
            "loss_soft": loss_soft.item()
        }
        return loss_total, metrics


def extract_teacher_predictions(teacher: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """
    Executes a memory-efficient forward pass through the teacher network.
    Guarantees:
    - Teacher is evaluated in eval mode.
    - No gradients are computed or tracked (zero computational graph overhead).
    
    Args:
        teacher: Pretrained ResNet50 teacher model.
        images: Input batch tensor [BatchSize, 3, H, W].

    Returns:
        torch.Tensor: Frozen teacher logits [BatchSize, NumClasses].
    """
    teacher.eval()
    with torch.no_grad():
        teacher_logits = teacher(images)
    return teacher_logits
