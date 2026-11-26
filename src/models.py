"""
Model Architecture Module:
Implements model builders for:
1. Baseline: MobileNetV3-Small
2. Teacher: ResNet50 (with freezing functionality for KD)
3. Student: MobileViT-XXS (Hybrid CNN-Vision Transformer)
"""

import logging
from typing import Dict, Any, Tuple

import torch
import torch.nn as nn
import timm

logger = logging.getLogger("PlantDiseaseKD")


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """
    Counts total parameters and trainable parameters.

    Args:
        model: PyTorch model.

    Returns:
        (total_params, trainable_params)
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def build_baseline_model(num_classes: int = 38, pretrained: bool = True, dropout: float = 0.2) -> nn.Module:
    """
    Constructs the MobileNetV3-Small reference baseline model.

    Args:
        num_classes: Number of disease categories in dataset.
        pretrained: If True, loads ImageNet pretrained weights.
        dropout: Classifier dropout probability.

    Returns:
        nn.Module: MobileNetV3-Small classifier.
    """
    logger.info(f"Building MobileNetV3-Small Baseline (classes={num_classes}, pretrained={pretrained})...")
    model = timm.create_model(
        "mobilenetv3_small_100",
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=dropout
    )
    total, trainable = count_parameters(model)
    logger.info(f"MobileNetV3-Small built. Total params: {total:,} | Trainable params: {trainable:,}")
    return model


def freeze_model_for_kd(model: nn.Module) -> nn.Module:
    """
    Completely freezes all model parameters and sets eval mode for use
    as a static teacher in Knowledge Distillation.

    Args:
        model: PyTorch model (e.g. ResNet50).

    Returns:
        Frozen model in eval mode.
    """
    for param in model.parameters():
        param.requires_grad = False
    model.eval()
    logger.info("Teacher network successfully frozen for Knowledge Distillation (requires_grad=False, eval mode).")
    return model


def unfreeze_model(model: nn.Module) -> nn.Module:
    """
    Sets all model parameters to requires_grad=True and sets train mode.

    Args:
        model: PyTorch model.

    Returns:
        Trainable model in train mode.
    """
    for param in model.parameters():
        param.requires_grad = True
    model.train()
    logger.info("Model parameters unfrozen and set to train mode.")
    return model


def build_teacher_model(
    num_classes: int = 38,
    pretrained: bool = True,
    freeze: bool = False,
    dropout: float = 0.3
) -> nn.Module:
    """
    Constructs the ResNet50 teacher network:
    - Loads ImageNet pretrained weights.
    - Replaces the final classification head with `num_classes` outputs.
    - During teacher training (freeze=False), all parameters are trainable (requires_grad=True).
    - When starting Knowledge Distillation, call `freeze_model_for_kd(teacher)` to freeze weights.

    Args:
        num_classes: Number of disease categories in dataset.
        pretrained: If True, loads ImageNet pretrained weights.
        freeze: If True, freezes all parameters immediately.
        dropout: Classifier dropout probability.

    Returns:
        nn.Module: ResNet50 teacher model.
    """
    logger.info(f"Building ResNet50 Teacher (classes={num_classes}, pretrained={pretrained}, freeze={freeze})...")
    model = timm.create_model(
        "resnet50",
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=dropout
    )

    if freeze:
        freeze_model_for_kd(model)
    else:
        # Guarantee all parameters are trainable during teacher training phase
        for param in model.parameters():
            param.requires_grad = True
        model.train()

    total, trainable = count_parameters(model)
    logger.info(f"ResNet50 Teacher built. Total params: {total:,} | Trainable params: {trainable:,}")
    return model


def build_student_model(num_classes: int = 38, pretrained: bool = True, dropout: float = 0.1) -> nn.Module:
    """
    Constructs the MobileViT-XXS hybrid vision transformer student architecture.
    Combines local CNN stems with MobileViT transformer blocks for global attention.

    Args:
        num_classes: Number of disease categories in dataset.
        pretrained: If True, loads ImageNet pretrained weights.
        dropout: Classifier dropout probability.

    Returns:
        nn.Module: MobileViT-XXS model.
    """
    logger.info(f"Building MobileViT-XXS Student (classes={num_classes}, pretrained={pretrained})...")
    try:
        model = timm.create_model(
            "mobilevit_xxs",
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=dropout
        )
    except Exception as e:
        logger.error(
            f"Failed to instantiate 'mobilevit_xxs' via timm: {e}. "
            "Verify that timm>=0.9.0 is installed and internet is accessible for pretrained weights."
        )
        raise e

    total, trainable = count_parameters(model)
    logger.info(f"MobileViT-XXS Student built. Total params: {total:,} | Trainable params: {trainable:,}")
    return model


def verify_mobilevit_architecture(num_classes: int = 38, image_size: int = 224) -> Dict[str, Any]:
    """
    Explicit verification test for MobileViT-XXS architecture:
    1. Confirms architecture availability in timm.
    2. Instantiates model with requested class count.
    3. Passes a synthetic batch tensor through forward pass to verify input-output dimensional contract.
    4. Measures model size in MB and parameter counts.

    Returns:
        Dictionary summarizing verification details.
    """
    logger.info("Initiating MobileViT-XXS architecture verification...")
    # Check timm model list
    available_models = timm.list_models("*mobilevit_xxs*", pretrained=True)
    if not available_models:
        raise RuntimeError("MobileViT-XXS pretrained architecture not found in timm!")

    model = build_student_model(num_classes=num_classes, pretrained=False)
    model.eval()

    dummy_input = torch.randn(2, 3, image_size, image_size)
    with torch.no_grad():
        output = model(dummy_input)

    expected_shape = (2, num_classes)
    assert output.shape == expected_shape, (
        f"MobileViT-XXS forward dimension mismatch: Expected {expected_shape}, got {output.shape}"
    )

    total_params, trainable_params = count_parameters(model)
    # Estimate size in MB (float32 = 4 bytes per param)
    size_mb = (total_params * 4) / (1024 * 1024)

    results = {
        "architecture": "mobilevit_xxs",
        "timm_registered_names": available_models,
        "input_shape": list(dummy_input.shape),
        "output_shape": list(output.shape),
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "approx_model_size_mb": round(size_mb, 2),
        "verified": True
    }
    logger.info(
        f"MobileViT-XXS Verified Successfully! "
        f"Params: {total_params:,} (~{size_mb:.2f} MB), Output: {list(output.shape)}"
    )
    return results
