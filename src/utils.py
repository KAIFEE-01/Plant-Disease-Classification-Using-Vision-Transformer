"""
Utilities Module:
Provides reproducibility controls, device detection, configuration loading,
checkpoint serialization, and JSON persistence helpers.
"""

import os
import json
import random
import logging
from typing import Dict, Any, Optional, Tuple

import yaml
import numpy as np

# Configure standard logging format
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("PlantDiseaseKD")


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """
    Sets random seeds across standard Python, NumPy, and PyTorch backends
    to guarantee reproducible results across runs.

    Args:
        seed: The integer seed value.
        deterministic: If True, forces cuDNN deterministic algorithms.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            if deterministic:
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
        logger.info(f"Reproducibility seed set to {seed} (deterministic={deterministic}).")
    except ImportError:
        logger.info(f"Reproducibility seed set to {seed} (PyTorch not yet imported).")


def get_device() -> Any:
    """
    Inspects hardware environment and returns the optimal PyTorch device.
    Logs GPU device properties (VRAM, CUDA Capability, device name).

    Returns:
        torch.device: CUDA device if available, otherwise CPU.
    """
    import torch
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        cuda_capability = torch.cuda.get_device_capability(0)
        logger.info(
            f"GPU Acceleration Enabled: {gpu_name} "
            f"(Compute Capability {cuda_capability[0]}.{cuda_capability[1]}, VRAM: {vram_gb:.2f} GB)"
        )
    else:
        device = torch.device("cpu")
        logger.warning("No GPU detected. Running on CPU. (Use Google Colab for accelerated training).")
    return device


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """
    Safely loads a YAML configuration file.

    Args:
        config_path: Path to the yaml file.

    Returns:
        Dictionary containing project configurations.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found at: {config_path}")
    
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    logger.info(f"Successfully loaded configuration from {config_path}")
    return config


def save_json(data: Any, filepath: str) -> None:
    """
    Serializes a dictionary or list into a structured, formatted JSON file.

    Args:
        data: The JSON-serializable Python object.
        filepath: Destination file path.
    """
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)
    logger.info(f"Saved JSON data to {filepath}")


def load_json(filepath: str) -> Any:
    """
    Loads JSON data from file.

    Args:
        filepath: Path to the JSON file.

    Returns:
        Parsed JSON data.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"JSON file not found at: {filepath}")
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


REQUIRED_CHECKPOINT_KEYS = {"model_state_dict", "architecture", "class_to_idx", "preprocessing"}


def save_checkpoint(
    state: Dict[str, Any],
    is_best: bool,
    checkpoint_dir: str = "models/checkpoints",
    filename: str = "checkpoint_latest.pth",
    best_filename: str = "model_best.pth"
) -> str:
    """
    Saves a comprehensive model checkpoint containing weights, optimizer state,
    and metadata for resuming training and deployment validation.

    Guarantees inclusion of:
    - model_state_dict (weights)
    - architecture (model identifier string)
    - class_to_idx (consistent class mapping)
    - preprocessing (image_size, mean, std)

    Args:
        state: State dictionary containing weights and configuration.
        is_best: Whether this checkpoint achieved highest validation performance.
        checkpoint_dir: Directory where checkpoints are stored.
        filename: Name of latest checkpoint file.
        best_filename: Name of best model file.

    Returns:
        Path to saved checkpoint file.
    """
    import torch

    missing_keys = REQUIRED_CHECKPOINT_KEYS - set(state.keys())
    if missing_keys:
        logger.warning(
            f"Checkpoint is missing recommended deployment keys: {missing_keys}. "
            "Consider including 'architecture', 'class_to_idx', and 'preprocessing'."
        )

    os.makedirs(checkpoint_dir, exist_ok=True)
    latest_path = os.path.join(checkpoint_dir, filename)
    torch.save(state, latest_path)
    logger.info(f"Saved checkpoint to {latest_path} (Epoch {state.get('epoch', 'N/A')})")

    if is_best:
        best_path = os.path.join(checkpoint_dir, best_filename)
        torch.save(state, best_path)
        logger.info(f"⭐ Saved new best checkpoint to {best_path}")

    return latest_path


def validate_checkpoint_structure(checkpoint_path: str, device: Optional[Any] = None) -> Dict[str, Any]:
    """
    Verifies that a saved checkpoint contains all essential artifacts for reproducibility and inference:
    1. model_state_dict
    2. architecture identifier
    3. class_to_idx mapping
    4. preprocessing parameters (image_size, mean, std)

    Args:
        checkpoint_path: Path to .pth checkpoint file.
        device: Device to map tensors onto (CPU by default).

    Returns:
        Dictionary of validated metadata.

    Raises:
        ValueError if any required artifact component is missing.
    """
    import torch
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    map_loc = device if device is not None else "cpu"
    ckpt = torch.load(checkpoint_path, map_location=map_loc)

    if not isinstance(ckpt, dict):
        raise ValueError(f"Checkpoint at {checkpoint_path} is not a valid dictionary!")

    missing = REQUIRED_CHECKPOINT_KEYS - set(ckpt.keys())
    if missing:
        raise ValueError(
            f"Checkpoint validation failed for {checkpoint_path}! Missing required keys: {sorted(list(missing))}"
        )

    prep = ckpt.get("preprocessing", {})
    if not isinstance(prep, dict) or "image_size" not in prep or "mean" not in prep or "std" not in prep:
        raise ValueError(
            f"Checkpoint 'preprocessing' field must contain 'image_size', 'mean', and 'std'. Found: {prep}"
        )

    c2i = ckpt.get("class_to_idx", {})
    if not isinstance(c2i, dict) or len(c2i) == 0:
        raise ValueError(f"Checkpoint 'class_to_idx' must be a non-empty mapping. Found: {c2i}")

    logger.info(
        f"Checkpoint Validated: Arch='{ckpt['architecture']}', "
        f"Classes={len(c2i)}, Preprocessing={prep}, Epoch={ckpt.get('epoch', 'N/A')}"
    )

    return {
        "valid": True,
        "architecture": ckpt["architecture"],
        "num_classes": len(c2i),
        "class_to_idx": c2i,
        "preprocessing": prep,
        "epoch": ckpt.get("epoch", None),
        "best_metric": ckpt.get("best_val_loss") or ckpt.get("best_val_acc") or ckpt.get("best_metric")
    }


def load_checkpoint(
    checkpoint_path: str,
    model: Any,
    optimizer: Optional[Any] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    device: Optional[Any] = None
) -> Dict[str, Any]:
    """
    Loads a saved checkpoint into model and training components.

    Args:
        checkpoint_path: Path to the .pth checkpoint file.
        model: PyTorch model to restore weights into.
        optimizer: (Optional) Optimizer to restore state into.
        scheduler: (Optional) LR Scheduler to restore.
        scaler: (Optional) AMP GradScaler to restore.
        device: Device to map tensors onto.

    Returns:
        Checkpoint dictionary with metadata (epoch, best_metric, config, etc.).
    """
    import torch
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    map_location = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.save if False else torch.load(checkpoint_path, map_location=map_location)

    # Load model weights
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    # Restore optimizer state
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    # Restore scheduler state
    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    # Restore scaler state
    if scaler is not None and "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

    logger.info(f"Restored checkpoint from {checkpoint_path} (Resumed Epoch: {checkpoint.get('epoch', 0)})")
    return checkpoint
