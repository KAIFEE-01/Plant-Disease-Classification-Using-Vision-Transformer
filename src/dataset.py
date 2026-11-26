"""
Dataset Pipeline Module:
Handles data integrity verification, corrupted image detection, duplicate hashing,
class distribution analysis, consistent class-to-index serialization, stratified splitting,
PyTorch dataset construction, and DataLoader creation.
"""

import os
import hashlib
import logging
from typing import Dict, List, Tuple, Optional, Any

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split

from src.utils import save_json, load_json

logger = logging.getLogger("PlantDiseaseKD")

# Standard extensions for image datasets
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class PlantDiseaseDataset(Dataset):
    """
    Standard PyTorch Dataset for Plant Disease Classification.
    Accepts explicit filepaths and integer labels, ensuring consistent class indexing.
    """
    def __init__(self, image_paths: List[str], labels: List[int], transform: Optional[transforms.Compose] = None):
        if len(image_paths) != len(labels):
            raise ValueError(f"Mismatch between images ({len(image_paths)}) and labels ({len(labels)}).")
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path = self.image_paths[idx]
        try:
            # Force RGB conversion to handle grayscale or 4-channel RGBA images cleanly
            with Image.open(img_path) as img:
                image = img.convert("RGB")
        except Exception as e:
            logger.error(f"Error loading image at {img_path}: {e}")
            raise e

        if self.transform is not None:
            image = self.transform(image)

        label = self.labels[idx]
        return image, label


def scan_and_audit_dataset(raw_dir: str) -> Tuple[List[str], List[str], List[str], List[str], List[Dict[str, str]]]:
    """
    Audits the dataset directory for data integrity:
    1. Validates image readability and detects corrupted files.
    2. Computes MD5 file checksums to detect duplicate images.
    3. Intra-class duplicates (same image, same label) are safely deduplicated.
    4. Cross-class duplicates (identical image with different labels) are FLAGGED for manual review
       and NOT silently deleted.

    Args:
        raw_dir: Path to directory organized into class subfolders.

    Returns:
        valid_paths: Clean, readable, validated image paths.
        valid_labels: Corresponding class folder names.
        corrupted_paths: Detected corrupted image paths.
        intra_duplicates: Safe intra-class duplicate paths.
        cross_duplicates: Flagged cross-class duplicate records for manual review.
    """
    if not os.path.exists(raw_dir):
        raise FileNotFoundError(f"Raw dataset directory does not exist: {raw_dir}")

    classes = [d for d in os.listdir(raw_dir) if os.path.isdir(os.path.join(raw_dir, d))]
    classes.sort()

    valid_paths: List[str] = []
    valid_labels: List[str] = []
    corrupted_paths: List[str] = []
    intra_duplicates: List[str] = []
    cross_duplicates: List[Dict[str, str]] = []
    hash_to_entry: Dict[str, Tuple[str, str]] = {}  # hash -> (filepath, class_name)

    logger.info(f"Scanning dataset across {len(classes)} classes in '{raw_dir}'...")

    for class_name in classes:
        class_folder = os.path.join(raw_dir, class_name)
        for fname in os.listdir(class_folder):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in VALID_EXTENSIONS:
                continue

            file_path = os.path.join(class_folder, fname)

            # 1. Integrity / Corruption Check
            try:
                with Image.open(file_path) as img:
                    img.verify()  # Structural integrity
                with Image.open(file_path) as img:
                    img.load()    # Pixel buffer verification
            except Exception as err:
                logger.warning(f"Corrupted image flagged: {file_path} - Reason: {err}")
                corrupted_paths.append(file_path)
                continue

            # 2. Duplicate Check using MD5 Hash
            try:
                with open(file_path, "rb") as f:
                    file_hash = hashlib.md5(f.read()).hexdigest()
            except Exception as err:
                logger.warning(f"Failed to compute hash for {file_path}: {err}")
                continue

            if file_hash in hash_to_entry:
                first_path, first_class = hash_to_entry[file_hash]
                if first_class == class_name:
                    # Intra-class duplicate: redundant copy within the same category
                    intra_duplicates.append(file_path)
                    logger.debug(f"Intra-class duplicate removed: {file_path} (Copy of {first_path})")
                    continue
                else:
                    # Cross-class duplicate: conflicting labels!
                    flag_entry = {
                        "file_path": file_path,
                        "class_name": class_name,
                        "conflicting_path": first_path,
                        "conflicting_class": first_class,
                        "md5_hash": file_hash
                    }
                    cross_duplicates.append(flag_entry)
                    logger.warning(
                        f"⚠️ CROSS-CLASS DUPLICATE FLAGGED FOR MANUAL REVIEW: "
                        f"'{file_path}' (Class: {class_name}) matches '{first_path}' (Class: {first_class})"
                    )
                    # Do not silently delete samples from different classes; retain flag for review
                    continue

            hash_to_entry[file_hash] = (file_path, class_name)
            valid_paths.append(file_path)
            valid_labels.append(class_name)

    logger.info(
        f"Audit Complete: {len(valid_paths)} valid images, "
        f"{len(corrupted_paths)} corrupted, {len(intra_duplicates)} intra-class duplicates removed, "
        f"{len(cross_duplicates)} cross-class duplicates FLAGGED for review."
    )
    return valid_paths, valid_labels, corrupted_paths, intra_duplicates, cross_duplicates


def generate_dataset_audit_report(
    raw_dir: str,
    train_data: Optional[Tuple[List[str], List[int]]] = None,
    val_data: Optional[Tuple[List[str], List[int]]] = None,
    test_data: Optional[Tuple[List[str], List[int]]] = None,
    class_to_idx: Optional[Dict[str, int]] = None,
    save_path: Optional[str] = "experiments/outputs/dataset_audit_report.json"
) -> Dict[str, Any]:
    """
    Compiles a comprehensive audit report detailing dataset integrity:
    - Total image count
    - Number of classes
    - Images per class
    - Corrupted image count and paths
    - Intra-class duplicate count
    - Cross-class duplicate count (flagged for manual review)
    - Train / Validation / Test distribution

    Args:
        raw_dir: Raw dataset folder.
        train_data: Optional (train_paths, train_targets).
        val_data: Optional (val_paths, val_targets).
        test_data: Optional (test_paths, test_targets).
        class_to_idx: Class name to integer mapping.
        save_path: Destination JSON file for persistent audit log.

    Returns:
        Structured audit dictionary.
    """
    valid_paths, valid_labels, corrupted, intra_dups, cross_dups = scan_and_audit_dataset(raw_dir)
    class_dist = get_class_distribution(valid_labels)

    total_scanned = len(valid_paths) + len(corrupted) + len(intra_dups) + len(cross_dups)

    report: Dict[str, Any] = {
        "dataset_path": os.path.abspath(raw_dir),
        "total_images_scanned": total_scanned,
        "clean_valid_images": len(valid_paths),
        "num_classes": len(class_dist),
        "images_per_class": class_dist,
        "corrupted_image_count": len(corrupted),
        "corrupted_image_paths": corrupted,
        "intra_class_duplicate_count": len(intra_dups),
        "cross_class_duplicate_count": len(cross_dups),
        "cross_class_duplicates_flagged_for_review": cross_dups,
    }

    # Add train/val/test split distributions if provided
    if train_data and val_data and test_data:
        idx_to_class = {v: k for k, v in class_to_idx.items()} if class_to_idx else {}

        def compute_subset_stats(data_tuple):
            paths, targets = data_tuple
            counts: Dict[str, int] = {}
            for t in targets:
                cname = idx_to_class.get(t, str(t))
                counts[cname] = counts.get(cname, 0) + 1
            return {"total": len(paths), "per_class": counts}

        report["split_distribution"] = {
            "train": compute_subset_stats(train_data),
            "val": compute_subset_stats(val_data),
            "test": compute_subset_stats(test_data),
            "total_split_samples": len(train_data[0]) + len(val_data[0]) + len(test_data[0])
        }

    if save_path:
        save_json(report, save_path)
        logger.info(f"Saved comprehensive dataset audit report to {save_path}")

    return report


def get_class_distribution(labels: List[str]) -> Dict[str, int]:
    """
    Analyzes class frequencies and prints distribution summaries.

    Args:
        labels: List of class name strings.

    Returns:
        Dictionary mapping class name to count.
    """
    distribution: Dict[str, int] = {}
    for lbl in labels:
        distribution[lbl] = distribution.get(lbl, 0) + 1

    sorted_dist = dict(sorted(distribution.items(), key=lambda item: item[1], reverse=True))
    min_count = min(sorted_dist.values()) if sorted_dist else 0
    max_count = max(sorted_dist.values()) if sorted_dist else 0
    imbalance_ratio = (max_count / min_count) if min_count > 0 else 0

    logger.info(
        f"Class Distribution: {len(sorted_dist)} classes. "
        f"Min: {min_count}, Max: {max_count}, Imbalance Ratio: {imbalance_ratio:.2f}"
    )
    return sorted_dist


def build_and_save_class_mapping(classes: List[str], save_path: str = "config/class_to_idx.json") -> Tuple[Dict[str, int], Dict[int, str]]:
    """
    Creates a deterministic alphabetical class-to-index mapping and saves it as JSON.
    This guarantees every model (Baseline, Teacher, Student) uses the exact same class index.

    Args:
        classes: List of unique class names.
        save_path: Destination JSON filepath.

    Returns:
        Tuple of (class_to_idx, idx_to_class).
    """
    sorted_classes = sorted(list(set(classes)))
    class_to_idx = {cls: idx for idx, cls in enumerate(sorted_classes)}
    idx_to_class = {idx: cls for idx, cls in enumerate(sorted_classes)}

    mapping_payload = {
        "num_classes": len(sorted_classes),
        "class_to_idx": class_to_idx,
        "idx_to_class": {str(k): v for k, v in idx_to_class.items()}
    }
    save_json(mapping_payload, save_path)
    logger.info(f"Saved consistent class mapping ({len(class_to_idx)} classes) to {save_path}")
    return class_to_idx, idx_to_class


def create_stratified_split(
    paths: List[str],
    labels: List[str],
    class_to_idx: Dict[str, int],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
) -> Tuple[Tuple[List[str], List[int]], Tuple[List[str], List[int]], Tuple[List[str], List[int]]]:
    """
    Partitions the dataset into 70% Train, 15% Validation, and 15% Test using
    stratified sampling to ensure balanced class distributions across all subsets.

    Args:
        paths: Image filepaths.
        labels: Class names.
        class_to_idx: Mapping from class name to integer index.
        train_ratio: Fraction for training (default: 0.70).
        val_ratio: Fraction for validation (default: 0.15).
        test_ratio: Fraction for testing (default: 0.15).
        seed: Random seed for reproducibility.

    Returns:
        ((train_paths, train_indices), (val_paths, val_indices), (test_paths, test_indices))
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-5, "Split ratios must sum to 1.0"
    target_indices = [class_to_idx[lbl] for lbl in labels]

    # Step 1: Split into Train and Temp (Val + Test)
    temp_ratio = val_ratio + test_ratio
    train_paths, temp_paths, train_targets, temp_targets = train_test_split(
        paths,
        target_indices,
        test_size=temp_ratio,
        stratify=target_indices,
        random_state=seed
    )

    # Step 2: Split Temp into Validation and Test (e.g. 0.15 / (0.15 + 0.15) = 0.5)
    test_relative_ratio = test_ratio / temp_ratio
    val_paths, test_paths, val_targets, test_targets = train_test_split(
        temp_paths,
        temp_targets,
        test_size=test_relative_ratio,
        stratify=temp_targets,
        random_state=seed
    )

    # Verification: Check for data leakage
    train_set, val_set, test_set = set(train_paths), set(val_paths), set(test_paths)
    assert train_set.isdisjoint(val_set), "CRITICAL: Data leakage detected between Train and Validation!"
    assert train_set.isdisjoint(test_set), "CRITICAL: Data leakage detected between Train and Test!"
    assert val_set.isdisjoint(test_set), "CRITICAL: Data leakage detected between Validation and Test!"

    logger.info(
        f"Stratified Split Created (Seed {seed}): "
        f"Train: {len(train_paths)} ({len(train_paths)/len(paths):.1%}), "
        f"Val: {len(val_paths)} ({len(val_paths)/len(paths):.1%}), "
        f"Test: {len(test_paths)} ({len(test_paths)/len(paths):.1%})"
    )
    return (train_paths, train_targets), (val_paths, val_targets), (test_paths, test_targets)


def get_data_transforms(
    image_size: int = 224,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
) -> Dict[str, transforms.Compose]:
    """
    Constructs torchvision transform pipelines for Training, Validation, and Inference.
    Training includes mild, domain-appropriate augmentations for leaf images.
    Validation and Inference use clean deterministic resizing and normalization.
    """
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    return {
        "train": train_transform,
        "val": val_test_transform,
        "test": val_test_transform
    }


def create_dataloaders(
    train_data: Tuple[List[str], List[int]],
    val_data: Tuple[List[str], List[int]],
    test_data: Tuple[List[str], List[int]],
    batch_size: int = 32,
    num_workers: int = 2,
    pin_memory: bool = True,
    image_size: int = 224,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Instantiates PyTorch DataLoaders for Train, Validation, and Test subsets.
    """
    transforms_dict = get_data_transforms(image_size=image_size, mean=mean, std=std)

    train_dataset = PlantDiseaseDataset(train_data[0], train_data[1], transform=transforms_dict["train"])
    val_dataset = PlantDiseaseDataset(val_data[0], val_data[1], transform=transforms_dict["val"])
    test_dataset = PlantDiseaseDataset(test_data[0], test_data[1], transform=transforms_dict["test"])

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )

    return train_loader, val_loader, test_loader
