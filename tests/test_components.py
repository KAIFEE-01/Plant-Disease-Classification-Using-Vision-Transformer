"""
Component Test Suite:
Validates configuration loading, model builders (Baseline, Teacher, MobileViT-XXS),
Teacher trainability vs freezing, Hinton Knowledge Distillation loss,
dataset pipeline (corrupt images, intra-class vs cross-class duplicate detection),
dataset audit reporting, and checkpoint structure validation.
"""

import os
import shutil
import tempfile
import unittest
import json

import torch
import torch.nn as nn
from PIL import Image

from src.utils import (
    load_config,
    set_seed,
    get_device,
    save_checkpoint,
    validate_checkpoint_structure
)
from src.models import (
    build_baseline_model,
    build_teacher_model,
    build_student_model,
    freeze_model_for_kd,
    unfreeze_model,
    verify_mobilevit_architecture,
    count_parameters
)
from src.distillation import KnowledgeDistillationLoss, extract_teacher_predictions
from src.dataset import (
    scan_and_audit_dataset,
    generate_dataset_audit_report,
    build_and_save_class_mapping,
    create_stratified_split,
    get_data_transforms,
    PlantDiseaseDataset,
    create_dataloaders
)


class TestPlantDiseaseKDProject(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        set_seed(42)

    def test_01_config_loading(self):
        """Verifies that config.yaml loads properly with all required sections."""
        config = load_config("config/config.yaml")
        self.assertIn("project", config)
        self.assertIn("system", config)
        self.assertIn("dataset", config)
        self.assertIn("models", config)
        self.assertIn("distillation", config)
        self.assertIn("training", config)
        self.assertEqual(config["dataset"]["image_size"], 224)
        self.assertEqual(config["distillation"]["temperature"], 4.0)

    def test_02_mobilevit_architecture_verification(self):
        """
        Critical Requirement: Verify MobileViT-XXS architecture in timm,
        check parameter count, and test forward pass shape contract.
        """
        results = verify_mobilevit_architecture(num_classes=38, image_size=224)
        self.assertTrue(results["verified"])
        self.assertEqual(results["output_shape"], [2, 38])
        # MobileViT-XXS has ~963K parameters with a 38-class head (~1.3M with 1000 classes)
        self.assertGreater(results["total_parameters"], 900_000)
        self.assertLess(results["total_parameters"], 2_000_000)

    def test_03_baseline_model(self):
        """Verifies MobileNetV3-Small baseline builder and forward pass."""
        model = build_baseline_model(num_classes=38, pretrained=False)
        model.eval()
        dummy_input = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            output = model(dummy_input)
        self.assertEqual(output.shape, (2, 38))

    def test_04_teacher_trainability(self):
        """
        Verifies that ResNet50 teacher is fully trainable during its training phase:
        - Output dimension matches 38 classes.
        - Parameters have requires_grad=True.
        - Backward pass computes gradients.
        """
        teacher = build_teacher_model(num_classes=38, pretrained=False, freeze=False)
        self.assertTrue(teacher.training)
        
        # Verify trainable parameters
        total, trainable = count_parameters(teacher)
        self.assertEqual(total, trainable)
        self.assertGreater(trainable, 20_000_000)

        # Forward + backward pass to confirm gradients update
        dummy_input = torch.randn(2, 3, 224, 224)
        dummy_targets = torch.tensor([1, 10], dtype=torch.long)
        criterion = nn.CrossEntropyLoss()
        
        outputs = teacher(dummy_input)
        self.assertEqual(outputs.shape, (2, 38))
        loss = criterion(outputs, dummy_targets)
        loss.backward()

        # Check that classification head has gradients
        last_param = list(teacher.parameters())[-1]
        self.assertIsNotNone(last_param.grad)

    def test_04b_teacher_freezing_for_kd(self):
        """
        Verifies that ResNet50 teacher freezes completely when preparing for Knowledge Distillation:
        - All parameters have requires_grad=False.
        - Model is in eval mode.
        """
        teacher = build_teacher_model(num_classes=38, pretrained=False, freeze=False)
        freeze_model_for_kd(teacher)

        self.assertFalse(teacher.training)
        total, trainable = count_parameters(teacher)
        self.assertEqual(trainable, 0)
        for param in teacher.parameters():
            self.assertFalse(param.requires_grad)

        # Confirm extraction helper works cleanly
        dummy_input = torch.randn(2, 3, 224, 224)
        logits = extract_teacher_predictions(teacher, dummy_input)
        self.assertEqual(logits.shape, (2, 38))

    def test_05_kd_loss(self):
        """
        Verifies Hinton KD Loss:
        L_total = alpha * L_hard + (1 - alpha) * (T^2) * L_soft
        Checks backward gradient flow into student logits.
        """
        kd_loss_fn = KnowledgeDistillationLoss(temperature=4.0, alpha=0.5)
        student_logits = torch.randn(4, 38, requires_grad=True)
        teacher_logits = torch.randn(4, 38)
        targets = torch.tensor([0, 5, 12, 37], dtype=torch.long)

        loss, metrics = kd_loss_fn(student_logits, teacher_logits, targets)
        self.assertGreater(loss.item(), 0.0)
        self.assertIn("loss_hard", metrics)
        self.assertIn("loss_soft", metrics)
        self.assertIn("loss_total", metrics)

        # Test backward pass
        loss.backward()
        self.assertIsNotNone(student_logits.grad)
        self.assertEqual(student_logits.grad.shape, student_logits.shape)

    def test_06_dataset_pipeline_dummy(self):
        """
        Verifies data integrity audit, corrupted image filtering,
        intra-class duplicate deduplication, cross-class duplicate flagging,
        class mapping generation, stratified splitting, and audit reporting.
        """
        temp_dir = tempfile.mkdtemp(prefix="test_plant_village_")
        try:
            classes = ["Apple___healthy", "Corn___Common_rust", "Tomato___Early_blight"]
            for c_idx, cls_name in enumerate(classes):
                cls_folder = os.path.join(temp_dir, cls_name)
                os.makedirs(cls_folder, exist_ok=True)
                for i in range(8):
                    r = (c_idx * 70 + i * 5) % 256
                    g = (c_idx * 50 + i * 8) % 256
                    b = (c_idx * 30 + i * 11) % 256
                    img = Image.new("RGB", (64, 64), color=(r, g, b))
                    img.save(os.path.join(cls_folder, f"img_{i}.jpg"))

            # 1. Introduce 1 corrupted file
            corrupt_path = os.path.join(temp_dir, classes[0], "corrupt.jpg")
            with open(corrupt_path, "wb") as f:
                f.write(b"NOT_A_VALID_JPEG_HEADER_RANDOM_GARBAGE")

            # 2. Introduce 1 intra-class duplicate (copy within Corn)
            dup_source = os.path.join(temp_dir, classes[1], "img_0.jpg")
            dup_target = os.path.join(temp_dir, classes[1], "img_0_copy.jpg")
            shutil.copyfile(dup_source, dup_target)

            # 3. Introduce 1 cross-class duplicate (copy Apple image into Tomato with different label)
            cross_src = os.path.join(temp_dir, classes[0], "img_1.jpg")
            cross_dest = os.path.join(temp_dir, classes[2], "img_1_cross_copy.jpg")
            shutil.copyfile(cross_src, cross_dest)

            # Audit
            valid_paths, valid_labels, corrupted, intra_dups, cross_dups = scan_and_audit_dataset(temp_dir)
            self.assertEqual(len(corrupted), 1)
            self.assertEqual(len(intra_dups), 1)
            self.assertEqual(len(cross_dups), 1)
            # Verify cross-class duplicate was flagged with conflict details rather than silently deleted
            self.assertEqual(cross_dups[0]["conflicting_class"], "Apple___healthy")
            self.assertEqual(cross_dups[0]["class_name"], "Tomato___Early_blight")

            # Class mapping
            mapping_json = os.path.join(temp_dir, "class_to_idx.json")
            c2i, i2c = build_and_save_class_mapping(classes, save_path=mapping_json)
            self.assertEqual(len(c2i), 3)

            # Stratified split (70/15/15)
            train, val, test = create_stratified_split(
                valid_paths, valid_labels, c2i,
                train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42
            )
            self.assertEqual(len(train[0]) + len(val[0]) + len(test[0]), 24)

            # Full audit report verification
            audit_json = os.path.join(temp_dir, "audit_report.json")
            report = generate_dataset_audit_report(
                temp_dir, train_data=train, val_data=val, test_data=test,
                class_to_idx=c2i, save_path=audit_json
            )
            self.assertIn("total_images_scanned", report)
            self.assertIn("num_classes", report)
            self.assertIn("images_per_class", report)
            self.assertIn("corrupted_image_count", report)
            self.assertIn("intra_class_duplicate_count", report)
            self.assertIn("cross_class_duplicate_count", report)
            self.assertIn("split_distribution", report)
            self.assertEqual(report["cross_class_duplicate_count"], 1)

        finally:
            shutil.rmtree(temp_dir)

    def test_07_notebook_validity(self):
        """Verifies that plant_disease_training.ipynb is a valid Jupyter Notebook."""
        nb_path = "notebooks/plant_disease_training.ipynb"
        self.assertTrue(os.path.exists(nb_path))
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        self.assertIn("cells", nb)
        self.assertIn("metadata", nb)
        self.assertEqual(nb["metadata"]["accelerator"], "GPU")
        self.assertGreater(len(nb["cells"]), 5)

    def test_08_checkpoint_validation(self):
        """
        Verifies checkpoint validation:
        - Checkpoint contains model weights, architecture name, class mapping, preprocessing.
        - Missing keys trigger ValueError.
        """
        temp_dir = tempfile.mkdtemp(prefix="test_ckpt_")
        try:
            model = build_student_model(num_classes=3, pretrained=False)
            dummy_state = {
                "model_state_dict": model.state_dict(),
                "architecture": "mobilevit_xxs",
                "class_to_idx": {"c0": 0, "c1": 1, "c2": 2},
                "preprocessing": {
                    "image_size": 224,
                    "mean": [0.485, 0.456, 0.406],
                    "std": [0.229, 0.224, 0.225]
                },
                "epoch": 5,
                "best_val_acc": 92.5
            }
            ckpt_path = save_checkpoint(dummy_state, is_best=True, checkpoint_dir=temp_dir)
            validated = validate_checkpoint_structure(ckpt_path)
            self.assertTrue(validated["valid"])
            self.assertEqual(validated["architecture"], "mobilevit_xxs")
            self.assertEqual(validated["num_classes"], 3)
            self.assertEqual(validated["preprocessing"]["image_size"], 224)

            # Test invalid checkpoint missing 'architecture'
            invalid_state = {"model_state_dict": model.state_dict()}
            bad_path = os.path.join(temp_dir, "bad_ckpt.pth")
            torch.save(invalid_state, bad_path)
            with self.assertRaises(ValueError):
                validate_checkpoint_structure(bad_path)

        finally:
            shutil.rmtree(temp_dir)


if __name__ == "__main__":
    unittest.main()
