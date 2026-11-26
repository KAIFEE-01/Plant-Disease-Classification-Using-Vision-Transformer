"""
Streamlit Web Application:
Interactive inference frontend for Plant Disease Classification.
Uses solely the compact distilled MobileViT-XXS student model.
"""

import os
import json
import logging
from typing import Dict, Any, Optional

import streamlit as st
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

# Set page layout and aesthetics
st.set_page_config(
    page_title="Plant Disease Diagnosis | MobileViT-XXS",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Constants & Defaults matching training config
IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEFAULT_MAPPING_PATH = "config/class_to_idx.json"
DEFAULT_CHECKPOINT_PATH = "models/checkpoints/mobilevit_xxs_distilled_best.pth"


@st.cache_data
def load_class_mapping(mapping_path: str = DEFAULT_MAPPING_PATH, checkpoint_path: str = DEFAULT_CHECKPOINT_PATH) -> Optional[Dict[int, str]]:
    """Loads consistent class mapping from checkpoint metadata or fallback JSON."""
    if os.path.exists(checkpoint_path):
        try:
            ckpt = torch.load(checkpoint_path, map_location="cpu")
            if isinstance(ckpt, dict) and "class_to_idx" in ckpt:
                c2i = ckpt["class_to_idx"]
                return {idx: cls_name for cls_name, idx in c2i.items()}
        except Exception:
            pass

    if os.path.exists(mapping_path):
        try:
            with open(mapping_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            idx_to_class = {int(k): v for k, v in data.get("idx_to_class", {}).items()}
            return idx_to_class
        except Exception:
            pass
    return None


@st.cache_resource
def load_student_model(checkpoint_path: str, num_classes: int) -> Optional[torch.nn.Module]:
    """
    Loads solely the compact MobileViT-XXS student model for inference on CPU.
    """
    if not os.path.exists(checkpoint_path):
        return None

    import timm
    model = timm.create_model("mobilevit_xxs", pretrained=False, num_classes=num_classes)
    checkpoint = torch.load(checkpoint_path, map_location=torch.device("cpu"))
    
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    return model


def get_inference_transform(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Returns exact preprocessing pipeline used during model evaluation."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])


def main():
    st.title("🌿 Plant Disease Diagnosis System")
    st.markdown(
        "**Lightweight Edge Vision Diagnostic System** powered by **MobileViT-XXS** "
        "and **Knowledge Distillation**."
    )

    # Sidebar configuration
    st.sidebar.header("⚙️ System Configuration")
    checkpoint_file = st.sidebar.text_input("Model Checkpoint Path", DEFAULT_CHECKPOINT_PATH)
    mapping_file = st.sidebar.text_input("Class Mapping Path", DEFAULT_MAPPING_PATH)

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**Architecture:** MobileViT-XXS  \n"
        "**Input Resolution:** 224 x 224 px  \n"
        "**Training:** Distilled from ResNet50 on Google Colab"
    )

    class_mapping = load_class_mapping(mapping_file, checkpoint_file)
    if class_mapping is None:
        st.warning(
            f"⚠️ Class mapping file not found at `{mapping_file}`. "
            "Please run the dataset preprocessing pipeline or Colab notebook first to generate `config/class_to_idx.json`."
        )
        num_classes = 38
    else:
        num_classes = len(class_mapping)

    model = load_student_model(checkpoint_file, num_classes)

    # Main layout columns
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("📸 Upload Leaf Image")
        uploaded_file = st.file_uploader(
            "Choose a clear leaf photograph (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"]
        )

        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded Leaf Photograph", use_container_width=True)

    with col2:
        st.subheader("📊 Diagnostic Output")

        if uploaded_file is None:
            st.info("Please upload a leaf photograph on the left to begin diagnosis.")
        elif model is None:
            st.error(
                f"❌ Model checkpoint not found at `{checkpoint_file}`.\n\n"
                "**To generate this checkpoint:**\n"
                "1. Open `notebooks/plant_disease_training.ipynb` in **Google Colab**.\n"
                "2. Train the distilled MobileViT-XXS model using the Colab GPU.\n"
                "3. Download `mobilevit_xxs_distilled_best.pth` and place it in `models/checkpoints/`."
            )
        elif class_mapping is None:
            st.error("Cannot perform inference without `config/class_to_idx.json`.")
        else:
            # Execute inference
            transform = get_inference_transform()
            input_tensor = transform(image).unsqueeze(0)  # Shape: [1, 3, 224, 224]

            with torch.no_grad():
                logits = model(input_tensor)
                probs = F.softmax(logits, dim=1).squeeze(0)

            top5_probs, top5_indices = torch.topk(probs, k=min(5, len(class_mapping)))

            top_pred_idx = top5_indices[0].item()
            top_pred_class = class_mapping.get(top_pred_idx, f"Class {top_pred_idx}")
            top_confidence = top5_probs[0].item() * 100.0

            # Render top prediction badge
            is_healthy = "healthy" in top_pred_class.lower()
            status_color = "#28a745" if is_healthy else "#dc3545"

            st.markdown(
                f"<div style='background-color: {status_color}22; padding: 18px; border-radius: 10px; border-left: 6px solid {status_color};'>"
                f"<h3 style='margin: 0; color: {status_color};'>Prediction: {top_pred_class.replace('___', ' - ').replace('_', ' ')}</h3>"
                f"<p style='font-size: 1.1rem; margin-top: 5px; margin-bottom: 0;'>Confidence: <b>{top_confidence:.2f}%</b></p>"
                f"</div>",
                unsafe_allow_html=True
            )

            st.markdown("#### Top-5 Disease Probabilities")
            for prob, idx in zip(top5_probs.tolist(), top5_indices.tolist()):
                c_name = class_mapping.get(idx, f"Class {idx}").replace('___', ' - ').replace('_', ' ')
                st.write(f"**{c_name}**: {prob*100:.2f}%")
                st.progress(float(prob))

            st.info(
                "ℹ️ **Agricultural Note**: This output is an automated preliminary screening. "
                "Verify with on-field agronomists before applying chemical interventions."
            )


if __name__ == "__main__":
    main()
