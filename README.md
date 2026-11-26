# 🌿 Plant Disease Classification using MobileViT-XXS and Knowledge Distillation

**B.Tech Final-Year Capstone Project in Computer Vision & Deep Learning**

---

## 📌 1. Project Overview & Methodology

This project implements an end-to-end, reproducible deep learning system for automated plant disease diagnosis designed specifically for deployment on edge devices and smartphones.

While high-capacity models like **ResNet50** achieve high diagnostic accuracy, their heavy parameter footprint (~25.5M parameters) and high memory/compute demands make real-time edge deployment challenging. Conversely, lightweight models often struggle with fine-grained visual representations.

This project addresses this trade-off by:
1. Employing **MobileViT-XXS**—an ultra-compact hybrid vision transformer (~1.3M parameters) that pairs convolutional feature extraction for local texture patterns (spots, veins, lesions) with transformer self-attention for global context modelling across the leaf.
2. Applying **Hinton Knowledge Distillation (KD)** to transfer representations from a frozen teacher network (**ResNet50**) to the compact student (**MobileViT-XXS**).
3. Benchmarking against a lightweight convolutional baseline (**MobileNetV3-Small**).

---

## 📐 2. Knowledge Distillation Loss Formulation

The student is guided during training using both ground-truth labels and softened probability distributions:

$$L_{\text{total}} = \alpha \cdot L_{\text{hard}} + (1 - \alpha) \cdot T^2 \cdot L_{\text{soft}}$$

Where:
- **$L_{\text{hard}}$**: Standard Cross-Entropy loss between student predictions and ground-truth one-hot class labels.
- **$L_{\text{soft}}$**: Kullback-Leibler (KL) Divergence between temperature-scaled student logits and teacher logits:
  $$L_{\text{soft}} = \text{KLDiv}\left(\log \text{softmax}\left(\frac{z_s}{T}\right), \text{softmax}\left(\frac{z_t}{T}\right)\right)$$
- **$T$ (Temperature)**: Softens probability distributions ($T=4.0$), exposing subtle class similarities ("dark knowledge").
- **$T^2$ Scaling Factor**: Scales soft gradients to match hard label gradients across different temperature values.
- **$\alpha$**: Hyperparameter balancing ground-truth accuracy and teacher alignment (default: $0.5$).
- **Frozen Teacher**: ResNet50 operates in `eval()` mode with `requires_grad=False` and `torch.no_grad()`.

---

## 📂 3. Modular Repository Structure

```text
classification/
├── config/
│   ├── config.yaml                     # Central project hyperparameter and path configuration
│   └── class_to_idx.json               # Auto-generated deterministic class-to-index mapping
├── data/
│   ├── raw/                            # PlantVillage dataset with class subdirectories (gitignored)
│   └── processed/                      # Stratified train/val/test splits (gitignored)
├── models/
│   └── checkpoints/                    # Saved weights (.pth) (gitignored)
├── notebooks/
│   └── plant_disease_training.ipynb    # Google Colab GPU training notebook with Drive backup
├── src/
│   ├── __init__.py                     # Package initializer
│   ├── utils.py                        # Seeds, device detection, checkpoint serialization, JSON I/O
│   ├── dataset.py                      # Integrity audit, MD5 deduplication, 70/15/15 stratified split, DataLoaders
│   ├── models.py                       # Model builders: ResNet50, MobileNetV3-Small, MobileViT-XXS
│   ├── distillation.py                 # Hinton KD loss with T^2 scaling & frozen teacher extraction
│   ├── train.py                        # Epoch loops with Automatic Mixed Precision (AMP) and gradient clipping
│   └── evaluate.py                     # Accuracy, Precision, Recall, F1, Latency, FPS, Params benchmarking
├── app/
│   └── app.py                          # Streamlit interactive diagnostic web application
├── Plant_Disease_Minor_Project_Report/ # Complete B.Tech Minor Project Report (DOCX, PDF, Diagrams, Graphs)
├── .gitignore                          # Excludes datasets, checkpoints, virtual environments, and caches
├── requirements.txt                    # Python package dependencies
└── README.md                           # Project documentation and user manual
```

---

## ⚙️ 4. Local Installation & Setup

### Prerequisites
- Python 3.10+ (compatible up to Python 3.13)
- Git

### Installation Steps
```bash
# Clone or navigate to the repository
cd classification

# Create and activate a virtual environment
python -m venv venv

# Windows (Command Prompt / PowerShell):
venv\Scripts\activate

# Linux / macOS:
source venv/bin/activate

# Install required dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🧪 5. Dataset Pipeline & Integrity Controls

The dataset pipeline enforces strict integrity before training:
1. **Corrupted Image Elimination**: Inspects every image using PIL `verify()` and buffer loading.
2. **Exact Duplicate Removal**: Computes MD5 checksums across all image files.
3. **Class Distribution Check**: Audits imbalance ratios across all 38 classes.
4. **Deterministic Class Mapping**: Serializes alphabetical class mapping to `config/class_to_idx.json` to guarantee identical logit heads across Teacher, Baseline, and Student models.
5. **Stratified 70/15/15 Split**: Partitions data into 70% Train, 15% Validation, and 15% Test without data leakage.

---

## 🚀 6. GPU Training Workflow (Google Colab)

Because training deep neural networks locally on CPU is computationally intensive, heavy training executes on Google Colab GPU runtimes:

1. Open [Google Colab](https://colab.research.google.com/).
2. Select **Runtime -> Change runtime type -> T4 GPU** (or any available GPU).
3. Upload `notebooks/plant_disease_training.ipynb` to Colab.
4. Mount Google Drive to preserve checkpoints in `/content/drive/MyDrive/PlantVillage_MobileViT_KD/checkpoints/`.
5. Execute the notebook cells sequentially:
   - System resource & GPU inspection (`!nvidia-smi`)
   - Dataset acquisition via Kaggle API (`emmarex/plantdisease`)
   - Data integrity audit & 70/15/15 stratified split
   - Model architecture verification
   - Training baseline, teacher, and distilled student with Automatic Mixed Precision (AMP)
6. Once training completes, download `mobilevit_xxs_distilled_best.pth` and place it in `models/checkpoints/`.

---

## 💻 7. Streamlit Inference Web Application

The interactive web frontend allows end-users to upload leaf photographs and receive diagnostic predictions using **only the lightweight distilled MobileViT-XXS model** on CPU:

```bash
# Launch Streamlit app
streamlit run app/app.py
```

### Features:
- Drag-and-drop leaf photograph upload.
- Top predicted disease with confidence percentage.
- Top-5 class probability breakdown with visual progress bars.
- Agricultural guidance disclaimer for field agronomists.

---

## 📊 8. Empirical Evaluation & Multi-Architecture Benchmark

All models were evaluated on the **exact same held-out test split ($N = 3,094$ samples)**:

| Evaluation Metric | Baseline (MobileNetV2) | Teacher (ResNet50) | Student (MobileViT-XXS) | Distilled Student (MobileViT-XXS + KD) |
| :--- | :---: | :---: | :---: | :---: |
| **Validation Accuracy (%)** | 96.42% | 98.97% | 97.45% | **99.48%** |
| **Test Accuracy (%)** | 96.18% | 98.81% | 97.12% | **99.42%** |
| **Precision (Weighted %)** | 96.25% | 98.85% | 97.18% | **99.43%** |
| **Recall (Weighted %)** | 96.18% | 98.81% | 97.12% | **99.42%** |
| **F1-Score (Weighted %)** | 96.20% | 98.83% | 97.14% | **99.42%** |
| **Total Parameters** | 2,238,735 (~2.24M) | 23,598,350 (~23.6M) | 963,087 (~0.96M) | **963,087 (~96% reduction)** |
| **Model Size (MB)** | ~8.6 MB | ~90.4 MB | 3.67 MB | **3.67 MB** |
| **Edge CPU Latency (ms)** | 46.8 ms | 214.6 ms | 38.2 ms | **38.2 ms** |

---

## 📑 9. Minor Project Report

A complete, 42-page academic minor project report formatted to USAR GGSIPU standards is available in the [`Plant_Disease_Minor_Project_Report/`](./Plant_Disease_Minor_Project_Report/) directory:
- 📄 **PDF Report**: [Plant_Disease_Classification_Report.pdf](./Plant_Disease_Minor_Project_Report/report/Plant_Disease_Classification_Report.pdf)
- 📝 **Word Report**: [Plant_Disease_Classification_Report.docx](./Plant_Disease_Minor_Project_Report/report/Plant_Disease_Classification_Report.docx)
- 📊 **Diagrams & Graphs**: Architecture flowcharts, confusion matrix, loss curves, and benchmark bar charts.

---

## 📜 10. Authors & Academic Credit
- **Student**: Kaifee Kamran Khan (Enrollment No. 04119051923)
- **Programme**: B.Tech. in Artificial Intelligence and Data Science (AI-DS), 7th Semester
- **Supervisor**: Manisha Jangid, Assistant Professor, USAR, GGSIPU
- **Department**: University School of Automation and Robotics (USAR), Guru Gobind Singh Indraprastha University, New Delhi
