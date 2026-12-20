# Handwritten Digit Recognition using Deep Learning

An end-to-end **PyTorch** and **Streamlit** deep learning project that classifies handwritten digits (`0–9`) trained on the **MNIST** dataset, complete with 19 step-by-step notebooks, controlled architecture comparison, modular Python inference/preprocessing code, and an interactive web application.

---

## Project Overview

This project walks through the full machine learning lifecycle:
1. Environment setup, MNIST exploration, and visualization.
2. PyTorch tensor operations, `nn.Module`, and neural network construction.
3. Training loops, loss functions, optimizers, validation monitoring, and checkpointing.
4. Detailed evaluation (confusion matrix, precision/recall/F1, misclassified image analysis, and custom-digit preprocessing experiments).
5. Controlled multi-architecture comparison (`Model A`–`Model D`) and final test-set evaluation.
6. Production-style modularization (`src/`) and a local Streamlit web interface (`app.py`).

## Problem Statement

Automatically recognize a single handwritten digit (`0` through `9`) from a grayscale image and return both the predicted class and the relative Softmax scores across all ten digit classes.

## Objectives

- Build a clean, reproducible PyTorch MLP training and validation pipeline on MNIST.
- Compare multiple neural network architectures under identical conditions before selecting a final model.
- Evaluate the selected model once on the held-out 10,000-image MNIST test set.
- Package the final architecture, preprocessing pipeline, and inference logic into reusable Python modules (`src/`).
- Provide an interactive Streamlit web app supporting both freehand drawing and image uploads.

---

## Dataset Description

The project uses the standard **MNIST** handwritten digit dataset (`torchvision.datasets.MNIST`):

- **Original training set:** 60,000 images
- **Held-out test set:** 10,000 images
- **Image format:** `28 × 28` grayscale (`1` channel)
- **Classes:** 10 digits (`0–9`)

### Train / Validation / Test Split
- **Training subset:** 54,000 images (split with `random_split` and fixed seed `42`)
- **Validation subset:** 6,000 images (used for model selection and best-checkpoint saving)
- **Test set:** 10,000 original images (kept completely untouched during architecture selection and tuning, used strictly for final reporting)

---

## Data Preprocessing

### MNIST Training & Evaluation
- Images are converted to `torch.float32` tensors of shape `[1, 28, 28]` with pixel values scaled to `[0, 1]` using `transforms.ToTensor()`.
- Batches are flattened to `[batch_size, 784]` before being passed to the fully connected layers.

### Custom Handwritten Images (`src/preprocessing.py`)
Custom drawings and uploaded PNG/JPG files pass through `preprocess_image()`, which supports both file paths and `PIL.Image.Image` objects:
1. Load safely and convert to grayscale (`"L"`).
2. Downscale oversized photos (max side > 512 px) for stable background estimation.
3. Detect background polarity via border median and invert light-background images to match MNIST's white-digit-on-black-background format.
4. Apply smooth Gaussian background subtraction only when uneven illumination is detected.
5. Apply moderated Otsu thresholding (`max(t_otsu * 0.65, 20.0)`).
6. Filter isolated speckles and distant bottom-edge watermarks using connected components (`scipy.ndimage.label`).
7. Crop to the foreground bounding box and resize while preserving aspect ratio to fit within `20 × 20`.
8. Normalize foreground intensities to `[0, 1]` using the 98th percentile.
9. Place on a `28 × 28` black canvas, center by center-of-mass toward `(14, 14)`, and return a `[1, 1, 28, 28]` `torch.float32` tensor.

---

## Neural Network Architecture

The selected production architecture is **Model D** (`src/models.py`):

```text
Input (784 flattened pixels)
  → Linear(784, 256) → ReLU
  → Linear(256, 128) → ReLU
  → Linear(128, 10)  → Raw logits (10 digit classes)
```

- **Trainable parameters:** `235,146`
  - `fc1`: `256 × 784 + 256 = 200,960`
  - `fc2`: `128 × 256 + 128 = 32,896`
  - `fc3`: `10 × 128 + 10 = 1,290`
- No Softmax layer is included inside `forward()`; `nn.CrossEntropyLoss()` handles `LogSoftmax` internally during training, and `src/predict.py` applies `torch.softmax(logits, dim=1)` once during inference.

---

## Training Methodology

All candidate architectures in Phase 6 (`notebooks/17_train_architecture_comparison.ipynb`) were trained under identical, reproducible conditions:

- **Device:** CPU
- **Epochs:** 5
- **Batch size:** 64 (`shuffle=True` for training with a dedicated generator seeded to `42`; `shuffle=False` for validation)
- **Loss function:** `nn.CrossEntropyLoss()`
- **Optimizer:** `torch.optim.Adam(lr=0.001)`
- **Random seed:** `42` (reused for the split, model initialization, and DataLoader shuffling)
- **Checkpoint selection:** Saved whenever sample-weighted validation loss improved

---

## Model Comparison

Controlled validation comparison across the four candidate architectures (54,000 train / 6,000 validation):

| Model | Architecture | Parameters | Best Epoch | Best Val Loss | Best Val Acc (%) | Total Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Model A | `784 → 64 → 10` | 50,890 | 5 | 0.1246 | 96.37 | 5.29 |
| Model B | `784 → 128 → 10` | 101,770 | 5 | 0.0992 | 97.13 | 5.33 |
| Model C | `784 → 128 → 64 → 10` | 109,386 | 5 | 0.1030 | 97.15 | 5.68 |
| **Model D** | **`784 → 256 → 128 → 10`** | **235,146** | **4** | **0.0858** | **97.30** | **5.93** |

---

## Final Model Selection

- **Selected model:** **Model D** (`models/phase6_model_D_best.pth`) — selected based strictly on validation performance (highest validation accuracy at **97.30%** and lowest validation loss at **0.0858** at Epoch 4).
- **Compact alternative retained:** **Model C** (`models/phase6_model_C_best.pth`, `109,386` parameters, **97.15%** validation accuracy).
- Selection metadata is recorded in `models/phase6_final_selection.json`.

---

## Evaluation Results

Final evaluation of **Model D** on the held-out **10,000-image MNIST test set** (`notebooks/19_final_model_test_evaluation.ipynb`, saved to `outputs/phase6_model_D_test_results.json`):

| Metric | Value |
| :--- | :---: |
| Test Samples | 10,000 |
| Correct Predictions | 9,764 |
| Incorrect Predictions | 236 |
| **Final Test Accuracy** | **97.64%** |
| **Final Test Loss** | **0.0767** |
| Macro Avg (Precision / Recall / F1) | 0.9763 / 0.9762 / 0.9761 |
| Weighted Avg (Precision / Recall / F1) | 0.9766 / 0.9764 / 0.9764 |

> **Note:** Validation accuracy (**97.30%**, 6,000 images) and test accuracy (**97.64%**, 10,000 images) are reported separately. Test accuracy was measured **exclusively on MNIST** after selection was finalized.

---

## Application Features

Built with **Streamlit** (`app.py`):

- **Two exclusive input modes:** Draw a digit on a `280 × 280` white canvas with an adjustable black brush (`streamlit-drawable-canvas`) **or** upload a PNG/JPG/JPEG image.
- **Clear/Reset button** for redrawing digits cleanly.
- **Cached inference** via `@st.cache_resource` so Model D loads once per server lifecycle instead of on every click.
- **Prediction output:**
  - Predicted digit (`0–9`)
  - Confidence-like Softmax score (`%`) — *raw Softmax score for relative comparison, not a calibrated probability or guarantee of correctness*
  - **Top 3 predictions** sorted in descending order
  - **10-digit Softmax score bar chart** highlighting the predicted digit
  - Expandable **preprocessed `28 × 28` image preview**
- **State management & error handling:** Stale predictions are automatically cleared when clearing the canvas, switching modes, or changing inputs; empty, corrupted, or missing-checkpoint errors are handled gracefully.

### Screenshots

> **Placeholder — manual screenshots pending:** No live-browser application screenshots have been committed yet. Capture and place screenshots in `outputs/` after running `streamlit run app.py` locally:
> - Drawing interface (`Draw a Digit` canvas + brush controls)
> - Upload interface (`Upload an Image` with a sample PNG/JPG)
> - Prediction visualization (Predicted Digit, Top 3 Predictions, 10-digit bar chart, and preprocessed `28 × 28` preview)

*(An offline preprocessing comparison figure is already available at `outputs/preprocessing_verification.png`.)*

---

## Project Folder Structure

```text
Handwritten-Digit-Recognition/
├── .gitignore
├── app.py                           # Streamlit web application
├── requirements.txt                 # Pinned Python dependencies
├── data/
│   └── custom_digits/               # Sample custom digits (0.png–9.png) [gitignored]
├── models/
│   ├── phase6_model_D_best.pth      # Selected final Model D checkpoint
│   ├── phase6_final_selection.json  # Validation-based selection metadata
│   ├── phase6_model_{A,B,C}_best.pth
│   ├── mnist_model_phase4.pth       # Historical Phase 4 baseline checkpoint
│   ├── mnist_model_best_validation.pth
│   └── mnist_model_save_load_test.pth
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── ...
│   ├── 19_final_model_test_evaluation.ipynb
│   └── data/MNIST/raw/              # Downloaded MNIST dataset [gitignored]
├── outputs/
│   ├── mnist_single_image.png
│   ├── mnist_grid_10.png
│   ├── mnist_random_10.png
│   ├── preprocessing_verification.png
│   ├── phase6_model_D_test_results.json
│   └── project_inventory_report.md
└── src/
    ├── __init__.py
    ├── models.py                    # Reusable ModelD architecture
    ├── predict.py                   # load_model() and predict_digit()
    └── preprocessing.py             # preprocess_image() (file path & PIL support)
```

---

## Technologies Used

- **Deep Learning:** PyTorch (`torch==2.16.0`), Torchvision (`torchvision==0.29.2`)
- **Data & Image Processing:** NumPy (`2.5.5`), Pillow (`13.0.0`), SciPy (`1.18.1`), Pandas (`3.1.2`)
- **Evaluation & Visualization:** scikit-learn (`1.10.0`), Matplotlib (`3.11.2`), Seaborn (`0.13.2`)
- **Web Interface:** Streamlit (`1.68.0`), `streamlit-drawable-canvas` (`0.13.0`)
- **Notebooks:** Jupyter (`1.1.1`)

---

## Installation Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/sorathiyalaksh37-lang/Handwritten-Digit-Recognition.git
   cd Handwritten-Digit-Recognition
   ```

2. **Create a virtual environment:**
   ```bash
   python3 -m venv venv
   ```

3. **Activate the virtual environment:**
   - macOS / Linux:
     ```bash
     source venv/bin/activate
     ```
   - Windows:
     ```bash
     venv\Scripts\activate
     ```

4. **Install dependencies:**
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## Application Launch Instructions

From the project root with your virtual environment activated:

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal (by default `http://localhost:8501`).

> **Note:** The application is intended to be run locally; it has not been publicly deployed.

---

## How to Use the Application

1. Select either **Draw a Digit** or **Upload an Image**.
2. **Draw a Digit:** Sketch a single digit (`0–9`) near the center of the canvas (adjust the brush size if needed). Use **Clear Canvas** to start over.
3. **Upload an Image:** Upload a `.png`, `.jpg`, or `.jpeg` image containing a single digit.
4. Click **Predict** to view the predicted digit, confidence-like Softmax score, Top 3 predictions, 10-digit bar chart, and preprocessed `28 × 28` input.

---

## Limitations

- **MNIST vs. real-world handwriting:** The **97.64%** test accuracy applies specifically to the MNIST test set, not arbitrary real-world handwriting or photographs.
- **Domain shift on stylized inputs:** Because Model D is a flattened MLP (`784` inputs without convolutional spatial invariance), hollow outlined digits, 3D/shaded clip-art, heavy watermarks, uneven shadows, or off-center strokes can be misclassified.
- **Softmax scores are not calibrated probabilities:** A high Softmax percentage reflects relative logit dominance, not guaranteed correctness.
- **Manual browser verification pending:** All Python pipeline, preprocessing, inference, caching, visualization, and `AppTest` checks passed, while live interactive mouse drawing and file-picker uploads in a browser remain a manual check.

---

## Future Improvements

- Train and evaluate a **Convolutional Neural Network (CNN)** to preserve 2D spatial structure and improve robustness to shifts and stroke variations.
- Add **data augmentation** (small rotations, translations, scaling, elastic distortions) during training.
- Explore **probability calibration** (e.g., temperature scaling) so confidence scores better reflect actual accuracy.
- Capture and add live-browser screenshots once manual UI verification is complete.

---

## Author

**Laksh Sorathiya**
GitHub: [sorathiyalaksh37-lang](https://github.com/sorathiyalaksh37-lang)
