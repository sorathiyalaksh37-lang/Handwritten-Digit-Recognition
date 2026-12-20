# Project Inventory Report — Handwritten Digit Recognition (MNIST)

## 1. Final Deployment Model vs. Experimental Artifacts
- **Final Deployment Model:** `models/phase6_model_D_best.pth`
  - **Model:** `Model D` (`784 -> 256 -> 128 -> 10`, `235,146` parameters)
  - **Test Accuracy:** `97.64%` (`9,764 / 10,000` correct, `0.0767` test loss)
  - **Selection Metadata:** `models/phase6_final_selection.json`
  - **Final Evaluation Report:** `outputs/phase6_model_D_test_results.json`
- **Compact Alternative:** `models/phase6_model_C_best.pth` (`Model C`, `109,386` parameters, `97.15%` val accuracy)
- **Experimental / Historical Checkpoints (Preserve):**
  - `models/mnist_model_phase4.pth` (Phase 4.5 baseline trained on 60,000 images; `97.56%` test accuracy)
  - `models/mnist_model_best_validation.pth` (Phase 4.6 validation split experiment)
  - `models/mnist_model_save_load_test.pth` (Phase 4.7 save/load consistency verification)
  - `models/phase6_model_A_best.pth` (`Model A`, `50,890` params)
  - `models/phase6_model_B_best.pth` (`Model B`, `101,770` params)

## 2. Notebooks Inventory (19 Notebooks)
| Phase | Notebook | Purpose |
| :--- | :--- | :--- |
| Phase 1 | `notebooks/01_dataset_exploration.ipynb` | Environment setup, MNIST loading, and visualization |
| Phase 3 | `notebooks/02_pytorch_tensors.ipynb` | PyTorch tensors, shapes, and flattening |
| Phase 3 | `notebooks/03_python_classes_pytorch_module.ipynb` | Python OOP & `nn.Module` |
| Phase 3 | `notebooks/04_build_neural_network.ipynb` | `MNISTModel` (`784->128->64->10`), `forward()`, parameter inspection |
| Phase 4 | `notebooks/05_training_fundamentals.ipynb` | `CrossEntropyLoss` and logits vs. probabilities |
| Phase 4 | `notebooks/06_optimizer_learning_rate.ipynb` | SGD, Adam, learning rates, `zero_grad()` |
| Phase 4 | `notebooks/07_gradients_backpropagation.ipynb` | Autograd, chain rule, gradient accumulation |
| Phase 4 | `notebooks/08_training_loop_fundamentals.ipynb` | `train_one_epoch()` and one-batch update demo |
| Phase 4 | `notebooks/09_train_mnist_model.ipynb` | 5-epoch training (`mnist_model_phase4.pth`) |
| Phase 4 | `notebooks/10_validation_overfitting_experiment.ipynb` | 54k/6k split and validation monitoring |
| Phase 4 | `notebooks/11_save_load_model.ipynb` | Checkpoint loading and `torch.allclose` verification |
| Phase 5 | `notebooks/12_test_model_evaluation.ipynb` | Phase 4 baseline test-set evaluation (`97.56%`) |
| Phase 5 | `notebooks/13_confusion_matrix_metrics.ipynb` | Confusion matrix and classification report |
| Phase 5 | `notebooks/14_misclassified_images.ipynb` | Misclassified image & confidence analysis |
| Phase 5 | `notebooks/15_custom_handwritten_digit_prediction.ipynb` | Custom digit prediction & `v1`–`v4` preprocessing |
| Phase 6 | `notebooks/16_architecture_comparison.ipynb` | `Model A`–`D` definitions and parameter verification |
| Phase 6 | `notebooks/17_train_architecture_comparison.ipynb` | 5-epoch controlled training of `Model A`–`D` |
| Phase 6 | `notebooks/18_select_final_architecture.ipynb` | Validation-based selection of `Model D` |
| Phase 6 | `notebooks/19_final_model_test_evaluation.ipynb` | Final 10,000-image test evaluation of `Model D` (`97.64%`) |

## 3. Dataset, Outputs, and `src/` Status
- **Dataset location:** `notebooks/data/MNIST/raw/` (created when notebooks executed from `notebooks/` with `root="./data"`). Top-level `data/` currently contains `data/custom_digits/0.png`–`9.png`.
- **`src/` directory:** Exists (`src/`) and is currently empty (no `__init__.py` or reusable Python modules yet).
- **`outputs/` artifacts:** `mnist_single_image.png`, `mnist_grid_10.png`, `mnist_random_10.png`, `phase6_model_D_test_results.json`.

## 4. Proposed Clean Folder Structure (Non-Destructive Target)
```text
Handwritten-Digit-Recognition/
├── .gitignore
├── requirements.txt
├── README.md
├── data/
│   ├── MNIST/                  # Consolidated raw/processed MNIST (future cleanup)
│   └── custom_digits/          # 0.png–9.png
├── models/
│   ├── production/             # phase6_model_D_best.pth + phase6_final_selection.json
│   └── experiments/            # phase4, validation, and phase6_model_{A,B,C}_best.pth
├── notebooks/                  # 01–19 educational & experimental notebooks
├── outputs/
│   ├── figures/                # mnist_*.png plots
│   └── reports/                # phase6_model_D_test_results.json, project_inventory_report.md
└── src/
    ├── __init__.py             # Reusable package marker (future Phase 7 step)
    ├── models.py               # ModelD / MNISTModel definitions
    ├── preprocessing.py        # Custom image preprocessing
    └── predict.py              # Inference CLI/helper
```
