# Accident Severity Classification 

A deep-learning image classification pipeline that classifies traffic accident images into three severity levels — **normal**, **moderate**, and **severe** — using custom-trained and transfer-learning CNNs.

Built as a course project for **AI** at Baku Higher Oil School (Group 6), December 2025.

**Authors:** Aydan Musayeva, Banuchichak Mammadova, Israfil Ibrahimov

> Full written report with methodology, figures, and analysis: [`docs/AI_Project_Report.pdf`](docs/AI_Project_Report.pdf)

## Overview

This project benchmarks two CNN architectures — **ResNet18** and **VGG16** — across multiple training configurations to determine which combination of architecture, optimizer, and initialization strategy works best for accident severity classification:

- **Architectures:** ResNet18, VGG16
- **Initialization:** Pretrained (ImageNet weights) vs. trained from scratch
- **Optimizers:** SGD, Adam
- **Monitoring:** TensorBoard (training/validation loss & accuracy)
- **Evaluation metric:** Macro F1 score + accuracy on a held-out test set

This gives **8 total experiment configurations** (2 architectures × 2 init strategies × 2 optimizers), each trained for 15 epochs.

## Pipeline

1. **Data augmentation** — random horizontal flip, random rotation (±15°), resize to 224×224, ImageNet normalization
2. **Data split** — 70% train / 15% validation / 15% test, stratified to preserve class balance across `normal`, `moderate`, `severe`
3. **Model setup** — final classification layer swapped for 3-class output; for pretrained models, all layers are frozen except the new final layer, then unfrozen for fine-tuning after epoch 5 at a reduced learning rate
4. **Training loop** — Cross-Entropy loss, `StepLR` scheduler (decay every 5 epochs), best model checkpointed by validation accuracy
5. **Evaluation** — F1 score (via `torchmetrics`) and accuracy computed on the test set using the best checkpoint
6. **Logging** — all runs logged to TensorBoard for loss/accuracy curves across configurations

## Results

| Model | Optimizer | Pretrained | Test F1 | Test Accuracy | Final Test Loss |
|---|---|---|---|---|---|
| ResNet18 | Adam | Yes | **0.7214** | **0.7386** | 0.6723 |
| VGG16 | Adam | Yes | 0.6906 | 0.6932 | **0.6668** |
| VGG16 | SGD | Yes | 0.6492 | 0.6705 | 0.8329 |
| ResNet18 | Adam | No (scratch) | 0.5960 | 0.6023 | 0.9784 |
| ResNet18 | SGD | Yes | 0.5428 | 0.5795 | 0.8377 |
| VGG16 | SGD | No (scratch) | 0.4679 | 0.4659 | 1.0914 |
| ResNet18 | SGD | No (scratch) | 0.3691 | 0.3977 | 1.0752 |
| VGG16 | Adam | No (scratch) | 0.1565 | 0.3068 | 1.0989 |

**Best overall configuration: ResNet18 + Adam + pretrained**, with the highest F1 score and accuracy.
VGG16 + Adam + pretrained achieved the lowest test loss, suggesting slightly more stable generalization despite a marginally lower F1.

Across the board, pretrained models clearly outperformed models trained from scratch, and Adam converged faster than SGD in nearly every configuration.

Full discussion, TensorBoard curves, and per-architecture trade-off analysis are in the [report](docs/AI_Project_Report.pdf).

## Repository Structure

```
accident-severity-classification/
├── notebooks/
│   └── accident_severity_classification.ipynb   # Full training & evaluation pipeline
├── docs/
│   └── AI_Project_Report.pdf                     # Written report
├── requirements.txt
├── .gitignore
└── README.md
```

## Requirements

This notebook was originally run on **Google Colab** (GPU runtime recommended). To run it elsewhere:

```bash
pip install -r requirements.txt
```

Main dependencies: `torch`, `torchvision`, `torchmetrics`, `tensorboard`, `pandas`

## Dataset

The dataset is not included in this repository. It is expected as an `ImageFolder`-structured directory with three class subfolders:

```
accidents/
├── normal/
├── moderate/
└── severe/
```

Update the `data_dir` variable in the notebook to point to your local dataset path.

## Running

1. Open `notebooks/accident_severity_classification.ipynb` in Jupyter or Google Colab
2. Point `data_dir` to your dataset
3. Run all cells — this will train all 8 configurations sequentially and save the best checkpoint per configuration
4. View TensorBoard logs:
   ```bash
   tensorboard --logdir runs
   ```

## Notes

- This was a graded course assignment; the notebook and report are preserved as originally submitted.
- Trained model weights (`.pth` files) and TensorBoard logs (`runs/`) are excluded from version control due to size — see `.gitignore`.
