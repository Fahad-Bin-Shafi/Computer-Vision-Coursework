# Lab 13: Vision Transformer (ViT) vs. CNN

**Name:** Fahad bin Shafi
**Registration No.:** FA23-BAI-033
**Personal digits:** d1 = 3, d2 = 3
**Random seed:** (d1 × 10) + d2 = (3 × 10) + 3 = **33**

---

## Overview
This lab compares a Convolutional Neural Network (CNN) and a Vision Transformer (ViT) on a small image-classification task. It then checks how each model holds up when the spatial layout of the test images is scrambled by patch shuffling.

## Files
| File | Description |
|---|---|
| `Lab13_ViT_vs_CNN_FA23-BAI-033.ipynb` | Main notebook with the code for Part 1 plus worked solutions for Parts 2 and 3 |
| `README.md` | This file |

## Dataset
- **Source:** CIFAR-10, downloaded automatically by `torchvision`
- **Classes (4):** Airplane, Automobile, Bird, Cat
- **Train set:** 2,000 images (500 per class)
- **Test set:** 500 images (125 per class)
- Images are sampled with seed 33 and normalised using training-set statistics

## Models
**Model A: Standard CNN**
- 3 × (Conv2D 3×3 → ReLU → MaxPool 2×2), with 32 → 64 → 64 channels
- Linear classification head (1024 → 4)

**Model B: Mini-ViT**
- 4×4 patches, giving 64 patches per 32×32 image
- Embedding dimension D = 32, a learnable [CLS] token and learnable positional embeddings
- 2 Transformer encoder blocks, 2 attention heads
- Classification from the [CLS] token output

## Experiment
1. Both models are trained for **10 epochs** on the original training set (Adam, lr = 1e-3, batch size 64).
2. A **corrupted test set** is built by splitting each test image into a **4 × 4 grid (16 blocks of 8×8 pixels)** and randomly permuting the blocks.
3. Both models are evaluated on:
   - **Test Set 1:** Original images
   - **Test Set 2:** Patch-shuffled images
4. A results table reports parameters, training time, both accuracies and the accuracy drop (Δ%).

## How to Run
### Google Colab (recommended)
1. Go to <https://colab.research.google.com> and upload the `.ipynb` file.
2. Optional: choose *Runtime → Change runtime type → GPU*.
3. Click *Runtime → Run all*.

### Local Jupyter
```bash
pip install torch torchvision numpy pandas matplotlib jupyter
jupyter notebook Lab13_ViT_vs_CNN_FA23-BAI-033.ipynb
```
Then run all cells. An internet connection is needed the first time so CIFAR-10 (about 170 MB) can download into `./data`.

**Runtime:** about 1 minute on a GPU, or a few minutes on a CPU.

## Notebook Structure
| Section | Content |
|---|---|
| 0 | Setup, personal seed (33) |
| 1 | Loading the 4-class CIFAR-10 subset |
| 2 | Building the patch-shuffled test set + visualisation |
| 3 | Model A: CNN |
| 4 | Model B: Mini-ViT |
| 5 | Training / evaluation functions |
| 6 | Training both models (10 epochs) |
| 7 | **Required results table** |
| 8 | Training curves and accuracy comparison plots |
| 9 | ViT [CLS] attention maps (original vs shuffled) |
| 10 | Observations |
| Part 2 | Worked analytical trace for d1 = 3, d2 = 3, with a NumPy check |
| Part 3 | Conceptual answers (inductive bias, small data, E_pos = 0, quadratic scaling) |

## Part 2: Key Results (d1 = 3, d2 = 3)
- Patch embeddings: z1 = [3 3], z2 = [6 0], z3 = [3 1]
- Encoder input: Z0 = [[1,0],[4,3],[6,1],[4,2]]
- [CLS] row of S = QKᵀ/√2: [0.71, 2.83, 4.24, 2.83]
- After the positional swap: Z0' = [[1,0],[3,4],[7,0],[4,2]], and the [CLS] row becomes [0.71, 2.12, 4.95, 2.83]
- The [CLS] attention on patch 2 rises from about 66% to about 84%, and on patch 1 falls from about 16% to about 5%

> **Note:** Parts 2 and 3 must be submitted **handwritten on paper**, as the lab requires. The notebook versions are for reference and checking only.

## Expected Findings
- The CNN usually reaches higher accuracy on the clean test set because its locality and weight-sharing biases suit small datasets.
- The ViT usually shows the larger drop on shuffled images because its positional embeddings and global attention depend on the spatial layout, while the CNN relies more on local texture, which survives shuffling.
- Exact numbers depend on the run (seed 33). Results can differ slightly between CPU and GPU.

## Requirements
- Python 3.8+
- PyTorch, torchvision
- NumPy, pandas, matplotlib
