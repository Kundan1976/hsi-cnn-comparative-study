# Spectral–Spatial Hyperspectral Image Classification: A Comparative Study of 2D CNN with PCA and 3D CNN

> A controlled experimental study on the Indian Pines benchmark dataset examining the trade-off between spectral dimensionality reduction and volumetric feature learning under varying data availability conditions.

---

## Table of Contents

1. [Motivation and Research Question](#1-motivation-and-research-question)
2. [Repository Structure](#2-repository-structure)
3. [Dataset](#3-dataset)
4. [Methodology](#4-methodology)
5. [Model Architectures](#5-model-architectures)
6. [Experimental Protocol](#6-experimental-protocol)
7. [Results](#7-results)
8. [Interpretation of Findings](#8-interpretation-of-findings)
9. [Discussion: Model Capacity vs. Data Availability](#9-discussion-model-capacity-vs-data-availability)
10. [Limitations](#10-limitations)
11. [Reproducibility](#11-reproducibility)
12. [Dependencies](#12-dependencies)

---

## 1. Motivation and Research Question

Hyperspectral image (HSI) classification presents a distinctive set of challenges not adequately addressed by conventional computer vision approaches. The high dimensionality of spectral data (often 100–200 contiguous bands) introduces redundancy and collinearity, while the limited availability of ground-truth labels — a consequence of costly expert annotation — exacerbates the risk of overfitting in data-hungry deep learning models.

Two principal paradigms have emerged in the HSI deep learning literature:

- **3D CNN**: operates directly on the raw spectral-spatial data cube, jointly learning spatial and spectral features without explicit dimensionality reduction.
- **2D CNN with PCA**: applies Principal Component Analysis to compress the spectral dimension to a manageable number of components, followed by standard spatial convolution.

The central research question of this study is:

> *Under what training data conditions does explicit spectral dimensionality reduction via PCA confer a classification advantage over end-to-end spectral-spatial feature learning with 3D convolutions, and how does this relationship change as labeled data availability decreases?*

This question has practical implications for real-world remote sensing applications, where labeled data is often scarce and computational resources may be constrained.

---

## 2. Repository Structure

```
hsi-cnn-comparative-study/
│
├── notebooks/
│   └── hsi_experiment.ipynb          # Full experiment: preprocessing, training, evaluation
│
├── results/
│   ├── hsi_comparison_results.csv    # OA, AA, Kappa for all four configurations
│   ├── cm_3D_20.png                  # Confusion matrix — 3D CNN, 20% training
│   ├── cm_2D_20.png                  # Confusion matrix — 2D CNN (PCA), 20% training
│   ├── cm_3D_10.png                  # Confusion matrix — 3D CNN, 10% training
│   └── cm_2D_10.png                  # Confusion matrix — 2D CNN (PCA), 10% training
│
├── README.md
├── requirements.txt
└── .gitignore
```

> **Note:** The Indian Pines dataset (`.mat` files) and trained model weights (`.pth`) are not included in this repository due to file size constraints. Dataset download instructions are provided in [Section 11](#11-reproducibility). Model weights are not stored — running the notebook end-to-end will train and save all four models automatically.

---

## 3. Dataset

### Indian Pines

The Indian Pines scene is a standard benchmark in the hyperspectral image classification literature, originally acquired by the AVIRIS sensor over an agricultural region in northwestern Indiana, USA.

| Property | Value |
|---|---|
| Spatial dimensions | 145 × 145 pixels |
| Spectral bands | 200 |
| Number of classes | 16 (excluding background) |
| Total labeled samples | 10,249 |
| Spatial resolution | 20 m/pixel |

**Class distribution (training set reflects these proportions):**

| Class | Name | Samples |
|---|---|---|
| 1 | Alfalfa | 46 |
| 2 | Corn-notill | 1,428 |
| 3 | Corn-mintill | 830 |
| 4 | Corn | 237 |
| 5 | Grass-pasture | 483 |
| 6 | Grass-trees | 730 |
| 7 | Grass-pasture-mowed | 28 |
| 8 | Hay-windrowed | 478 |
| 9 | Oats | 20 |
| 10 | Soybean-notill | 972 |
| 11 | Soybean-mintill | 2,455 |
| 12 | Soybean-clean | 593 |
| 13 | Wheat | 205 |
| 14 | Woods | 1,265 |
| 15 | Buildings-Grass-Trees-Drives | 386 |
| 16 | Stone-Steel-Towers | 93 |

**Justification for dataset selection:** Indian Pines is chosen for several reasons beyond its widespread use as a benchmark. Its moderate spatial extent (145 × 145) makes it tractable for controlled experiments without requiring large-scale computational infrastructure. The 16-class label set exhibits pronounced class imbalance — the smallest class (Oats) contains 20 samples and the largest (Soybean-mintill) contains 2,455 — which challenges model generalization and evaluation in a manner representative of operational settings. This imbalance is not corrected by oversampling; it is treated as an inherent property of the data, and its effect on per-class accuracy is reported transparently through the Average Accuracy (AA) metric.

---

## 4. Methodology

### 4.1 Preprocessing

Raw spectral data are loaded from `.mat` format and cast to `float32`. Band-wise standardization (zero mean, unit variance per band) is applied across the full spatial extent prior to all experiments. No water absorption bands are manually removed beyond those already excluded in the standard corrected version of the dataset.

### 4.2 Patch Extraction

Classification is performed on a per-pixel basis using a centered spatial neighborhood. Each sample consists of an **11 × 11** spatial patch centered on the pixel of interest. Boundary pixels are handled via zero-padding of the spatial dimensions by a margin of 5 pixels on each side. Background pixels (class label = 0) are excluded from patch extraction. Class labels are re-indexed from the original range [1–16] to [0–15] for compatibility with cross-entropy loss. This yields **10,249 labeled patches** of shape `(11, 11, 200)`.

### 4.3 Dimensionality Reduction (2D CNN Pipeline Only)

PCA is applied exclusively to the 2D CNN pipeline. The spectral dimension of 200 bands is projected onto the top **30 principal components**, retaining over 99% of total spectral variance. The PCA transform is fitted solely on the training set and subsequently applied to the test set to prevent data leakage. The resulting input shape for the 2D CNN is `(11, 11, 30)`.

### 4.4 Stratified Train/Test Split

All splits are performed using **stratified sampling**, preserving the original class proportions in both training and test partitions. Two training regimes are evaluated:

- **20% labeled data**: ~2,050 training samples, ~8,199 test samples.
- **10% labeled data**: ~1,025 training samples, ~9,224 test samples.

A fixed random seed (`seed = 42`) is used for all splits and model initializations.

---

## 5. Model Architectures

### 5.1 2D CNN (with PCA Preprocessing)

The 2D CNN receives patches of shape `(batch, 30, 11, 11)` — 30 PCA components treated as channels — and applies standard 2D spatial convolutions.

**Parameter count: 2,029,136**

**Architectural reasoning:** By delegating spectral compression to PCA, the 2D CNN is relieved of learning spectral structure from scratch. This reduces input dimensionality by 85% (200 → 30 channels), substantially lowering the number of learnable parameters and the risk of overfitting when labeled samples are scarce. The trade-off is the discarding of nonlinear spectral interactions that PCA cannot capture.

### 5.2 3D CNN

The 3D CNN receives patches of shape `(batch, 1, 200, 11, 11)` and applies volumetric convolutions spanning both spatial and spectral dimensions simultaneously, learning joint spectral-spatial filters end-to-end.

**Parameter count: 38,526,912**

**Architectural reasoning:** 3D convolutions are theoretically more expressive than the PCA + 2D CNN pipeline because they can capture nonlinear spectral-spatial correlations. However, the parameter count is approximately **19× larger** than the 2D CNN, requiring substantially more labeled data to regularize effectively. In low-data regimes, this capacity advantage may translate to a disadvantage due to overfitting.

---

## 6. Experimental Protocol

| Setting | Value |
|---|---|
| Patch size | 11 × 11 |
| Training splits | 20%, 10% of labeled pixels |
| Splitting strategy | Stratified by class |
| PCA components (2D CNN only) | 30 (fitted on training set only) |
| Training epochs | 15 |
| Optimizer | Adam |
| Loss function | Cross-entropy |
| Random seed | 42 |
| Evaluation metrics | OA, AA, Cohen's Kappa (κ) |

**Evaluation metrics:**

- **Overall Accuracy (OA):** Proportion of correctly classified test pixels across all classes.
- **Average Accuracy (AA):** Mean of per-class accuracies, providing a class-balanced view unaffected by majority-class dominance.
- **Cohen's Kappa (κ):** Agreement between predicted and true labels corrected for chance, particularly informative under class imbalance.

All metrics are computed on held-out test pixels only. No test-time augmentation is applied.

---

## 7. Results

### 7.1 Quantitative Results

| Training Split | Model | OA | AA | κ |
|---|---|---|---|---|
| 20% | 3D CNN | 0.9772 | 0.9714 | 0.9740 |
| 20% | 2D CNN (PCA-30) | **0.9904** | **0.9739** | **0.9890** |
| 10% | 3D CNN | 0.5927 | 0.4140 | 0.5263 |
| 10% | 2D CNN (PCA-30) | **0.9589** | **0.8546** | **0.9531** |

Full precision results are available in [`results/hsi_comparison_results.csv`](results/hsi_comparison_results.csv).

### 7.2 Confusion Matrices

| | 20% Training | 10% Training |
|---|---|---|
| **3D CNN** | ![CM 3D 20%](results/cm_3D_20.png) | ![CM 3D 10%](results/cm_3D_10.png) |
| **2D CNN (PCA)** | ![CM 2D 20%](results/cm_2D_20.png) | ![CM 2D 10%](results/cm_2D_10.png) |

---

## 8. Interpretation of Findings

**20% training regime:** Both models achieve high OA (> 0.97), indicating that with a reasonable number of labeled samples, both architectures learn discriminative representations of the Indian Pines scene. The 2D CNN with PCA achieves marginally higher OA (+0.013) and κ (+0.015), suggesting that even when data is relatively plentiful, the reduced parameter space afforded by PCA preprocessing provides a slight regularization benefit. AA scores are comparable (0.971 vs. 0.974), indicating similar handling of minority classes in this regime.

**10% training regime:** The performance differential becomes pronounced. The 3D CNN degrades sharply — OA drops from 0.977 to 0.593 (Δ = −0.384), and AA collapses from 0.971 to 0.414 (Δ = −0.557). This collapse in AA is particularly telling: it indicates that the 3D CNN disproportionately fails on minority classes when training data is limited, consistent with the model's inability to adequately constrain its 38.5M parameters from ~1,025 training samples. The 2D CNN with PCA degrades far more gracefully, with OA declining from 0.990 to 0.959 (Δ = −0.031) and AA from 0.974 to 0.855 (Δ = −0.119). The Kappa coefficient follows the same pattern: 3D CNN κ drops by 0.448 whereas 2D CNN κ drops by only 0.036.

---

## 9. Discussion: Model Capacity vs. Data Availability

The results illustrate a well-documented but practically important principle: **model capacity must be matched to the available supervision signal.** The 3D CNN's parameter count (38.5M) is approximately 19 times that of the 2D CNN (2.0M). In the 20% regime (~2,050 training samples), this capacity is sufficiently constrained to yield competitive performance. In the 10% regime (~1,025 training samples), the parameter-to-sample ratio becomes severely unfavorable, and the model overfits — particularly for minority classes with very few training examples (in some cases, fewer than 5 samples per class after the split).

PCA, in this context, functions not merely as a compression step but as an inductive bias: it encodes the assumption that the most discriminative spectral information lies along the directions of maximum variance. This assumption is generally reasonable for hyperspectral agricultural scenes, where class-specific spectral signatures tend to align with principal spectral axes. The reduction from 200 to 30 dimensions dramatically constrains the 2D CNN's hypothesis class, providing implicit regularization that proves decisive in the low-data regime.

It is worth noting, however, that this inductive bias is also a limitation. PCA is a linear projection and cannot capture nonlinear spectral interactions. In scenes with greater spectral complexity — or with access to substantially larger labeled datasets — the 3D CNN's additional expressiveness could prove advantageous. The crossover point between these regimes, in terms of labeled sample count, class complexity, and spectral structure, remains an open empirical question.

---

## 10. Limitations

**Single dataset.** All conclusions are drawn from experiments on a single benchmark. Indian Pines represents one type of scene (agricultural, moderate spectral complexity). Generalizability to urban, forested, or geological scenes with different spectral statistics has not been assessed.

**No hyperparameter optimization.** Architectures and training hyperparameters are not tuned via cross-validation. A more carefully regularized 3D CNN — with dropout, batch normalization, or spectral-spatial data augmentation — may perform more competitively in the low-data regime.

**Fixed PCA components.** The number of PCA components (30) is set a priori based on variance retention and convention, not through a cross-validated component search. A different component count may yield different relative performance.

**No repeated trials.** Results are reported from single runs with a fixed random seed. Performance estimates are therefore subject to variance from weight initialization and data split stochasticity. Reporting means and standard deviations over multiple runs would substantially strengthen the reliability of conclusions.

**Fixed patch size.** Only an 11 × 11 neighborhood is evaluated. Spatial context sensitivity — which may differ between the 2D and 3D CNN due to their different receptive field structures — is not characterized.

**Fixed training duration.** Models are trained for a fixed 15 epochs without a held-out validation set for early stopping. This may disadvantage the larger-capacity 3D CNN, which would likely benefit more from regularized training with early stopping.

**Class imbalance unaddressed.** The training set inherits the dataset's pronounced class imbalance without correction. Weighted cross-entropy loss or resampling strategies could potentially improve minority-class accuracy for both models.

---

## 11. Reproducibility

### 11.1 Clone and Install

```bash
git clone https://github.com/<your-username>/hsi-cnn-comparative-study.git
cd hsi-cnn-comparative-study
pip install -r requirements.txt
```

### 11.2 Dataset Preparation

Download the Indian Pines dataset from the [UPV/EHU MultiSpec Research Group](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes):

- `Indian_pines_corrected.mat` — spectral data cube (145 × 145 × 200)
- `Indian_pines_gt.mat` — ground truth label map (145 × 145)

On the linked page, navigate to the **Indian Pines** section and download both files. The notebook expects them at:

```
/kaggle/input/datasets/kundanratakonda/indian-pine-mat-files/
```

If running locally, update the `data_path` variable in the first data-loading cell of [`notebooks/hsi_experiment.ipynb`](notebooks/hsi_experiment.ipynb) to point to your local directory.

### 11.3 Run the Notebook

```bash
jupyter notebook notebooks/hsi_experiment.ipynb
```

Execute all cells in order. The notebook performs, in sequence:

1. Data loading and inspection
2. Band-wise spectral normalization
3. Patch extraction (11 × 11, zero-padded boundaries)
4. Stratified train/test split (20% and 10% regimes)
5. PCA fitting and transform (2D CNN pipeline only)
6. Model definition, training, and evaluation
7. Confusion matrix generation and export to `results/`
8. Results tabulation and CSV export to `results/`

### 11.4 Obtaining Trained Models

Model weights are not stored in this repository due to file size (the 3D CNN checkpoint alone is ~147 MB). Running the notebook end-to-end automatically trains and saves all four models:

```
model_3D_20.pth   ← 3D CNN trained on 20% split
model_2D_20.pth   ← 2D CNN (PCA) trained on 20% split
model_3D_10.pth   ← 3D CNN trained on 10% split
model_2D_10.pth   ← 2D CNN (PCA) trained on 10% split
```

Training time is approximately **15–20 minutes on CPU** or **under 5 minutes on GPU** (e.g. Kaggle with GPU accelerator enabled). To reload a saved model after training:

```python
import torch

# Re-instantiate the architecture (defined in the notebook)
model_3d_20 = CNN3D()
model_3d_20.load_state_dict(torch.load("model_3D_20.pth", map_location="cpu"))
model_3d_20.eval()
```

### 11.5 Random Seed

All experiments use `random_state = 42` for scikit-learn splits and PyTorch weight initialization. Minor numerical differences may arise across CUDA versions or hardware due to non-deterministic GPU operations.

---

## 12. Dependencies

| Package | Version |
|---|---|
| Python | ≥ 3.8 |
| NumPy | ≥ 1.21 |
| SciPy | ≥ 1.7 |
| PyTorch | ≥ 1.11 |
| scikit-learn | ≥ 1.0 |
| matplotlib | ≥ 3.4 |
| seaborn | ≥ 0.11 |
| pandas | ≥ 1.3 |
| jupyter | ≥ 1.0 |

```bash
pip install -r requirements.txt
```

---

## Citation

If you reference this work or the dataset, please cite:

> Baumgardner, M. F., Biehl, L. L., Landgrebe, D. A. (2015). *220 Band AVIRIS Hyperspectral Image Data Set: June 12, 1992 Indian Pine Test Site 3*. Purdue University Research Repository. doi:10.4231/R7RX991C

---

## License

This project is released under the MIT License. See [`LICENSE`](LICENSE) for details.
