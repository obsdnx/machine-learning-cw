# machine-learning-cw
An end-to-end Machine Learning project analyzing, tuning, and evaluating classical classification algorithms on a high-dimensional dataset ($784$ features) exhibiting strong class imbalance.

# Supervised Machine Learning & Evaluation Framework

An end-to-end Machine Learning project analyzing, tuning, and evaluating classical classification algorithms on a high-dimensional dataset ($784$ features) exhibiting strong class imbalance. 

This repository covers the complete pipeline: from Exploratory Data Analysis (EDA) and dimensionality reduction to hyperparameter tuning via custom Stratified $K$-Fold Cross-Validation, and rigorous metric diagnostics.

## 📊 Project Workflow & Methodology

### 1. Data Exploration & Imbalance Handling
* **Dimensionality:** Dataset consists of $4000$ examples mapped across $784$ features (e.g., $28 \times 28$ pixel maps).
* **Class Imbalance:** Features a highly uneven target variable layout with a **3.87:1 imbalance ratio** (Class `-1`: $79.5\%$, Class `+1`: $20.6\%$).
* **Pre-processing:** Implements robust feature scaling strategies (`StandardScaler` and `MinMaxScaler`) inside clean, leak-proof scikit-learn pipelines.

### 2. Dimensionality Reduction
* Employs Principal Component Analysis (**PCA**) to capture maximum variance while reducing feature footprint to lower execution costs and mitigate the curse of dimensionality.

### 3. Model Architecture Exploration
The pipeline tracks, trains, and evaluates four diverse classifiers:
* **Logistic Regression:** Log-linear decision boundary profiling with regularization tuning.
* **K-Nearest Neighbors (KNN):** Distance-based non-parametric classifier optimizing neighborhood limits ($k$).
* **Support Vector Classifier (SVC):** Kernel-based maximal margin classification optimization.
* **Random Forest:** Ensemble bagging tree architecture tuning estimators and leaf depths.

### 4. Hyperparameter Optimization & Validation
* Utilizes a deterministic pseudo-random infrastructure based on a fixed random seed `2209660` for rigorous reproducibility.
* Employs **Stratified K-Fold Cross-Validation** during grid search optimization to safeguard validation splits against skewed distributions.
* Deep dive evaluation using multiple robust metrics: Accuracy, Balanced Accuracy, F1-Score, ROC-AUC, Average Precision (PR-AUC), and Matthew's Correlation Coefficient (MCC).

## 🛠️ Stack & Dependencies

* **Language:** Python 3.x
* **Libraries:** `scikit-learn`, `numpy`, `pandas`, `scipy`, `matplotlib`

---

## Report: CS909 Machine Learning — Coursework 2

**Student:** Anais (u2209660)  
**Task:** Binary image classification on a fashion clothing dataset

### Problem Overview

The dataset consists of 4,000 labelled 28×28 grayscale images (784 features each) and 4,000 unlabelled test images, with a binary target {-1, +1}. The positive class (+1) accounts for only 20.6% of training examples (3.87:1 imbalance), making standard accuracy an unreliable primary metric. AUC-ROC was used as the main evaluation criterion throughout.

### Baseline Evaluation (Question 2)

A k-Nearest Neighbours classifier (k=5) on raw pixel features established the baseline:

| Metric | Mean | Std |
|---|---|---|
| Accuracy | 0.9362 | ±0.0135 |
| Balanced Accuracy | 0.8841 | ±0.0291 |
| AUC-ROC | 0.9413 | ±0.0195 |
| AUC-PR | 0.8666 | ±0.0388 |
| F1 | 0.8362 | ±0.0382 |
| MCC | 0.7990 | ±0.0447 |

The kNN result confirms meaningful structure in the raw pixel space but highlights the limitation of Euclidean distance: visually similar garments can be far apart in pixel space while perceptually dissimilar garments may be close.

### Preprocessing and Normalisation (Question 3)

Four normalisation strategies were evaluated on the RBF SVM to isolate preprocessing impact:

| Strategy | AUC-ROC |
|---|---|
| Raw pixels | 0.9510 ± 0.0075 |
| StandardScaler | 0.9530 ± 0.0058 |
| MinMaxScaler | 0.9504 ± 0.0072 |
| **Normalizer** | **0.9592 ± 0.0072** |

`Normalizer` (L2 per-sample normalisation) performed best by removing per-sample brightness variation while preserving relative pixel intensity patterns — a particularly useful property given the dataset shift detected later.

### Model Comparison (Question 3)

Four model families were tuned via 5-fold stratified cross-validation grid search:

| Model | Best Hyperparameters | AUC-ROC |
|---|---|---|
| Linear SVM | C=10.0 | 0.9495 |
| Polynomial SVM | C=1.0, degree=3, gamma='scale' | 0.9622 |
| **RBF SVM** | **C=10.0, gamma='scale'** | **0.9674** |
| Random Forest | max_depth=10, n_estimators=100, balanced weights | 0.9670 |

Non-linear kernels substantially outperform the linear variant, confirming that the class boundary in pixel space is non-linear. RBF SVM and Random Forest perform comparably, with RBF SVM marginally ahead.

### Dimensionality Reduction via PCA (Question 4)

PCA was applied prior to RBF SVM to assess the effect of reducing the 784-dimensional feature space:

| Components | Variance Retained | AUC-ROC |
|---|---|---|
| 10 | ~60% | 0.9498 ± 0.0099 |
| 30 | ~80% | 0.9669 ± 0.0122 |
| **50** | **~88%** | **0.9701 ± 0.0106** |
| 100 | ~94% | 0.9704 ± 0.0108 |

50 components was selected as the optimal tradeoff — a marginal 0.0003 AUC gain from doubling to 100 components does not justify the increased dimensionality. The PCA basis vectors ("eigen-garments") reveal interpretable structural patterns in the clothing images.

### Dataset Shift Detection (Question 5)

A logistic regression classifier was trained to distinguish training from test samples (synthetic binary label: 0=train, 1=test). The resulting AUC-ROC of **0.9595 ± 0.0033** reveals a severe distributional mismatch — the two sets are nearly separable.

The most discriminative region is the top-centre of the image (row 1, col 15), suggesting systematic differences in background style, garment centering, contrast, or garment diversity between splits. Data augmentation (Gaussian noise + rotation) produced only a −0.0015 AUC-ROC change, confirming the shift is structural rather than a simple geometric transformation.

### Final Optimised Pipeline (Question 6)

The best end-to-end pipeline is:

```
Normalizer → PCA(50 components) → RBF SVM (C=10, gamma='scale', class_weight='balanced')
```

**5-Fold Cross-Validation Results:**

| Metric | Mean | Std |
|---|---|---|
| Accuracy | 0.9345 | ±0.0119 |
| Balanced Accuracy | 0.9115 | ±0.0267 |
| **AUC-ROC** | **0.9681** | ±0.0107 |
| AUC-PR | 0.9153 | ±0.0181 |
| F1 | 0.8450 | ±0.0315 |
| MCC | 0.8046 | ±0.0394 |

**Improvement over kNN baseline:**
- AUC-ROC: 0.9413 → 0.9681 (+0.0268)
- Balanced Accuracy: 0.8841 → 0.9115 (+0.0274)

### Robustness and Generalisation

A learning curve analysis (10%–100% of training data) shows performance saturating at 75% of data (AUC-ROC 0.9702), with no further gain at 100% (0.9678). This plateau indicates that **sample size is not the bottleneck** — the dataset shift is the primary constraint on generalisation. Cross-validation estimates (~0.9681) are therefore likely optimistic relative to true held-out test performance.

### Key Conclusions

1. **Non-linearity is essential:** RBF and polynomial SVMs substantially outperform linear SVM, confirming complex decision boundaries in pixel space.
2. **Preprocessing matters:** L2 normalisation per sample outperforms global scaling, particularly in the presence of brightness/contrast shift.
3. **PCA adds value:** 50 components (~88% variance) improves over full-dimensional RBF SVM while reducing noise and computation.
4. **Class imbalance must be handled explicitly:** `class_weight='balanced'` drives a +2.74pp improvement in Balanced Accuracy.
5. **Dataset shift is the limiting factor:** The near-separability of train/test distributions (shift AUC 0.9595) means CV performance is an upper bound. Domain adaptation or test-time normalisation strategies would be the logical next step.

