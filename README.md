# Introduction to Machine Learning Projects

This repository contains two Machine Learning projects developed as part of my Introduction to Machine Learning (IML) coursework.

The projects explore different machine learning approaches, including tabular sequence forecasting and image classification. Both projects focus on feature engineering, model development, validation strategies and performance evaluation under given constraints.

## Projects

### 1. Tabular Regression – Alpha V17

**Objective:** Predict two continuous target variables from sequential tabular data using historical observations.

**Approach:**
- Hand-crafted causal feature engineering.
- Order book and historical statistical features.
- LightGBM regression models.
- Feed-Forward Neural Networks (MLPs).
- Ensemble-based prediction.

**Performance:**
- Public Kaggle Score: **0.442**

**Project Folder:** [`tabular-regression/`](./tabular-regression/)

### 2. Rice Grain Variety Classification

**Objective:** Classify individual rice grains into five varieties using image processing and machine learning.

**Rice Varieties:**
- Arborio
- Basmati
- Ipsala
- Jasmine
- Karacadag

**Approach:**
- Image segmentation and preprocessing.
- Hand-crafted shape, color and texture features.
- Support Vector Machines (SVMs).
- Random Forest feature weighting.
- Multi-Layer Perceptron (MLP).
- Ensemble-based classification.

**Performance:**
- Reported Validation Accuracy: **99.271%**
- Public Kaggle Score: **0.99340**

**Project Folder:** [`rice-image-classification/`](./rice-image-classification/)

## Repository Structure

```text
intro-to-machine-learning-project/
│
├── README.md
│
├── tabular-regression/
│   ├── README.md
│   ├── tabular_training.ipynb
│   └── tabular_inference.ipynb
│
└── rice-image-classification/
    ├── README.md
    ├── rice_training.ipynb
    └── rice_inference.ipynb
```

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- LightGBM
- PyTorch
- SciPy
- Pillow
- Jupyter Notebook

## Key Learning Outcomes

- Understanding different machine learning algorithms.
- Performing feature engineering and data preprocessing.
- Building and evaluating ensemble models.
- Applying validation strategies to prevent data leakage.
- Working with tabular and image datasets.
- Understanding model-size and inference-time constraints.

