# Rice Grain Variety Classification

## Overview

This project focuses on classifying rice grains into five different varieties using image processing and classical machine learning techniques.

The five rice varieties are:

1. Arborio
2. Basmati
3. Ipsala
4. Jasmine
5. Karacadag

Instead of relying on deep learning or pretrained image models, this project uses hand-crafted image features and an ensemble of classical machine learning classifiers.

The main objective is to achieve high classification accuracy while satisfying the given model-size and inference-time constraints.

## Dataset

- Uses the provided dataset containing 25,000 labeled JPEG images.
- Each image represents an individual rice grain.
- Five different rice varieties are used as classification labels.
- Image IDs and labels are provided through the training manifest.
- Byte-identical images are grouped using their BLAKE2b hashes to prevent identical images from being separated across validation groups.

No external datasets or pretrained models are used.

## Image Processing and Feature Engineering

The project uses extensive image processing to extract meaningful measurements from individual rice grains.

### 1. Image Segmentation

- Convert RGB images into grayscale intensity representations.
- Apply Gaussian smoothing and downsampling.
- Estimate the background using morphological opening and Gaussian smoothing.
- Apply Otsu thresholding to separate the grain from its background.
- Extract the largest connected component and fill holes.
- Refine the grain mask and isolate its core and boundary regions.

### 2. Grain Alignment

- Use the grain's shape and principal axes to estimate its orientation.
- Align grains along their major axis.
- Create normalized grids for consistent feature extraction.
- Use width and centerline measurements to maintain consistent orientation.

### 3. Hand-Crafted Features

Several types of features are extracted:

**Shape Features**
- Grain length and width.
- Aspect ratio and eccentricity.
- Area and perimeter measurements.
- Convex hull and solidity.
- Width and centerline profiles.

**Color Features**
- RGB and grayscale statistics.
- Color percentiles and variance.
- Channel differences and covariance.
- Core, tip, rim and background color measurements.

**Texture Features**
- Gaussian residuals.
- Directional gradients.
- Local Binary Patterns (LBP).
- Surface variation and local contrast.
- Intensity and texture measurements at different scales.

**Additional V5 Features**

The V5 feature set adds more detailed measurements of:

- Convex hull geometry.
- Grain profiles at different mask thresholds.
- Color statistics across different distance bands.
- Surface variation at multiple Gaussian scales.
- Local texture and brightness differences.
- Contour and boundary characteristics.

## Models and Algorithms

The final classification system combines multiple classical machine learning models.

### 1. Support Vector Machines (SVMs)

- Uses RBF-kernel Support Vector Machines.
- Trains binary classifiers for all ten possible pairs of the five rice varieties.
- Uses standardized and clipped features.
- Applies feature weighting using Random Forest feature importance.
- Uses PCA-like projections derived from SVM gradients to improve feature representation.
- Combines pairwise classification scores using log-sigmoid contributions and softmax.

### 2. Random Forest Classifier

Random Forests are used to estimate feature importance and assign weights to input features before SVM classification.

The project uses two feature branches with different Random Forest configurations.

### 3. Multi-Layer Perceptron (MLP)

A feed-forward neural network is also included in the ensemble.

Configuration:
- Hidden layers: 160 and 80 neurons.
- Standardized input features.
- 96-component whitened PCA representation.
- L2 regularization.
- Feature masking for regularization.
- Averaging of parameters from selected later training passes.

### 4. Ensemble Strategy

The final model combines three major components:

- Pairwise SVM classification models.
- Additional SVM models using the expanded V5 feature set.
- A Multi-Layer Perceptron classifier.

The selected ensemble assigns:
- 50% weight to the first SVM feature branch.
- 37.5% weight to the additional V5 SVM branch.
- 12.5% weight to the MLP branch.

This combination helps capture complementary information from grain shape, color and texture.

## Validation Strategy

- Uses Stratified Group K-Fold validation.
- Uses five folds with random seed 137 in the reported experiment.
- Groups byte-identical images using BLAKE2b hashes.
- Uses a separate development split for ensemble selection.
- Refits the final submission models on all labeled images.

**Implementation note:** The uploaded training notebook currently uses the first generated StratifiedGroupKFold split through `next()`. The five-fold pooled validation results described in the project report should therefore be verified against the original experiment before treating them as reproduced by this notebook.

## Results

| Metric | Result |
|---|---:|
| Reported V5 Validation Accuracy | **99.271%** |
| Reported Validation Errors | 164 |
| Public Kaggle Score | **0.99340** |
| Rice Varieties | 5 |
| V5 Model Size | 70.47 MB |

The reported V5 validation accuracy and public Kaggle score come from the project report. The validation implementation discrepancy described above should be resolved before claiming that the uploaded notebook reproduces the reported validation result.

### V4 vs V5 Comparison

| Version | Validation Accuracy | Errors |
|---|---:|---:|
| V4 | 99.200% | 180 |
| V5 | 99.271% | 164 |

V5 corrected 41 errors made by V4 while introducing 25 additional errors, resulting in an overall improvement.

## Constraints and Compliance

- Uses only the supplied rice image dataset.
- No external datasets or pretrained models.
- No image augmentation.
- Uses hand-crafted image measurements and classical machine learning algorithms.
- Model-size limit: 800 MB.
- Reported V5 checkpoint size: 70.47 MB.
- Reported CPU inference time: 2.74 seconds per 100 images, including feature extraction, prediction and submission writing.

## Project Files

```text
rice-image-classification/
│
├── README.md
├── rice_training.ipynb
└── rice_inference.ipynb
```

## Technologies Used

- Python
- NumPy
- Pandas
- OpenCV-style image processing using SciPy and Pillow
- Scikit-learn
- Support Vector Machines (SVM)
- Random Forest
- Principal Component Analysis (PCA)
- Multi-Layer Perceptron (MLP)
- Joblib

## Conclusion

This project demonstrates that carefully designed hand-crafted features combined with classical machine learning algorithms can achieve excellent results in image classification.

By combining grain segmentation, shape analysis, color measurements and texture extraction with an ensemble of SVMs, Random Forests and an MLP, the project achieves a reported public Kaggle score of 0.99340 while keeping the saved model well below the specified size limit.
