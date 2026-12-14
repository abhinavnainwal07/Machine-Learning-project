# Tabular Regression – Alpha V17

## Overview

This project focuses on predicting two continuous target variables (`t0` and `t1`) from sequential tabular data using machine learning.

The project, **Alpha V17: Causal Features for Tabular Sequence Forecasting**, uses an ensemble of LightGBM regressors and Feed-Forward Neural Networks (MLPs) to generate predictions from historical sequence data.

The main objective was to build an accurate prediction system while following the given training, model-size and inference-time constraints.

## Dataset

- The project uses the provided tabular training and validation datasets.
- The original dataset contains 112 raw input features.
- Data is organized into sequences, with each sequence containing 20,000 time steps.
- Only current and past observations are used to construct features, avoiding information from future observations.
- No external datasets or pretrained models are used.

## Feature Engineering and Preprocessing

Several features were engineered to capture temporal patterns and relationships in the data.

Key techniques include:

- **Lag Features:** Differences between current values and values from previous time steps (10, 100, 1000 and 5000 steps).
- **Order Book Features:** Bid-ask spread, midpoint, queue pressure, depth pressure and order flow.
- **Historical Statistics:** Expanding means, maximums, minimums and exponential moving averages.
- **Rolling Features:** Trailing maximum and minimum values over selected time windows.
- **Trend Features:** Short-term and long-term changes, price movements and sequence progress.
- **Normalization:** Standardization of neural network inputs using training data statistics.
- **Missing Values:** Handling NaN and infinite values, followed by clipping to suitable ranges.

All engineered features are calculated using only information available at the current time step or earlier.

## Models and Algorithms

The final ensemble consists of five models:

### 1. LightGBM Regressors

- Three independent LightGBM model pairs.
- Each pair predicts both target variables using separate regressors.
- Different feature subsets and hyperparameters are used across the three pairs.
- Squared error loss weighted by absolute target magnitude.
- Early stopping based on validation performance.

### 2. Feed-Forward Neural Networks (MLPs)

- Two independently trained neural networks.
- Hidden layer sizes: 384, 192 and 96.
- SiLU activation function.
- Dropout for regularization.
- AdamW optimizer with OneCycle learning-rate scheduling.
- Gradient clipping and early stopping.

### 3. Ensemble Strategy

The predictions from the three LightGBM pairs and two MLPs are standardized and combined using fixed weights.

The final predictions are scaled by 0.55 and clipped to the range [-2, 2].

## Validation Strategy

- Data is split by sequence rather than randomly splitting individual rows.
- A fixed random seed (1789) is used.
- Separate sequence groups are reserved for early stopping, prediction scaling and final holdout evaluation.
- Sampling is performed at randomly offset intervals of 80 time steps.
- Final holdout evaluation is performed after freezing the ensemble.

## Results

| Metric | Result |
|---|---:|
| Public Kaggle Score | **0.442** |
| Original Input Features | 112 |
| LightGBM Model Pairs | 3 |
| Neural Networks | 2 |
| Prediction Targets | 2 |

The public leaderboard score is 0.442. Final holdout weighted Pearson results, saved model size and CPU inference timing are not included here because they require the corresponding run logs.

## Constraints and Compliance

- Uses only the provided training and validation data.
- No external datasets, pretrained models or LLMs.
- Uses hand-crafted causal features.
- Model-size limit: 800 MB.
- Includes a check comparing the compiled tree evaluator with native LightGBM predictions, using a tolerance of 10⁻⁶.
- CPU inference timing includes CSV writing.

## Project Files

```text
tabular-regression/
│
├── README.md
├── tabular_training.ipynb
└── tabular_inference.ipynb
```

## Technologies Used

- Python
- NumPy
- Pandas
- LightGBM
- PyTorch
- Numba
- PyArrow
- Joblib

## Conclusion

This project demonstrates how causal feature engineering, gradient-boosted decision trees and neural networks can be combined to solve sequential tabular forecasting problems.

The ensemble approach helps capture different patterns in the data while maintaining the required prediction and computational constraints.
