**# Boosting Algorithms Comparison

## Project Overview

This project focuses on implementing and comparing three popular boosting algorithms in Machine Learning:

- XGBoost
- LightGBM
- CatBoost

The models were trained and evaluated using the **Breast Cancer Wisconsin dataset** from Scikit-learn.

The main goal of this project is to understand how boosting algorithms work, experiment with their hyperparameters, and evaluate their classification performance.

## Dataset

The project uses the Breast Cancer Wisconsin dataset provided by Scikit-learn.

- **Samples:** 569
- **Features:** 30
- **Classes:** 2
  - 0: Malignant
  - 1: Benign

## Algorithms Used

### 1. XGBoost

An optimized gradient boosting algorithm known for its performance and flexibility.

### 2. LightGBM

A gradient boosting framework designed for efficient and fast training.

### 3. CatBoost

A gradient boosting algorithm that uses ordered boosting techniques and provides effective handling of categorical features.

## Experiments

During the project, I experimented with different hyperparameters to understand their effects on model performance.

Some of the parameters explored:

| Algorithm | Parameters |
|---|---|
| XGBoost | `n_estimators`, `learning_rate`, `max_depth`, `subsample`, `colsample_bytree` |
| LightGBM | `n_estimators`, `learning_rate`, `max_depth`, `num_leaves` |
| CatBoost | `iterations`, `learning_rate`, `depth` |

## Model Performance

The following accuracy scores were obtained during the experiments:

| Algorithm | Accuracy |
|---|---:|
| XGBoost | 94.74% |
| LightGBM | 93.86% |
| CatBoost | 96.49% |

**Note:** These results come from individual experiments. The CatBoost experiment used a different random train-test split, so the scores should not be interpreted as a strictly controlled comparison.

## Evaluation Metrics

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

These metrics provide different perspectives on classification performance.

## Technologies & Libraries

- Python
- Scikit-learn
- XGBoost
- LightGBM
- CatBoost
- NumPy
- Matplotlib

## Key Learnings

Through this project, I gained practical experience in:

- Understanding boosting algorithms.
- Training classification models.
- Hyperparameter tuning.
- Evaluating models using classification metrics.
- Comparing different ensemble learning algorithms.
- Understanding how hyperparameters affect model performance.

## Future Improvements

- Perform a standardized comparison using the same train-test split for all models.
- Apply cross-validation to all algorithms.
- Compare ROC curves and feature importance.
- Explore additional hyperparameter optimization techniques.

---

**This project is part of my ongoing Machine Learning learning journey.****
