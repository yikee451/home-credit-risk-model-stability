# Home Credit Risk Model Stability Prediction

## Project Overview

This project builds a machine learning pipeline for credit default risk prediction using the Home Credit Risk Model Stability dataset from Kaggle. The goal is to predict whether a loan applicant is likely to default while maintaining stable model performance across different validation folds.

Unlike a simple binary classification task, this project focuses on handling large-scale relational financial data, generating customer-level aggregated features, and comparing gradient boosting models for stable credit risk prediction.

## Business Problem

Credit institutions need to identify high-risk applicants while avoiding unnecessary rejection of reliable customers. A stable credit risk model can support loan approval decisions, risk pricing, and customer segmentation.

## Dataset

The dataset contains large-scale relational financial records, including customer application information, credit history, previous loan behavior, and time-related financial features. The original data is stored in multiple tables and needs to be aggregated into a customer-level modeling dataset.

## Methodology

1. Data loading and memory optimization
2. Data type conversion and missing value handling
3. Multi-table aggregation using Polars and Pandas
4. Feature engineering based on numerical, categorical, and date-related variables
5. Feature filtering and correlation-based feature selection
6. Model training with LightGBM and CatBoost
7. Cross-validation using StratifiedGroupKFold
8. Ensemble prediction with a voting model
9. Model evaluation using AUC and Kaggle competition score

## Models

The project mainly uses tree-based gradient boosting models:

* LightGBM
* CatBoost
* Voting ensemble model

These models were selected because they perform well on large-scale tabular data and can handle non-linear relationships, sparse features, and mixed feature types.

## Key Techniques

* Multi-table data processing
* Feature aggregation
* Memory optimization
* Missing value handling
* Categorical feature processing
* Cross-validation
* Ensemble modeling
* Feature importance analysis

## Results

The model achieved a validation score of approximately 0.518 in the Kaggle environment. Ensemble-based inference improved the public leaderboard performance compared with the single-model baseline.

## Tech Stack

Python, Polars, Pandas, NumPy, Scikit-learn, LightGBM, CatBoost, Matplotlib

## Project Structure

```text
home-credit-risk-model-stability/
│
├── README.md
├── requirements.txt
├── notebooks/
│   └── home_credit_risk_modeling.ipynb
└── outputs/
    └── model_scores.csv
```

## Notes

This project was developed based on the Kaggle Home Credit Risk Model Stability competition. The focus is on reproducing and understanding a complete credit risk modeling workflow, including feature engineering, model training, validation, and ensemble-based prediction.
