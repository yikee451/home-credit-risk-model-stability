# Home Credit Risk Model Stability Prediction

## Project Overview

This project builds a machine learning pipeline for credit default risk prediction using the Kaggle **Home Credit - Credit Risk Model Stability** dataset.

The goal is to predict the probability that a loan applicant may default while maintaining stable model performance across different validation folds. The project focuses on large-scale relational data processing, feature engineering, model training, cross-validation, and ensemble-based prediction.

This repository does not include the original Kaggle dataset due to file size and competition data usage rules. Users can download the dataset directly from Kaggle and place it under the required local directory.

## Business Problem

Credit institutions need to evaluate the default risk of loan applicants accurately and consistently. A stable credit risk model can support loan approval decisions, risk pricing, and customer segmentation.

In this project, the modeling task is treated as a binary classification problem, where the model estimates whether an applicant is likely to default.

## Dataset

The dataset comes from the Kaggle competition:

**Home Credit - Credit Risk Model Stability**

The original data contains multiple relational tables, including application records, credit history, previous loan information, and other customer-related financial features.

Because the dataset is large and subject to Kaggle competition rules, the raw data is not stored in this GitHub repository.

## Data Setup

To run this project locally, download the data from Kaggle and place it under:

```text
data/raw/
```

Expected structure:

```text
data/raw/
├── train/
├── test/
├── sample_submission.csv
└── feature_definitions.csv
```

You can download the dataset manually from Kaggle, or use the provided script:

```bash
bash scripts/download_kaggle_data.sh
```

Before using the script, make sure the Kaggle API is properly configured on your machine.

## Methodology

The project follows a complete credit risk modeling workflow:

1. Data loading and path configuration
2. Memory optimization
3. Data type conversion
4. Missing value handling
5. Multi-table feature aggregation
6. Numerical, categorical, and date-based feature engineering
7. Feature filtering and correlation reduction
8. Model training with LightGBM and CatBoost
9. Cross-validation using StratifiedGroupKFold
10. Ensemble prediction and evaluation

## Models Used

The main models used in this project are:

* LightGBM
* CatBoost
* Voting ensemble model

These models were selected because gradient boosting models are effective for large-scale tabular data and can capture non-linear relationships between financial features and default risk.

## Evaluation Metrics

The project uses AUC-based evaluation and Kaggle competition scores to assess model performance. Cross-validation is used to evaluate model stability across different data splits.

Key evaluation concepts include:

* AUC
* Cross-validation score
* Model stability
* Ensemble performance
* Feature importance

## Project Structure

```text
home-credit-risk-model-stability/
│
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
│
├── data/
│   ├── README.md
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_home_credit_risk_modeling.ipynb
│   ├── 02_cleaned_original_logic.ipynb
│   └── archive/
│
├── src/
│   ├── config.py
│   ├── core.py
│   ├── pipeline.py
│   ├── modeling.py
│   └── evaluation.py
│
├── scripts/
│   └── download_kaggle_data.sh
│
├── docs/
│   ├── data_setup.md
│   ├── methodology.md
│   ├── model_card.md
│   ├── interview_explanation.md
│   ├── resume_bullets.md
│   └── github_upload_guide.md
│
└── outputs/
    ├── model_scores.csv
    └── figures/
```

## How to Run

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/home-credit-risk-model-stability.git
cd home-credit-risk-model-stability
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the Kaggle dataset:

```bash
bash scripts/download_kaggle_data.sh
```

Run the main notebook:

```bash
jupyter notebook notebooks/01_home_credit_risk_modeling.ipynb
```

## Kaggle API Setup

To use the Kaggle API, install the Kaggle package:

```bash
pip install kaggle
```

Then download your Kaggle API token from your Kaggle account settings and place `kaggle.json` under:

```text
~/.kaggle/kaggle.json
```

Set the correct permission:

```bash
chmod 600 ~/.kaggle/kaggle.json
```

After that, the download script can be used to retrieve the dataset.

## Key Techniques

* Large-scale relational data processing
* Feature aggregation
* Memory optimization
* Missing value handling
* Categorical feature processing
* Date-based feature engineering
* Cross-validation
* Gradient boosting models
* Ensemble learning
* Model stability evaluation

## Tech Stack

* Python
* Polars
* Pandas
* NumPy
* Scikit-learn
* LightGBM
* CatBoost
* Matplotlib
* Jupyter Notebook

## Notes

This project is based on the Kaggle Home Credit Risk Model Stability competition. The purpose of this repository is to demonstrate a structured credit risk modeling workflow, including data preprocessing, feature engineering, model training, validation, and ensemble prediction.

The original competition data is not included in this repository. Please download it directly from Kaggle before running the project.
