# GitHub Upload Guide

## Recommended repository name

```text
home-credit-risk-model-stability
```

Do not use names such as `fork-of-this-is-the-way`, `copy`, or `kaggle-notebook`.

## Upload steps

```bash
git init
git add .
git commit -m "Initial portfolio-ready Home Credit risk modeling project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/home-credit-risk-model-stability.git
git push -u origin main
```

## Before pushing

Check that you are not uploading:

- raw Kaggle parquet files
- submission files from every experiment
- large model artifacts
- notebook checkpoints
- copied/fork-looking filenames

## What to show recruiters

Send the GitHub README link, not the archived original notebook. The main project file is:

```text
notebooks/01_home_credit_risk_modeling.ipynb
```
