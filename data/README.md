# Data

Raw data is not included in this repository.

Download the dataset from Kaggle:

**Competition:** Home Credit - Credit Risk Model Stability  
**Kaggle slug:** `home-credit-credit-risk-model-stability`

## Expected folder structure

After downloading and unzipping, place the data like this:

```text
data/raw/
├── feature_definitions.csv
├── sample_submission.csv
└── parquet_files/
    ├── train/
    └── test/
```

The code reads the data from `data/raw/` by default for local execution. You can also override the path with:

```bash
export HOME_CREDIT_ROOT=/path/to/downloaded/kaggle/data
```

## Download with Kaggle API

From the project root:

```bash
pip install kaggle
bash scripts/download_kaggle_data.sh
```

If the API fails, open the Kaggle competition page first and accept the competition rules.

## Why the data is not uploaded

The Kaggle dataset is large and should be downloaded directly from Kaggle by each user. This repository only stores code, documentation, and small output summaries.
