# Data Setup Guide

The original Home Credit dataset is **not included** in this repository.

This is intentional. The dataset is large and should be downloaded from Kaggle directly by each user. Keeping raw data out of GitHub is also the correct portfolio practice.

## Option 1: Download manually from Kaggle

1. Open the Kaggle competition page: **Home Credit - Credit Risk Model Stability**.
2. Sign in to Kaggle.
3. Accept the competition rules if required.
4. Download the dataset from the **Data** tab.
5. Unzip the downloaded file into:

```text
data/raw/
```

Expected structure:

```text
data/raw/
├── feature_definitions.csv
├── sample_submission.csv
└── parquet_files/
    ├── train/
    └── test/
```

Then run:

```bash
export HOME_CREDIT_ROOT=data/raw
jupyter notebook notebooks/01_home_credit_risk_modeling.ipynb
```

## Option 2: Download with Kaggle API

Install the Kaggle package:

```bash
pip install kaggle
```

Create a Kaggle API token:

1. Go to Kaggle → Account → API.
2. Click **Create New Token**.
3. Save the downloaded `kaggle.json` file.

On macOS or Linux:

```bash
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

Then run the project script:

```bash
bash scripts/download_kaggle_data.sh
```

Or run the Kaggle command directly:

```bash
kaggle competitions download -c home-credit-credit-risk-model-stability -p data/raw
unzip data/raw/home-credit-credit-risk-model-stability.zip -d data/raw
```

Finally:

```bash
export HOME_CREDIT_ROOT=data/raw
jupyter notebook notebooks/01_home_credit_risk_modeling.ipynb
```

## Common problems

### `403 Forbidden` or `You must accept this competition's rules`

Open the Kaggle competition page in your browser, sign in, and accept the rules first. The API will not download the data until this is done.

### `kaggle: command not found`

Run:

```bash
pip install kaggle
```

Then restart your terminal.

### `OSError: Could not find kaggle.json`

Your API token is not in the right place. It should be here:

```text
~/.kaggle/kaggle.json
```

### Notebook cannot find data

Check whether the folder structure is exactly:

```text
data/raw/parquet_files/train/
data/raw/parquet_files/test/
```

If your data is somewhere else, set:

```bash
export HOME_CREDIT_ROOT=/your/full/path/to/home-credit-data
```
