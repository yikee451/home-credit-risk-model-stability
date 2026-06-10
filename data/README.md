# Data Directory

This directory is used to store the Kaggle dataset required for the Home Credit Risk Model Stability project.

The original dataset is not included in this repository due to file size and Kaggle competition data usage rules.

## How to Get the Data

Download the dataset from the Kaggle competition page:

**Home Credit - Credit Risk Model Stability**

You can either download the files manually from Kaggle or use the provided script:

```bash
bash scripts/download_kaggle_data.sh
```

## Expected Directory Structure

After downloading and extracting the data, the directory should look like this:

```text
data/
├── README.md
├── raw/
│   ├── train/
│   ├── test/
│   ├── sample_submission.csv
│   └── feature_definitions.csv
└── processed/
```

## Raw Data

Place the original Kaggle files under:

```text
data/raw/
```

The `raw` folder should contain the original competition data without manual modification.

## Processed Data

Intermediate files generated during preprocessing can be stored under:

```text
data/processed/
```

These files are ignored by Git and should not be uploaded to the repository.

## Files Not Tracked by Git

The following files and folders should not be committed:

```text
data/raw/
data/processed/
*.csv
*.parquet
*.zip
*.pkl
*.joblib
```

This keeps the repository lightweight and avoids uploading large competition datasets.

## Important Note

To reproduce the full modeling pipeline, users must download the Kaggle dataset separately and place it in the correct folder structure before running the notebooks or scripts.
