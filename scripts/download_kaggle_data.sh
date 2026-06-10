#!/usr/bin/env bash
set -euo pipefail

COMPETITION="home-credit-credit-risk-model-stability"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${PROJECT_ROOT}/data/raw"

mkdir -p "${DATA_DIR}"

echo "Downloading Kaggle competition data: ${COMPETITION}"
echo "Target folder: ${DATA_DIR}"
echo ""
echo "Before running this script, make sure:"
echo "1) You have a Kaggle account"
echo "2) You accepted the competition rules on Kaggle"
echo "3) Your Kaggle API token is saved as ~/.kaggle/kaggle.json"
echo ""

kaggle competitions download -c "${COMPETITION}" -p "${DATA_DIR}"

ZIP_FILE="${DATA_DIR}/${COMPETITION}.zip"
if [ -f "${ZIP_FILE}" ]; then
  echo "Unzipping ${ZIP_FILE} ..."
  unzip -q -o "${ZIP_FILE}" -d "${DATA_DIR}"
  echo "Done."
else
  echo "Download finished, but zip file was not found at ${ZIP_FILE}. Please check Kaggle output."
fi

echo ""
echo "Expected data structure:"
echo "data/raw/"
echo "├── feature_definitions.csv"
echo "├── sample_submission.csv"
echo "└── parquet_files/"
echo "    ├── train/"
echo "    └── test/"
echo ""
echo "Run locally with:"
echo "export HOME_CREDIT_ROOT=${DATA_DIR}"
