"""Project configuration.

Local default:
    data/raw/

Kaggle default:
    /kaggle/input/home-credit-credit-risk-model-stability/

To use a custom local path, set:
    export HOME_CREDIT_ROOT=/path/to/downloaded/kaggle/data
"""

from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_DATA_ROOT = PROJECT_ROOT / "data" / "raw"
KAGGLE_DATA_ROOT = Path("/kaggle/input/home-credit-credit-risk-model-stability")

if "HOME_CREDIT_ROOT" in os.environ:
    ROOT = Path(os.environ["HOME_CREDIT_ROOT"]).expanduser().resolve()
elif KAGGLE_DATA_ROOT.exists():
    ROOT = KAGGLE_DATA_ROOT
else:
    ROOT = LOCAL_DATA_ROOT

TRAIN_DIR = ROOT / "parquet_files" / "train"
TEST_DIR = ROOT / "parquet_files" / "test"
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", PROJECT_ROOT / "outputs"))
RANDOM_STATE = 42
N_SPLITS = 5
