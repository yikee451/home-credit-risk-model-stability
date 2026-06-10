"""Data loading and preprocessing pipeline."""

import gc
import polars as pl

from .config import TRAIN_DIR, TEST_DIR
from .core import SchemaGen, Utility, filter_cols, transform_cols, handle_dates


def build_train_data() -> pl.DataFrame:
    """Build the customer-level training dataset from Home Credit relational tables."""
    data_store = {
        "df_base": SchemaGen.scan_files(TRAIN_DIR / "train_base.parquet"),
        "depth_0": [
            SchemaGen.scan_files(TRAIN_DIR / "train_static_cb_0.parquet"),
            SchemaGen.scan_files(TRAIN_DIR / "train_static_0_*.parquet"),
        ],
        "depth_1": [
            SchemaGen.scan_files(TRAIN_DIR / "train_applprev_1_*.parquet", 1),
            SchemaGen.scan_files(TRAIN_DIR / "train_tax_registry_a_1.parquet", 1),
            SchemaGen.scan_files(TRAIN_DIR / "train_tax_registry_b_1.parquet", 1),
            SchemaGen.scan_files(TRAIN_DIR / "train_tax_registry_c_1.parquet", 1),
            SchemaGen.scan_files(TRAIN_DIR / "train_credit_bureau_a_1_*.parquet", 1),
            SchemaGen.scan_files(TRAIN_DIR / "train_credit_bureau_b_1.parquet", 1),
            SchemaGen.scan_files(TRAIN_DIR / "train_other_1.parquet", 1),
            SchemaGen.scan_files(TRAIN_DIR / "train_person_1.parquet", 1),
            SchemaGen.scan_files(TRAIN_DIR / "train_deposit_1.parquet", 1),
            SchemaGen.scan_files(TRAIN_DIR / "train_debitcard_1.parquet", 1),
        ],
        "depth_2": [
            SchemaGen.scan_files(TRAIN_DIR / "train_credit_bureau_a_2_*.parquet", 2),
            SchemaGen.scan_files(TRAIN_DIR / "train_credit_bureau_b_2.parquet", 2),
        ],
    }

    df_train = (
        SchemaGen.join_dataframes(**data_store)
        .pipe(filter_cols)
        .pipe(transform_cols)
        .pipe(handle_dates)
        .pipe(Utility.reduce_memory_usage, "df_train")
    )
    gc.collect()
    return df_train


def build_test_data(train_columns: list[str]) -> pl.DataFrame:
    """Build the customer-level test dataset and align it with training columns."""
    data_store = {
        "df_base": SchemaGen.scan_files(TEST_DIR / "test_base.parquet"),
        "depth_0": [
            SchemaGen.scan_files(TEST_DIR / "test_static_cb_0.parquet"),
            SchemaGen.scan_files(TEST_DIR / "test_static_0_*.parquet"),
        ],
        "depth_1": [
            SchemaGen.scan_files(TEST_DIR / "test_applprev_1_*.parquet", 1),
            SchemaGen.scan_files(TEST_DIR / "test_tax_registry_a_1.parquet", 1),
            SchemaGen.scan_files(TEST_DIR / "test_tax_registry_b_1.parquet", 1),
            SchemaGen.scan_files(TEST_DIR / "test_tax_registry_c_1.parquet", 1),
            SchemaGen.scan_files(TEST_DIR / "test_credit_bureau_a_1_*.parquet", 1),
            SchemaGen.scan_files(TEST_DIR / "test_credit_bureau_b_1.parquet", 1),
            SchemaGen.scan_files(TEST_DIR / "test_other_1.parquet", 1),
            SchemaGen.scan_files(TEST_DIR / "test_person_1.parquet", 1),
            SchemaGen.scan_files(TEST_DIR / "test_deposit_1.parquet", 1),
            SchemaGen.scan_files(TEST_DIR / "test_debitcard_1.parquet", 1),
        ],
        "depth_2": [
            SchemaGen.scan_files(TEST_DIR / "test_credit_bureau_a_2_*.parquet", 2),
            SchemaGen.scan_files(TEST_DIR / "test_credit_bureau_b_2.parquet", 2),
        ],
    }

    df_test = (
        SchemaGen.join_dataframes(**data_store)
        .pipe(transform_cols)
        .pipe(handle_dates)
        .select([col for col in train_columns if col != "target"])
        .pipe(Utility.reduce_memory_usage, "df_test")
    )
    gc.collect()
    return df_test
