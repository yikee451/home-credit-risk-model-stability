# Home Credit Risk Model Stability Prediction

A portfolio-ready credit risk modeling project based on the Kaggle **Home Credit - Credit Risk Model Stability** competition.

This repository refactors a Kaggle notebook into a cleaner machine learning project: multi-table data processing, customer-level feature aggregation, gradient boosting models, cross-validation, and ensemble inference.

> **Positioning:** This is a financial risk analytics project, not just a Kaggle submission notebook. The focus is on building a reproducible credit default prediction pipeline and explaining the modeling choices.

---

## 1. Business Problem

Credit institutions need to identify applicants with higher default risk while avoiding unnecessary rejection of reliable customers. A stable model can support:

- loan approval decisions / 贷款审批决策
- risk pricing / 风险定价
- customer segmentation / 客户分层
- portfolio risk monitoring / 组合风险监控

The key challenge is not only predictive performance, but also **model stability / 模型稳定性** across different time groups and validation folds.

---

## 2. Dataset

The project uses the Kaggle Home Credit Risk Model Stability dataset. The raw data contains multiple relational tables, including:

- base application records / 基础申请记录
- static customer features / 静态客户特征
- previous applications / 历史贷款申请
- credit bureau records / 征信记录
- deposit and debit card information / 存款与借记卡信息
- person-level and tax registry information / 人员与税务登记信息

Raw data is **not included** in this repository. See [`data/README.md`](data/README.md) for the expected folder structure.

---

## 3. Methodology

```mermaid
flowchart LR
    A[Raw relational parquet tables] --> B[Schema normalization]
    B --> C[Multi-table aggregation]
    C --> D[Date and categorical feature processing]
    D --> E[Feature filtering]
    E --> F[LightGBM and CatBoost training]
    F --> G[StratifiedGroupKFold validation]
    G --> H[Voting ensemble inference]
    H --> I[Risk score output]
```

### Core workflow

1. **Data loading / 数据读取**  
   Use Polars lazy scanning to read large parquet files efficiently.

2. **Schema processing / 数据结构处理**  
   Convert date, numeric, categorical, and group columns into consistent data types.

3. **Feature aggregation / 特征聚合**  
   Aggregate historical records into customer-level features using max, min, mean, last, and count operations.

4. **Feature filtering / 特征筛选**  
   Remove columns with excessive missing values or unstable high-cardinality categorical values.

5. **Modeling / 建模**  
   Train LightGBM and CatBoost models, then combine them with a voting ensemble.

6. **Validation / 验证**  
   Use StratifiedGroupKFold to reduce leakage across weekly groups and evaluate model stability.

---

## 4. Models

| Model | Why it is used |
|---|---|
| LightGBM / 轻量梯度提升机 | Efficient for large tabular datasets and sparse features |
| CatBoost / 类别特征梯度提升模型 | Strong handling of categorical variables and non-linear relationships |
| Voting Ensemble / 投票集成模型 | Reduces single-model variance and improves prediction stability |

---

## 5. Evaluation

Main metrics:

- **AUC / 曲线下面积**: ranking quality for default risk prediction
- **Gini coefficient / 基尼系数**: common credit risk metric, calculated as `2 × AUC - 1`
- **Cross-validation stability / 交叉验证稳定性**: fold-to-fold performance consistency
- **Kaggle score / 比赛得分**: external benchmark from the competition environment

Reference run history from the uploaded Kaggle versions:

| Version | Validation Score | Kaggle/Public Score | Note |
|---|---:|---:|---|
| Credit Risk Prediction with LightGBM and CatBoost 99b359 | 0.51801 | 0.59262 | main project version |
| This is the way - Version 2 | 0.51658 | 0.63490 | inference-oriented version |
| Fork of This is the way - Version 1 | 0.51774 | 0.65866 | archived reference only |

The GitHub project uses the **99b359** notebook as the main source because it is cleaner for portfolio presentation than the forked inference notebooks.

---

## 6. Repository Structure

```text
home-credit-risk-model-stability/
│
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
│
├── data/
│   └── README.md
│
├── notebooks/
│   ├── 01_home_credit_risk_modeling.ipynb
│   └── archive/
│       └── original_99b359.ipynb
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── core.py
│   ├── pipeline.py
│   ├── modeling.py
│   └── evaluation.py
│
├── docs/
│   ├── methodology.md
│   ├── model_card.md
│   ├── interview_explanation.md
│   ├── resume_bullets.md
│   └── github_upload_guide.md
│
└── outputs/
    ├── model_scores.csv
    └── figures/
        └── pipeline_overview.md
```

---

## 7. How to Run

The raw Kaggle dataset is **not uploaded** to this repository. Users should download it from Kaggle and place it under `data/raw/`. This is the correct GitHub practice for large competition data.

### Step 1: Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/home-credit-risk-model-stability.git
cd home-credit-risk-model-stability
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Download Kaggle data

Manual download:

1. Open the Kaggle competition page: **Home Credit - Credit Risk Model Stability**.
2. Sign in and accept the competition rules.
3. Download the data from the Data tab.
4. Unzip it into `data/raw/`.

Expected structure:

```text
data/raw/
├── feature_definitions.csv
├── sample_submission.csv
└── parquet_files/
    ├── train/
    └── test/
```

Or use Kaggle API:

```bash
pip install kaggle
bash scripts/download_kaggle_data.sh
```

If the Kaggle API returns a permission error, open the competition page in your browser and accept the rules first.

### Step 4: Run the notebook

```bash
export HOME_CREDIT_ROOT=data/raw
jupyter notebook notebooks/01_home_credit_risk_modeling.ipynb
```

On Kaggle Notebook, attach the competition dataset and run directly. The project automatically detects Kaggle's default input path.

For more details, see [`docs/data_setup.md`](docs/data_setup.md).

---

## 8. What I Would Improve Next

This project is already portfolio-ready, but the next technical improvements would be:

- add feature importance plots / 特征重要性图
- add SHAP interpretation / SHAP 模型解释
- compare single models vs ensemble / 单模型与集成模型对比
- run time-based validation / 时间切分验证
- add calibration analysis / 概率校准分析

---

## 9. Tech Stack

Python, Polars, Pandas, NumPy, Scikit-learn, LightGBM, CatBoost, Matplotlib, Jupyter Notebook
