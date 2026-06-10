# Methodology

## 1. Data preprocessing / 数据预处理

The raw Home Credit dataset is stored across multiple relational parquet files. The preprocessing pipeline uses **Polars lazy scanning / Polars 懒加载扫描** to reduce memory pressure and avoid loading all tables unnecessarily.

Key preprocessing steps:

- normalize data types / 统一数据类型
- parse date variables / 解析日期变量
- cast numeric and categorical fields / 转换数值与类别字段
- remove extremely sparse columns / 删除极高缺失率字段
- remove unstable categorical columns / 删除高基数或单一类别字段

## 2. Feature engineering / 特征工程

The main feature engineering step is to convert historical records into one row per loan application.

Aggregation strategies:

- max aggregation / 最大值聚合
- min aggregation / 最小值聚合
- mean aggregation / 均值聚合
- last record aggregation / 最近记录聚合
- count aggregation / 计数聚合

This is the real value of the project. The model is not only trained on raw application data; it also uses historical credit behavior.

## 3. Modeling / 建模

The project uses tree-based gradient boosting models:

- LightGBM / 轻量梯度提升机
- CatBoost / 类别特征梯度提升模型

Both are suitable for large tabular financial datasets with mixed data types, missing values, and non-linear relationships.

## 4. Validation / 验证

The validation strategy uses **StratifiedGroupKFold / 分层分组交叉验证** with weekly groups. This helps reduce leakage and gives a more realistic estimate of model stability.
