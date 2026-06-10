# Interview Explanation

## 30-second version

I built a credit risk prediction project based on the Kaggle Home Credit Risk Model Stability dataset. The main challenge was that the data came from multiple relational tables, so I used Polars and Pandas to aggregate historical loan, credit bureau, and customer behavior records into customer-level features. Then I trained LightGBM and CatBoost models with StratifiedGroupKFold validation and combined them through an ensemble to improve prediction stability.

## 中文版本

我做了一个基于 Kaggle Home Credit 数据集的信贷违约风险预测项目。这个项目的难点不是简单建模，而是原始数据来自多张关系型表，所以我用 Polars 和 Pandas 把历史贷款记录、征信记录和客户行为数据聚合成客户级特征。之后使用 LightGBM 和 CatBoost 进行建模，通过 StratifiedGroupKFold 做交叉验证，并用集成模型提升预测稳定性。

## Strong answer if asked: "What did you actually do?"

I did not just run a model on a clean CSV. I worked on the full modeling pipeline: multi-table data processing, feature aggregation, missing-value filtering, categorical feature handling, model training, cross-validation, and ensemble inference. The main learning point was how feature engineering and validation design matter more than blindly stacking models.

## 中文强回答

我不是简单拿一个干净 CSV 跑模型，而是整理了完整建模流程：多表数据处理、聚合特征构建、缺失值筛选、类别变量处理、模型训练、交叉验证和集成推理。这个项目让我更清楚地理解到，金融风控项目里特征工程和验证方式往往比单纯堆模型更重要。
