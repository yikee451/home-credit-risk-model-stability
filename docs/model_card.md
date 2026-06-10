# Model Card

## Intended use

This model predicts the relative default risk of loan applicants. It should be used as a decision-support tool, not as a fully automated approval system.

## Input

Customer application information, credit history, previous loan behavior, and aggregated relational features from the Home Credit dataset.

## Output

A default risk score between 0 and 1.

## Metrics

- AUC / 曲线下面积
- Gini coefficient / 基尼系数
- Cross-validation stability / 交叉验证稳定性

## Limitations

- The project is based on a Kaggle competition dataset, not live bank production data.
- The model is not calibrated for real lending decisions.
- Fairness, explainability, and regulatory validation would be required before any real-world deployment.
- Some archived notebooks are inference-oriented and should not be presented as the main project logic.

## Ethical note

Credit risk models can affect access to financial services. In real use, they require bias checks, explainability, monitoring, and human review.
