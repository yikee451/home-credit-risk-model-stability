# Pipeline Overview

```mermaid
flowchart TD
    A[Raw parquet tables] --> B[Polars lazy scan]
    B --> C[Schema and dtype normalization]
    C --> D[Depth-based table aggregation]
    D --> E[Customer-level feature matrix]
    E --> F[Missing-value and cardinality filtering]
    F --> G[LightGBM + CatBoost]
    G --> H[StratifiedGroupKFold]
    H --> I[Voting ensemble]
    I --> J[Default risk score]
```
