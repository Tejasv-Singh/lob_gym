# Data

| File | What it is |
|---|---|
| `lob_features.parquet` | 153,542 book updates of 700.HK for 1 September 2025, from Simudyne's Pulse market simulator. Ten levels per side, plus the three signal columns v1 computed. |
| `best_model.zip` | v1 agent after 5,000 training steps |
| `sac_lob_agent.zip` | v1 agent after 100,000 training steps |
| `evaluations.npz` | The v1 evaluation log, with the published score of −638.108 |
| `cache/` | Created by `lob-gym fetch fi2010`, not committed |

The three v1 files are kept so that `lob-gym v1` can reproduce the original result. Version 2
reads only the raw book columns of the parquet file and computes its own signals.

**FI-2010** is by Ntakaris, Magris, Kanniainen, Gabbouj and Iosifidis (2018),
[Benchmark dataset for mid-price forecasting of limit order book data with machine learning
methods](https://arxiv.org/abs/1705.03233), licensed under CC BY 4.0. `lob-gym fetch fi2010`
downloads the copy that ships with the DeepLOB code, checks its SHA-256, undoes the decimal
scaling, and recovers the stock and day of each row.
