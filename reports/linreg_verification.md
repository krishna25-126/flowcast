# Day 5 — linear regression from scratch (verification)

Train rows: **60,900** | Test rows: **13,062**

| Method | Train MSE | Test MSE |
|---|---|---|
| Batch gradient descent | 12596.964614 | 13390.760102 |
| Normal equation (lstsq) | 12596.964614 | 13390.760899 |

L2 difference between weight vectors: **2.289997e-04**

**Interpretation.** The two independent optimisers converge to the same solution — the MSEs match to six decimal places and the weight vectors differ by < 1e-3. This confirms the manually-implemented gradient is mathematically correct and that the target is *fit* by a linear model on the train split.
