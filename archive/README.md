# Archive

These experiments are not part of the main result. They are kept for reference and are **not maintained**: imports and data paths may need small fixes before a notebook runs again. Unless noted, they ran on the original **263-racket dataset** (about 210 rackets at 27″; the data is not included, see `DATA.md`), not the current 1,379-racket one.

| Folder | What was tried | Main outcome |
|---|---|---|
| `uncertainty/` | Prediction intervals: split-conformal Ridge, conformalized quantile regression (CQR), quantile GBM/XGBoost, Gaussian process σ. Averaged over 40 splits. | Split-conformal Ridge hit exactly 90% coverage at width 21.2. Raw quantile regression under-covered (78% at a 90% target). The GP was slightly over-confident (≈ 88%). Untested: CV+/jackknife+, coverage per brand or weight range, CRPS scoring. |
| `gan/` | GANs that generate synthetic rackets: dense, residual and transformer generators/discriminators, with diversity, Sinkhorn and correlation losses. | Diversity loss gave the best match to the real data (Wasserstein distance 5.27 → 0.89). Correlation loss best matched the correlations between features. Combining both was worse than either alone. No test of whether synthetic data improves prediction. See `results.md`. |
| `early_supervised/` | 14-model suite on a single train/val/test split; FLAML AutoML. The previous long version of the main notebook is here too (`supervised_swingweight_prediction_full.ipynb`, run on the larger 1,379-racket data). | Test MAE ≈ 4.1–4.3 on the small dataset. These numbers come from one split that also guided model selection, so they are optimistic. |
| `exploration/` | PCA/KernelPCA on the features; TabTransformer scaffold. | Exploratory only. The TabTransformer was never trained to a result. |
| `legacy/` | First exploratory notebooks and their data helpers. | Superseded. |
