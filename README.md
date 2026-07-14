# Everesteer Hackathon — Top 5 Models

Public release of the five best local holdout models from the Everesteer Himalayas hackathon, ranked by **corr_sharpe** (mean/std of per-exped Spearman correlation vs `target_everest_20`).

## Models

| Rank | Name | corr_mean | corr_sharpe | hit_rate | Artifact |
|------|------|-----------|-------------|----------|----------|
| 1 | lgbm_target_makalu_60 | 0.14843 | 0.9591 | 0.820 | `models/lgbm_target_makalu_60.pkl` |
| 2 | catboost_target_makalu_60 | 0.15565 | 0.9289 | 0.845 | `models/catboost_target_makalu_60.pkl` |
| 3 | lgbm_tuned_target_makalu_60 | 0.12850 | 0.9083 | 0.830 | `models/lgbm_tuned_target_makalu_60.pkl` |
| 4 | xgb_target_makalu_60 | 0.13803 | 0.9003 | 0.790 | `models/xgb_target_makalu_60.pkl` |
| 5 | lgbm_target_everest_60 | 0.15385 | 0.8715 | 0.840 | `models/lgbm_target_everest_60.pkl` |

Scores are on the **200-exped embargoed holdout** (last 200 expeds of train, with a 20-exped gap before them). See `manifest.json` for machine-readable metadata.

## Usage

Each file is a pickled `hackkit.models.TrainedModel` (or blend wrapper) from the hackathon toolkit. Load and predict on a validation split with compatible feature columns:

```python
import pickle
import pandas as pd

with open("models/lgbm_target_makalu_60.pkl", "rb") as f:
    model = pickle.load(f)

# df: validation split with feature_* columns (int8 bins 0..4, -1 -> NaN)
preds = model.predict(df)
```

For Everesteer platform uploads, attach the pickle via `scripts/make_submission.py` in the main hackathon repo.

## Author

[Gyurmatag](https://github.com/Gyurmatag) — Everesteer hackathon participant.
