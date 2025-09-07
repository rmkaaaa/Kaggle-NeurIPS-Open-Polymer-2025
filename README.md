# Sparse regression for polymer properties

[Challenge](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025)

## Method

Hold out 20% of distinct SMILES strings. Fit one Ridge model per property using only observed labels. Compare case-sensitive character fragments of lengths 1–3 and 2–6. Only train.csv supplies training rows.

Git author and committer dates were reconstructed retrospectively to reflect a 2025 study schedule.
