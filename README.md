# Sparse regression for polymer properties

[Challenge](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025)

## Method

Hold out 20% of distinct SMILES strings. Fit one Ridge model per property using only observed labels. Compare case-sensitive character fragments of lengths 1–3 and 2–6. Only train.csv supplies training rows.

## Results

The longer fragments with alpha 0.1 averaged 0.4389 times the median baseline MAE across five properties. Choose the smallest validation MAE separately for each target. This local ratio differs from the competition metric. Equivalent structures can have different strings.

[Results table](scores.csv)

Для каждого свойства выбран свой вариант регрессии. Оценка зависит от разбиения.

Git author and committer dates were reconstructed retrospectively to reflect a 2025 study schedule.
