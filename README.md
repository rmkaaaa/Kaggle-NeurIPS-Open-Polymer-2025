# Sparse regression for polymer properties

[Challenge](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025)

## Method

Hold out 20% of distinct SMILES strings. Fit one Ridge model per property using only observed labels. Compare case-sensitive character fragments of lengths 1–3 and 2–6. Only train.csv supplies training rows.

## Results

The longer fragments with alpha 0.1 averaged 0.4389 times the median baseline MAE across five properties. Choose the smallest validation MAE separately for each target. This local ratio differs from the competition metric. Equivalent structures can have different strings.

[Results table](scores.csv)

Для каждого свойства выбран свой вариант регрессии. Оценка зависит от разбиения.

## Reproduce

Place the CSV files listed in inputs.sha256 under `data/`. From the repository root, use Python 3.12 in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
shasum -a 256 -c inputs.sha256
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python train.py
python -m unittest
```

The local submission.csv stays outside Git. No leaderboard submission is included.

Git author and committer dates were reconstructed retrospectively to reflect a 2025 study schedule.
