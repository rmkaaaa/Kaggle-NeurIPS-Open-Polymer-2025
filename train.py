import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path("data")
SEED = 42


def read(name):
    return pd.read_csv(DATA / f"{name}.csv")


def unique(ids):
    if ids.empty or ids.isna().any() or not ids.is_unique:
        raise ValueError("Expected unique nonempty keys")


def finite(values):
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite result")
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error

TARGETS = ["Tg", "FFV", "Tc", "Density", "Rg"]


def structures(name):
    x = read(name)
    unique(x.id)
    if x.SMILES.isna().any():
        raise ValueError("Missing structure")
    return x


def split(x):
    splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
    a, b = next(splitter.split(x, groups=x.SMILES))
    return x.iloc[a], x.iloc[b]


def observed(x, target):
    return x.loc[x[target].notna(), ["SMILES", target]]


def fragments(bounds):
    return TfidfVectorizer(analyzer="char", lowercase=False, ngram_range=bounds,
                           min_df=2, sublinear_tf=True)


def model(bounds, alpha):
    return make_pipeline(fragments(bounds), Ridge(alpha=alpha, solver="lsqr"))


def baseline(train, valid, target):
    return np.full(len(valid), train[target].median())

OPTIONS = {"short": ((1, 3), 1.), "long": ((2, 6), 1.), "light": ((2, 6), .1)}


def predict(train, other, target, name):
    if name == "median":
        return baseline(train, other, target)
    reg = model(*OPTIONS[name])
    reg.fit(train.SMILES, train[target])
    return reg.predict(other.SMILES)


def errors(train, valid, target):
    a, b = observed(train, target), observed(valid, target)
    return {name: mean_absolute_error(b[target], predict(a, b, target, name))
            for name in ["median", *OPTIONS]}


def evaluate(train, valid):
    return pd.DataFrame({t: errors(train, valid, t) for t in TARGETS})


def relative(scores):
    return scores.div(scores.loc["median"]).mean(axis=1)


def forecast(x, test, scores):
    result = test[["id"]].copy()
    for t in TARGETS:
        result[t] = predict(observed(x, t), test, t, scores[t].idxmin())
    return result


def export(result):
    sample = read("sample_submission")
    if not result.id.equals(sample.id) or list(result) != list(sample):
        raise ValueError("Unexpected sample layout")
    finite(result[TARGETS].values)
    result.to_csv("submission.csv", index=False)


def coverage(x):
    return x[TARGETS].count().rename("observed")


def main():
    x, test = structures("train"), structures("test")
    coverage(x).to_csv("coverage.csv")
    scores = evaluate(*split(x))
    scores.assign(relative_mae=relative(scores)).to_csv("scores.csv")
    export(forecast(x, test, scores))


if __name__ == "__main__":
    main()
