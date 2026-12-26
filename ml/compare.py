"""Scores several ways to predict truck prices on five past years. Never touches the test dates.

Each year from 2020 to 2024 is predicted by a model that saw only the years before it.
Run: ./python.sh -m ml.compare            (about four minutes; writes models/experiments.json)
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ml.features import columns
from ml.models import MODELS
from ml.train import OUT, SPLITS, load_truck, scores

YEARS = range(2020, 2025)
NEW = ["market_month", "market_half_year"]
# name: (library, loss, copies of each price, trees, inputs left out)
TRIES = {
    "Linear model": ("linear", None, 1, 0, NEW),
    "XGBoost, first version": ("xgboost", "reg:squarederror", 1, 85, NEW),
    "CatBoost, first version": ("catboost", "RMSE", 1, 100, NEW),
    "XGBoost, absolute error": ("xgboost", "reg:absoluteerror", 3, 85, NEW),
    "XGBoost, absolute error and market direction": ("xgboost", "reg:absoluteerror", 3, 147, []),
    "CatBoost, absolute error and market direction": ("catboost", "MAE", 3, 300, []),
}


def linear(x, y, x_new):
    from sklearn.compose import make_column_transformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    words, numbers = columns("truck")
    numbers = [n for n in numbers if n in x]
    prepare = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), words),
        (make_pipeline(SimpleImputer(), StandardScaler()), numbers))
    return make_pipeline(prepare, Ridge(1.0)).fit(x, y).predict(x_new)


def run(name: str) -> list:
    library, loss, copies, trees, left_out = TRIES[name]
    x, rows, simple, _, first = load_truck(SPLITS["truck"][0], copies)
    y = np.log(rows["rpm"].to_numpy()) - simple
    year = rows["date"].dt.year.to_numpy()
    x = x.drop(columns=left_out)
    guesses = []
    for now in YEARS:
        old, pick = year < now, (year == now) & first
        if library == "linear":
            change = linear(x[old], y[old], x[pick])
        else:
            model = MODELS[library]("truck")
            model.loss = loss
            model.numbers = [n for n in model.numbers if n in x]
            change = model.fit(x[old], y[old], rounds=trees, threads=2).predict(x[pick])
        guesses.append((rows["rpm"].to_numpy()[pick], simple[pick], change))
    return guesses


def report(name: str, guesses: list) -> dict:
    years = [scores(real, np.exp(base + change)) for real, base, change in guesses]
    return {"name": name,
            "mean_error": float(np.mean([s["mean_error"] for s in years])),
            "median_error_pct": float(np.mean([s["median_error_pct"] for s in years])),
            "by_year": {str(y): s["mean_error"] for y, s in zip(YEARS, years)}}


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    with ProcessPoolExecutor(4) as pool:
        done = dict(zip(TRIES, pool.map(run, TRIES)))
    some = next(iter(done.values()))
    table = [report("No model", [(real, base, 0) for real, base, _ in some])]
    table += [report(name, g) for name, g in done.items()]
    both = [done[n] for n in list(TRIES)[-2:]]
    table.append(report("Average of the last two", [
        (real, base, (a + b) / 2) for (real, base, a), (_, _, b) in zip(*both)]))
    (OUT / "experiments.json").write_text(json.dumps(table, indent=1))
    for row in table:
        print(f"{row['name']:46} ${row['mean_error']:.4f}  {row['median_error_pct']:.2f}%",
              [round(v, 3) for v in row["by_year"].values()])


if __name__ == "__main__":
    main()
