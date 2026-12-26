"""Scores several ways to predict prices on past years. Never touches the test dates.

Truck: each year from 2020 to 2024 is predicted by a model that saw only the years before it.
Rail: 2023 is predicted from 2021 and 2022.
Run: ./python.sh -m ml.compare truck      (or rail; writes models/experiments_*.json)
LightGBM is not needed by the app. To include it here: .venv/bin/pip install lightgbm
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ml.download import RAIL_DAYS
from ml.features import columns
from ml.models import MODELS, SEED, recent_weight
from ml.train import OUT, SPLITS, load_rail, load_truck, scores

YEARS = range(2020, 2025)
MARKET = ["market_month", "market_half_year"]
USUAL = ["lane_usual_change", "origin_usual_change", "market_usual_change"]
FAST = dict(learning_rate=0.08, min_child_weight=10, colsample_bytree=0.8)
# (group, name): (library, loss, copies of each price, trees, inputs left out)
# "model" compares kinds of model on the same inputs. "step" shows how the chosen one improved: "XGBoost" adds more
# weight on recent years to the last truck step, and all eight days to the last rail one.
TRUCK = {
    ("model", "Linear"): ("linear", None, 1, 0, []),
    ("model", "Neural network"): ("network", None, 3, 0, []),
    ("model", "Extra trees"): ("trees", None, 3, 0, []),
    ("model", "LightGBM"): ("lightgbm", None, 3, 300, []),
    ("model", "CatBoost"): ("catboost", "MAE", 3, 300, []),
    ("step", "First version"): ("fast", "reg:squarederror", 1, 85, MARKET + USUAL),
    ("step", "Learn from absolute errors"): ("fast", "reg:absoluteerror", 3, 85, MARKET + USUAL),
    ("step", "Add market direction"): ("fast", "reg:absoluteerror", 3, 147, USUAL),
    ("step", "Add usual change by season"): ("fast", "reg:absoluteerror", 3, 147, []),
    ("step", "Learn more slowly"): ("xgboost", "reg:absoluteerror", 3, 400, []),
    ("model", "XGBoost"): ("xgboost", "reg:absoluteerror", 3, 400, []),
}
RAIL = {
    ("model", "Linear"): ("linear", RAIL_DAYS),
    ("model", "Neural network"): ("network", RAIL_DAYS),
    ("model", "Extra trees"): ("trees", RAIL_DAYS),
    ("model", "LightGBM"): ("lightgbm", RAIL_DAYS),
    ("model", "CatBoost"): ("catboost", RAIL_DAYS),
    ("step", "2 days a month"): ("xgboost", (10, 24)),
    ("step", "4 days a month"): ("xgboost", (3, 10, 17, 24)),
    ("model", "XGBoost"): ("xgboost", RAIL_DAYS),
}
THREADS = 4


def numbers_only(kind, x, y, x_new):
    """Turns each word into its average result in the training rows, for models that need numbers."""
    words, numbers = columns(kind)
    x, x_new = x[words + numbers].copy(), x_new[words + numbers].copy()
    y = pd.Series(np.asarray(y), index=x.index)
    for name in words:
        groups = y.groupby(x[name].to_numpy())
        average = (groups.sum() + 200 * y.mean()) / (groups.size() + 200)
        x[name], x_new[name] = x[name].map(average), x_new[name].map(average).fillna(y.mean())
    return x.astype(float).fillna(0), x_new.astype(float).fillna(0)


def linear(kind, x, y, x_new, weight):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    x, x_new = numbers_only(kind, x, y, x_new)
    return make_pipeline(StandardScaler(), Ridge(1.0)).fit(x, y, ridge__sample_weight=weight).predict(x_new)


def network(kind, x, y, x_new, _weight):
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    x, x_new = numbers_only(kind, x, y, x_new)
    scale, middle = StandardScaler().fit(x), np.median(y)
    x, x_new = (np.clip(scale.transform(t), -5, 5) for t in (x, x_new))
    return middle + np.mean([
        MLPRegressor((64, 32), alpha=0.01, batch_size=1024, max_iter=8, random_state=seed)
        .fit(x, np.clip(y - middle, -2, 2)).predict(x_new) for seed in range(2)], axis=0)


def trees(kind, x, y, x_new, weight):
    from sklearn.ensemble import ExtraTreesRegressor
    x, x_new = numbers_only(kind, x, y, x_new)
    return ExtraTreesRegressor(100, min_samples_leaf=20 if kind == "truck" else 3, max_features=0.5,
                               bootstrap=True, max_samples=0.3, n_jobs=THREADS,
                               random_state=SEED).fit(x, y, sample_weight=weight).predict(x_new)


def lightgbm(kind, x, y, x_new, weight):
    from lightgbm import LGBMRegressor
    words, numbers = columns(kind)
    x, x_new = x[words + numbers].copy(), x_new[words + numbers].copy()
    for name in words:
        x[name] = x[name].astype("category")
        x_new[name] = x_new[name].astype(x[name].dtype)
    options = (dict(n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=100, objective="l1",
                    colsample_bytree=0.7) if kind == "truck" else
               dict(n_estimators=1000, learning_rate=0.06, num_leaves=127, min_child_samples=40,
                    colsample_bytree=0.6))
    return LGBMRegressor(**options, subsample=0.8, subsample_freq=1, reg_lambda=5, cat_smooth=50, n_jobs=THREADS,
                         random_state=SEED, verbose=-1).fit(x, y, sample_weight=weight).predict(x_new)


OTHERS = {"linear": linear, "network": network, "trees": trees, "lightgbm": lightgbm}


def run_truck(key: tuple) -> list:
    library, loss, copies, rounds, left_out = TRUCK[key]
    x, rows, simple, _, first = load_truck(SPLITS["truck"][0], copies)
    y = np.log(rows["rpm"].to_numpy()) - simple
    year = rows["date"].dt.year.to_numpy()
    guesses = []
    for now in YEARS:
        old, pick = year < now, (year == now) & first
        weight = recent_weight("truck", rows["date"][old]) if key[0] == "model" else None
        if library in OTHERS:
            change = OTHERS[library]("truck", x[old], y[old], x[pick], weight)
        else:
            model = MODELS["xgboost" if library == "fast" else library]("truck")
            model.loss = loss
            if library == "fast":
                model.options = FAST
            model.numbers = [n for n in model.numbers if n not in left_out]
            change = model.fit(x[old], y[old], rounds=rounds, threads=THREADS, weight=weight).predict(x[pick])
        guesses.append((rows["rpm"].to_numpy()[pick], simple[pick], change))
    return guesses


def run_rail(key: tuple) -> list:
    library, days = RAIL[key]
    learn_until, tune_until = SPLITS["rail"]
    x, rows, simple, _, scored = load_rail(learn_until)
    real, date = rows["rpm"].to_numpy(), rows["date"]
    old = ((date < learn_until) & date.dt.day.isin(days)).to_numpy()
    tune = ((date >= learn_until) & (date < tune_until)).to_numpy() & scored
    y = np.log(real)
    if library in OTHERS:
        guess = OTHERS[library]("rail", x[old], y[old], x[tune], None)
    else:
        guess = MODELS[library]("rail").fit(x[old], y[old], x[tune], y[tune], threads=THREADS).predict(x[tune])
    return [(real[tune], simple[tune], guess - simple[tune])]


def report(key: tuple, guesses: list) -> dict:
    parts = [scores(real, np.exp(base + change)) for real, base, change in guesses]
    return {"group": key[0], "name": key[1], "mean_error": float(np.mean([s["mean_error"] for s in parts])),
            "median_error_pct": float(np.mean([s["median_error_pct"] for s in parts]))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["truck", "rail"])
    kind = parser.parse_args().kind
    keys, run = (list(TRUCK), run_truck) if kind == "truck" else (list(RAIL), run_rail)
    try:
        import lightgbm as _  # noqa: F401
    except (ImportError, OSError):
        print("LightGBM is not installed, so it is left out.")
        keys.remove(("model", "LightGBM"))
    table, kept = [], {}
    with ProcessPoolExecutor(2) as pool:
        for key, guesses in zip(keys, pool.map(run, keys)):
            if not table:
                table.append(report(("model", "No model"), [(real, base, 0) for real, base, _ in guesses]))
            table.append(report(key, guesses))
            kept[key[1]] = guesses
            print(f"{key[0]:6}{key[1]:30} ${table[-1]['mean_error']:.4f}  {table[-1]['median_error_pct']:.2f}%",
                  flush=True)
    # The M5 competition paper found that averaging models helps. It is checked here on our data.
    both = [(real, base, (one + two) / 2) for (real, base, one), (_, _, two)
            in zip(kept["XGBoost"], kept["CatBoost"])]
    table.append(report(("paper", "XGBoost and CatBoost averaged"), both))
    (OUT / f"experiments_{kind}.json").write_text(json.dumps(table, indent=1))
    print(table[0], table[-1])


if __name__ == "__main__":
    main()
