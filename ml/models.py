"""One small wrapper for each library, so training and the app treat them the same."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.features import columns

# Truck models shrink the absolute error, so a few extreme prices pull them around less. The same
# change made rail slightly worse on its tuning year, so rail keeps the squared error.
NAMES = {"catboost": "CatBoost", "xgboost": "XGBoost"}
SEED = 7
HALF_LIFE_YEARS = 3
MAX_ROUNDS = 1000  # keeps the rail model file under 50 MB


def recent_weight(kind: str, dates):
    """Truck markets drift, so a price counts half as much for every three years of age.
    ml/compare.py has the scores. Rail has only four years of data and counts them all the same."""
    if kind == "rail":
        return None
    age = (dates.max() - dates).dt.days.to_numpy() / 365.25
    weight = 0.5 ** (age / HALF_LIFE_YEARS)
    return weight / weight.mean()


def shared_settings(kind: str) -> dict:
    truck = kind == "truck"
    return {"Loss": "Absolute error" if truck else "Squared error",
            "Older prices": f"Count half every {HALF_LIFE_YEARS} years" if truck else "Count the same"}


class CatBoostModel:
    suffix = "cbm"

    def __init__(self, kind):
        self.categories, self.numbers = columns(kind)
        self.kind = kind
        self.loss = "MAE" if kind == "truck" else "RMSE"

    def _table(self, x):
        return x[self.categories + self.numbers]

    def fit(self, x, y, x_valid=None, y_valid=None, rounds=MAX_ROUNDS, threads=4, weight=None):
        from catboost import CatBoostRegressor
        self.model = CatBoostRegressor(
            iterations=rounds, learning_rate=0.12, depth=8, l2_leaf_reg=5, loss_function=self.loss,
            cat_features=self.categories, random_seed=SEED, thread_count=threads,
            max_ctr_complexity=1, verbose=False, allow_writing_files=False)
        watch = None if x_valid is None else (self._table(x_valid), y_valid)
        self.model.fit(self._table(x), y, sample_weight=weight, eval_set=watch,
                       early_stopping_rounds=60 if watch else None)
        self.rounds = self.model.tree_count_
        return self

    def predict(self, x) -> np.ndarray:
        return self.model.predict(self._table(x))

    def importance(self):
        return dict(zip(self.categories + self.numbers, self.model.get_feature_importance()))

    def settings(self):
        return {**shared_settings(self.kind), "Trees": int(self.rounds), "Tree depth": 8,
                "Learning rate": 0.12, "L2 penalty": 5}

    def save(self, path: Path):
        self.model.save_model(str(path))

    def load(self, path: Path):
        from catboost import CatBoostRegressor
        self.model = CatBoostRegressor()
        self.model.load_model(str(path))
        return self


class XGBoostModel:
    suffix = "ubj"

    def __init__(self, kind):
        categories, self.numbers = columns(kind)
        # The route repeats origin and destination, and its thousands of values made the
        # saved model 172 MB.
        self.categories = [c for c in categories if c != "lane"]
        self.kind = kind
        self.loss = "reg:absoluteerror" if kind == "truck" else "reg:squarederror"
        # Slow, cautious learning suits the few, noisy truck routes. ml/compare.py has the scores.
        self.options = (dict(learning_rate=0.03, min_child_weight=50, colsample_bytree=0.5)
                        if kind == "truck" else
                        dict(learning_rate=0.08, min_child_weight=10, colsample_bytree=0.8))

    def _table(self, x):
        table = x[self.categories + self.numbers].copy()
        for name in self.categories:
            table[name] = pd.Categorical(table[name], categories=self.levels[name])
        return table

    def fit(self, x, y, x_valid=None, y_valid=None, rounds=MAX_ROUNDS, threads=4, weight=None):
        import xgboost
        self.levels = {c: sorted(x[c].unique()) for c in self.categories}
        watch = x_valid is not None
        self.model = xgboost.XGBRegressor(
            n_estimators=rounds, max_depth=8, subsample=0.8, reg_lambda=5, **self.options,
            tree_method="hist", enable_categorical=True, objective=self.loss, random_state=SEED, n_jobs=threads,
            early_stopping_rounds=60 if watch else None)
        self.model.fit(self._table(x), y, sample_weight=weight, verbose=False,
                       eval_set=[(self._table(x_valid), y_valid)] if watch else None)
        self.rounds = self.model.best_iteration + 1 if watch else rounds
        return self

    def predict(self, x) -> np.ndarray:
        return self.model.predict(self._table(x))

    def importance(self):
        gains = self.model.get_booster().get_score(importance_type="total_gain")
        return {name: 100 * gain / sum(gains.values()) for name, gain in gains.items()}

    def settings(self):
        return {**shared_settings(self.kind), "Trees": int(self.rounds), "Tree depth": 8, "Learning rate": self.options["learning_rate"],
                "L2 penalty": 5, "Smallest leaf": self.options["min_child_weight"], "Rows per tree": "80%",
                "Inputs per tree": f"{self.options['colsample_bytree']:.0%}"}

    def save(self, path: Path):
        self.model.save_model(str(path))
        path.with_suffix(".levels.json").write_text(json.dumps(self.levels))

    def load(self, path: Path):
        import xgboost
        self.model = xgboost.XGBRegressor()
        self.model.load_model(str(path))
        self.levels = json.loads(path.with_suffix(".levels.json").read_text())
        return self


MODELS = {"catboost": CatBoostModel, "xgboost": XGBoostModel}
