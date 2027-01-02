"""Play probability, quantile models and conformal calibration."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from .config import QUANTILES, TARGET_COVERAGE, TARGETS
from .features import FEATURES

PARAMS = {
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 5.0,
    "verbosity": -1,
    "seed": 7,
    "deterministic": True,
    "force_row_wise": True,
}
ROUNDS = 250
CALIBRATION_DAYS = 45
MIN_CALIBRATION_ROWS = 2000
# Low, medium and high minute players get their own range adjustment.
MINUTE_BINS = [18.0, 28.0]


def minute_group(expected_minutes) -> np.ndarray:
    return np.digitize(np.asarray(expected_minutes, dtype=float), MINUTE_BINS)


def split_calibration(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out the latest game days. Reaches back across the summer when it has to."""
    days = np.sort(panel.game_date.unique())
    n_days = min(CALIBRATION_DAYS, len(days) // 3)
    while True:
        start = days[-n_days]
        calibration = panel[panel.game_date >= start]
        if (calibration.played == 1).sum() >= MIN_CALIBRATION_ROWS or n_days >= len(days) // 3:
            return panel[panel.game_date < start], calibration
        n_days += 5


@dataclass
class ForecastModel:
    boosters: dict = field(default_factory=dict)
    adjust: dict = field(default_factory=dict)  # target -> one range adjustment per minute group
    play_curve: dict = field(default_factory=dict)  # isotonic calibration of play probability
    meta: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, panel: pd.DataFrame, rounds: int = ROUNDS, params: dict | None = None):
        params = PARAMS | (params or {})
        panel = panel[panel.played.notna()]
        train, calibration = split_calibration(panel)
        model = cls()

        def boost(rows, label, extra):
            data = lgb.Dataset(rows[FEATURES], rows[label])
            return lgb.train(params | extra, data, num_boost_round=rounds)

        model.boosters["play"] = boost(train, "played", {"objective": "binary"})
        on_court = train[train.played == 1]
        for target in TARGETS:
            for q in QUANTILES:
                extra = {"objective": "quantile", "alpha": q}
                model.boosters[f"{target}_{q}"] = boost(on_court, target, extra)

        raw = model._raw("play", calibration)
        iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
        iso.fit(raw, calibration.played)
        model.play_curve = {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}
        model._calibrate_ranges(calibration[calibration.played == 1])
        model.meta = {
            "trained_through": str(panel.game_date.max().date()),
            "calibrated_from": str(calibration.game_date.min().date()),
            "training_rows": int(len(train)),
            "calibration_rows": int(len(calibration)),
        }
        return model

    def feature_names(self) -> list[str]:
        return self.boosters["play"].feature_name()

    def _raw(self, name: str, rows: pd.DataFrame) -> np.ndarray:
        """Each booster keeps its own feature list, so an older champion can still be compared."""
        booster = self.boosters[name]
        return booster.predict(rows[booster.feature_name()])

    def _quantiles(self, rows: pd.DataFrame, target: str) -> np.ndarray:
        raw = [self._raw(f"{target}_{q}", rows) for q in QUANTILES]
        return np.clip(np.sort(np.column_stack(raw), axis=1), 0, None)

    def _calibrate_ranges(self, rows: pd.DataFrame) -> None:
        """Conformalized quantile regression, done separately for each minute group."""
        group = minute_group(self._quantiles(rows, "minutes")[:, 1])
        for target in TARGETS:
            q = self._quantiles(rows, target)
            y = rows[target].to_numpy()
            miss = np.maximum(q[:, 0] - y, y - q[:, 2])  # above 0 means outside the range
            self.adjust[target] = []
            for g in range(len(MINUTE_BINS) + 1):
                scores = miss[group == g] if (group == g).sum() >= 100 else miss
                level = min(1.0, np.ceil((len(scores) + 1) * TARGET_COVERAGE) / len(scores))
                self.adjust[target].append(float(np.quantile(scores, level, method="higher")))

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=rows.index)
        raw = self._raw("play", rows)
        out["p_play"] = np.interp(raw, self.play_curve["x"], self.play_curve["y"])
        group = None
        for target in TARGETS:
            q = self._quantiles(rows, target)
            if group is None:  # minutes come first and define the group
                group = minute_group(q[:, 1])
            shift = np.asarray(self.adjust[target])[group]
            out[target] = q[:, 1]
            out[f"{target}_lo"] = np.clip(np.minimum(q[:, 0] - shift, q[:, 1]), 0, None)
            out[f"{target}_hi"] = np.maximum(q[:, 2] + shift, q[:, 1])
        out["minute_group"] = group
        return out

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for name, booster in self.boosters.items():
            booster.save_model(folder / f"{name}.txt")
        state = {"adjust": self.adjust, "play_curve": self.play_curve, "meta": self.meta}
        (folder / "model.json").write_text(json.dumps(state, indent=1) + "\n")

    @classmethod
    def load(cls, folder: Path):
        state = json.loads((folder / "model.json").read_text())
        names = ["play", *[f"{t}_{q}" for t in TARGETS for q in QUANTILES]]
        boosters = {n: lgb.Booster(model_file=folder / f"{n}.txt") for n in names}
        return cls(boosters, state["adjust"], state["play_curve"], state["meta"])
