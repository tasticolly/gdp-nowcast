"""The models. Three benchmarks and three real candidates.

Every model gets exactly the same feature matrix and the same training
window, so the comparison between them is paired. Missing values are filled
with the mean of the training part only, never of the whole sample.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# numpy 2.x built against Apple's Accelerate BLAS raises spurious floating
# point flags on a plain matmul: `A.T @ A` on well behaved random input warns
# about divide by zero, overflow AND underflow at the same time, while the
# result is finite. The inputs here were checked for non finite values and
# there are none, so the warning carries no information on this machine.
# Filtered narrowly rather than globally, so a real numerical problem
# elsewhere would still surface.
warnings.filterwarnings(
    "ignore", message=".*encountered in matmul", category=RuntimeWarning
)

GDP_LAG = "gdp_lag1"

# Small, economically motivated core for the transparent bridge equation:
# employment, production and consumption, plus the momentum of GDP itself.
BRIDGE_CORE = ["PAYEMS", "INDPRO", "RRSFS", GDP_LAG]

RIDGE_ALPHAS = np.logspace(-1, 4, 30)

# The penalty is chosen by an inner split of the training window that keeps
# the time order. Leave-one-out, which RidgeCV uses by default, would let
# each fold see the quarters immediately around the held out one, and with
# autocorrelated data those are almost the same observation.
RIDGE_CV = TimeSeriesSplit(n_splits=4)


def _prep(with_scaler: bool = True) -> list:
    steps = [("impute", SimpleImputer(strategy="mean"))]
    if with_scaler:
        steps.append(("scale", StandardScaler()))
    return steps


class MeanBenchmark:

    name = "mean"

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self._mu = float(y.mean())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self._mu)


class RandomWalkBenchmark:

    name = "rw"

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self._fallback = float(y.mean())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X[GDP_LAG].fillna(self._fallback).to_numpy()


class AR1Benchmark:
    """Growth on its own first lag. The benchmark to beat."""

    name = "ar1"

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self._model = Pipeline(_prep(with_scaler=False) + [("ols", LinearRegression())])
        self._model.fit(X[[GDP_LAG]], y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._model.predict(X[[GDP_LAG]])


class BridgeOLS:
    """Textbook bridge equation on a handful of indicators.

    Small on purpose, so every coefficient can be read and defended.
    Columns that do not exist yet at an early origin are dropped.
    """

    name = "bridge_ols"

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self._cols = [c for c in BRIDGE_CORE if c in X.columns]
        self._model = Pipeline(_prep(with_scaler=False) + [("ols", LinearRegression())])
        self._model.fit(X[self._cols], y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._model.predict(X[self._cols])


class BridgeRidge:
    """Ridge on the whole panel.

    With roughly thirty columns and a hundred quarters, ordinary least
    squares on everything would overfit badly, and the indicators are
    strongly correlated with each other anyway. The penalty is chosen
    inside the training window only.
    """

    name = "bridge_ridge"

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self._model = Pipeline(
            _prep() + [("ridge", RidgeCV(alphas=RIDGE_ALPHAS, cv=RIDGE_CV))]
        )
        self._model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._model.predict(X)

    @property
    def alpha(self) -> float:
        return float(self._model.named_steps["ridge"].alpha_)


class FactorModel:
    """A cheap version of a dynamic factor model.

    The classical nowcasting answer to a wide correlated panel is to
    summarise it by a few common factors. We extract them with PCA and then
    run an ordinary regression on the factors plus the GDP lag. It is not a
    state-space model but it carries the same intuition much more cheaply.
    """

    name = "factor"

    def __init__(self, n_components: int = 3):
        self.n_components = n_components

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self._cols = [c for c in X.columns if c != GDP_LAG]
        # Keep the training mean of the lag. Computing it inside _design
        # would recompute it on whatever frame is being predicted, which is
        # the test set, and on a single row it is NaN and the prediction
        # blows up.
        self._lag_mean = float(X[GDP_LAG].mean())
        k = min(self.n_components, len(self._cols), max(1, len(X) - 2))
        self._pca = Pipeline(_prep() + [("pca", PCA(n_components=k))])
        factors = self._pca.fit_transform(X[self._cols])
        self._ols = LinearRegression().fit(self._design(factors, X), y)
        return self

    def _design(self, factors: np.ndarray, X: pd.DataFrame) -> np.ndarray:
        lag = X[GDP_LAG].fillna(self._lag_mean).to_numpy().reshape(-1, 1)
        return np.hstack([factors, lag])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        factors = self._pca.transform(X[self._cols])
        return self._ols.predict(self._design(factors, X))


def all_models() -> list:
    return [
        MeanBenchmark(),
        RandomWalkBenchmark(),
        AR1Benchmark(),
        BridgeOLS(),
        BridgeRidge(),
        FactorModel(n_components=3),
    ]

