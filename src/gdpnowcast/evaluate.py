"""Out of sample evaluation, and the statistics that say whether a
difference in accuracy is real or is just noise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def expanding_window(
    X: pd.DataFrame,
    y: pd.Series,
    models: list,
    oos_start: pd.Period,
    min_train: int = 32,
) -> pd.DataFrame:
    """Recursive pseudo out-of-sample forecasts.

    For every quarter t in the evaluation sample the model is refitted on
    everything strictly before t and then asked about t. Nothing from t or
    later ever touches the estimation, and the window grows as a real
    forecaster's history would grow.
    """
    index = y.index
    targets = [q for q in index if q >= oos_start]
    out = {}

    for q in targets:
        train_idx = index[index < q]
        if len(train_idx) < min_train:
            continue
        X_train, y_train = X.loc[train_idx], y.loc[train_idx]
        X_test = X.loc[[q]]

        row = {"actual": float(y.loc[q])}
        for model in models:
            fitted = model.fit(X_train, y_train)
            row[model.name] = float(fitted.predict(X_test)[0])
        out[q] = row

    frame = pd.DataFrame.from_dict(out, orient="index")
    frame.index = pd.PeriodIndex(frame.index, freq="Q")
    return frame.sort_index()


def errors(forecasts: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in forecasts.columns if c != "actual"]
    return forecasts[cols].sub(forecasts["actual"], axis=0)


def metrics(forecasts: pd.DataFrame, benchmark: str = "ar1") -> pd.DataFrame:
    err = errors(forecasts)
    table = pd.DataFrame({
        "RMSE": np.sqrt((err ** 2).mean()),
        "MAE": err.abs().mean(),
        "bias": err.mean(),
    })
    table["rel_RMSE"] = table["RMSE"] / table.loc[benchmark, "RMSE"]
    return table.sort_values("RMSE")


def _newey_west_lrv(d: np.ndarray, nw_lags: int) -> float:
    dev = d - d.mean()
    lrv = float((dev ** 2).mean())
    for lag in range(1, nw_lags + 1):
        cov = float((dev[lag:] * dev[:-lag]).mean())
        lrv += 2.0 * (1.0 - lag / (nw_lags + 1.0)) * cov
    return lrv


def diebold_mariano(
    e_model: np.ndarray,
    e_bench: np.ndarray,
    nw_lags: int | None = None,
    horizon: int = 1,
):
    """Diebold-Mariano test of equal squared forecast error.

    The loss differential is autocorrelated, so its variance is estimated
    with a Newey-West correction, and the small-sample correction of
    Harvey, Leybourne and Newbold is applied on top, which matters at the
    sample sizes we have here.

    One caveat that the numbers alone do not show. AR(1) is *nested* inside
    the bridge models: they contain the GDP lag and the indicators on top of
    it. Under the null that the extra indicators are useless, the two
    forecasts converge to each other, the loss differential degenerates, and
    the DM statistic no longer has its standard normal distribution. It is
    known to under reject in that situation, so the p values reported here
    are conservative: they understate the evidence in favour of the bridge.
    `clark_west` below is the test designed for the nested case, and we
    report both.

    Returns (statistic, two-sided p value). A negative statistic means the
    first model has the smaller error.
    """
    d = np.asarray(e_model) ** 2 - np.asarray(e_bench) ** 2
    n = len(d)
    if n < 8:
        return np.nan, np.nan
    if nw_lags is None:
        # For a one step ahead forecast the loss differential is serially
        # uncorrelated under the null, so the correct truncation is h - 1 = 0.
        # Every horizon here forecasts the current quarter, so h = 1 for all
        # of them; only the information set changes. Using n^(1/3) lags here
        # would implicitly assume h = 5 and contradict the small-sample
        # correction below, which is written for h.
        nw_lags = horizon - 1

    lrv = _newey_west_lrv(d, nw_lags)
    if lrv <= 0:
        return np.nan, np.nan

    stat = d.mean() / np.sqrt(lrv / n)
    h = horizon
    stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2.0 * (1.0 - stats.t.cdf(abs(stat), df=n - 1))
    return float(stat), float(p)


def diebold_mariano_onesided(e_model: np.ndarray, e_bench: np.ndarray, **kwargs):
    """DM against the directional alternative "the model beats the benchmark".

    The economic hypothesis is one-sided: we are asking whether adding the
    indicators helps, not whether it changes anything. Reporting a two-sided
    p value against a one-sided claim throws away half the test.
    """
    stat, _ = diebold_mariano(e_model, e_bench, **kwargs)
    if stat != stat:
        return np.nan, np.nan
    n = len(e_model)
    return float(stat), float(stats.t.cdf(stat, df=n - 1))


def clark_west(e_restricted: np.ndarray, e_unrestricted: np.ndarray,
               f_restricted: np.ndarray, f_unrestricted: np.ndarray,
               nw_lags: int | None = None):
    """Clark-West test for two nested forecasting models.

    The problem it fixes: when the larger model nests the smaller one, the
    larger model has to estimate parameters that are zero under the null.
    That estimation noise inflates its squared error, so a plain comparison
    is biased against it even when the null is true. Clark-West subtract
    exactly that noise term, `(f_restricted - f_unrestricted) ** 2`, before
    comparing.

    The test is one-sided: the alternative is that the unrestricted model is
    genuinely better. A positive statistic favours the larger model.
    """
    e_r = np.asarray(e_restricted, dtype=float)
    e_u = np.asarray(e_unrestricted, dtype=float)
    adj = (np.asarray(f_restricted, dtype=float)
           - np.asarray(f_unrestricted, dtype=float)) ** 2
    f = e_r ** 2 - (e_u ** 2 - adj)

    n = len(f)
    if n < 8:
        return np.nan, np.nan
    if nw_lags is None:
        nw_lags = max(1, int(np.floor(n ** (1 / 3))))

    lrv = _newey_west_lrv(f, nw_lags)
    if lrv <= 0:
        return np.nan, np.nan

    stat = f.mean() / np.sqrt(lrv / n)
    p = 1.0 - stats.norm.cdf(stat)
    return float(stat), float(p)


def block_bootstrap_rmse_ratio(
    e_model: np.ndarray,
    e_bench: np.ndarray,
    n_boot: int = 5000,
    block: int = 4,
    seed: int = 20260920,
):
    """Confidence interval for the ratio of two RMSE values.

    The two error series are resampled *together*, in blocks, so that the
    pairing between the models is preserved and the autocorrelation inside
    the errors is not destroyed. This is the same paired logic as using
    common random numbers when benchmarking two programs against each other.
    """
    rng = np.random.default_rng(seed)
    e_model = np.asarray(e_model)
    e_bench = np.asarray(e_bench)
    n = len(e_model)
    n_blocks = int(np.ceil(n / block))

    ratios = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        num = np.sqrt((e_model[idx] ** 2).mean())
        den = np.sqrt((e_bench[idx] ** 2).mean())
        ratios[b] = num / den if den > 0 else np.nan

    ratios = ratios[~np.isnan(ratios)]
    point = np.sqrt((e_model ** 2).mean()) / np.sqrt((e_bench ** 2).mean())
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def stationarity_report(series: pd.Series, label: str) -> dict:
    """ADF and KPSS on one series.

    The two tests have opposite null hypotheses, so they are used together.
    ADF asks whether there is a unit root, KPSS asks whether the series is
    stationary, so agreeing tests say more than either one alone.
    """
    from statsmodels.tsa.stattools import adfuller, kpss

    clean = series.dropna().astype(float)
    adf_stat, adf_p = adfuller(clean, autolag="AIC")[:2]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kpss_stat, kpss_p = kpss(clean, regression="c", nlags="auto")[:2]

    return {
        "series": label,
        "ADF stat": round(float(adf_stat), 3),
        "ADF p": round(float(adf_p), 4),
        "ADF says": "stationary" if adf_p < 0.05 else "unit root",
        "KPSS stat": round(float(kpss_stat), 3),
        "KPSS p": round(float(kpss_p), 4),
        "KPSS says": "non stationary" if kpss_p < 0.05 else "stationary",
    }
