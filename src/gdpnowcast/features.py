"""Monthly indicators -> quarterly features under a ragged edge.

One model per nowcast date. At an early date fewer months of the quarter
are published, so the matrix is narrower and some columns are missing
completely.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DIFF, LEVEL, LOGDIFF, Series

# Four moments at which we produce a nowcast for a quarter. They are chosen
# to sit right after the monthly releases, which is when a real desk would
# refresh its estimate.
ORIGINS = {
    1: "end of month 1",
    2: "end of month 2",
    3: "end of month 3 (quarter just closed)",
    4: "quarter end + 25d (just before the BEA advance release)",
}


def quarter_months(q: pd.Period) -> pd.DatetimeIndex:
    return pd.date_range(q.start_time.normalize(), periods=3, freq="MS")


def month_end(month_start: pd.Timestamp) -> pd.Timestamp:
    return month_start + pd.offsets.MonthEnd(0)


def origin_date(q: pd.Period, horizon: int) -> pd.Timestamp:
    """Calendar date at which nowcast `horizon` for quarter `q` is made."""
    months = quarter_months(q)
    if horizon in (1, 2, 3):
        return month_end(months[horizon - 1])
    if horizon == 4:
        return month_end(months[2]) + pd.Timedelta(days=25)
    raise ValueError(f"unknown horizon {horizon}")


def available_months(q: pd.Period, horizon: int, pub_lag_days: int) -> list[pd.Timestamp]:
    """Which months of quarter `q` are already published at this origin."""
    cutoff = origin_date(q, horizon)
    return [
        m for m in quarter_months(q)
        if month_end(m) + pd.Timedelta(days=pub_lag_days) <= cutoff
    ]


def _transform(current: float, previous: float, tcode: int) -> float:
    if tcode == LEVEL:
        return current
    if tcode == DIFF:
        return current - previous
    if tcode == LOGDIFF:
        if current <= 0 or previous <= 0:
            return np.nan
        return np.log(current) - np.log(previous)
    raise ValueError(f"unknown tcode {tcode}")


def _quarter_mean(monthly: pd.Series, months: list[pd.Timestamp],
                  require_all: bool = False) -> float:
    """Average an indicator over the months given.

    `require_all` separates two situations that look identical in the data
    and are not the same thing. A month that the release calendar says is
    not out yet is the ragged edge, and averaging what is left is the whole
    point. A month that the calendar says is out but that is missing from
    the series is a real data gap — the delayed 2025 releases, for example
    — and quietly averaging fewer months there would hide it. In that case
    we return NaN and let the imputer deal with it visibly.
    """
    values = [monthly.get(m, np.nan) for m in months]
    present = [v for v in values if not pd.isna(v)]
    if require_all and len(present) < len(months):
        return np.nan
    return float(np.mean(present)) if present else np.nan


def build_panel(
    monthly: dict[str, pd.Series],
    series_defs: list[Series],
    quarters: pd.PeriodIndex,
    horizon: int,
) -> pd.DataFrame:
    """Feature matrix for one nowcast horizon, one row per quarter.

    For every indicator the columns are produced in two kinds:

    `<id>`       the current quarter, built only from the months that are
                 already published at this origin. This is the actual
                 nowcasting signal and it is noisier the earlier we stand.
    `<id>_lag1`  the previous quarter, always complete. It carries the
                 momentum of the indicator and it is available at every
                 origin, which is what keeps the early models from being
                 empty.
    """
    rows = {}
    for q in quarters:
        prev_months = quarter_months(q - 1)
        prev2_months = quarter_months(q - 2)
        row = {}
        for spec in series_defs:
            monthly_series = monthly[spec.fred_id]
            got = available_months(q, horizon, spec.pub_lag_days)

            # The previous quarter is treated as fully published. That is
            # true for every series configured here, but only by four days:
            # the tightest origin is the end of month 1, which gives the
            # previous quarter's last month about 30 days, and the longest
            # lag in use is 26. Assert it rather than rely on luck, so that
            # adding a slower series (trade balance, JOLTS) fails loudly
            # instead of leaking unpublished data into every model.
            cutoff = origin_date(q, horizon)
            last_prev = month_end(prev_months[-1]) + pd.Timedelta(days=spec.pub_lag_days)
            if last_prev > cutoff:
                raise ValueError(
                    f"{spec.fred_id}: publication lag {spec.pub_lag_days}d is too "
                    f"long for the previous quarter to be complete at horizon "
                    f"{horizon}; it cannot be used as a _lag1 feature"
                )
            prev_mean = _quarter_mean(monthly_series, prev_months)
            prev2_mean = _quarter_mean(monthly_series, prev2_months)

            if got:
                cur_mean = _quarter_mean(monthly_series, got, require_all=True)
                row[spec.fred_id] = _transform(cur_mean, prev_mean, spec.tcode)
            else:
                row[spec.fred_id] = np.nan

            row[f"{spec.fred_id}_lag1"] = _transform(prev_mean, prev2_mean, spec.tcode)
        rows[q] = row

    panel = pd.DataFrame.from_dict(rows, orient="index")
    panel.index = pd.PeriodIndex(panel.index, freq="Q")
    return panel.sort_index()


def drop_empty_columns(panel: pd.DataFrame) -> pd.DataFrame:
    """Drop columns with no observations at all at this horizon."""
    # Only the fully empty ones. A 90% coverage threshold also dropped the
    # Empire State survey, which starts in 2001 against a 1992 panel but is
    # complete over the whole evaluation window. A short missing head is the
    # imputer's job, and it is fitted on the training window only.
    return panel.loc[:, panel.notna().any()]


