"""Wikipedia pageviews as an exploratory indicator.

People worried about their job read about layoffs and unemployment
benefits, and Wikimedia publishes those pageview counters for free with
about a day of lag, far ahead of any official statistic.

The data only starts in July 2015. Forty-odd quarters validates nothing,
so this stays exploratory and out of the main model.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

API = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
    "en.wikipedia/all-access/user/{article}/monthly/{start}/{end}"
)
HEADERS = {"User-Agent": "gdp-nowcast/1.0 (https://github.com/tasticolly/gdp-nowcast)"}
CACHE = Path(__file__).resolve().parents[2] / "data_cache"

ARTICLES = [
    "Layoff",
    "Unemployment_benefits",
    "Recession",
    "Bankruptcy",
    "Unemployment",
]


def fetch_article(article: str, use_cache: bool = True,
                  start: str = "20150701", end: str = "20261001") -> pd.Series:
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"wiki_{article}.csv"
    if use_cache and path.exists():
        frame = pd.read_csv(path, parse_dates=["date"]).set_index("date")
        return frame["views"]

    url = API.format(article=article, start=start, end=end)
    for attempt in range(3):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=60)
            resp.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))

    items = resp.json()["items"]
    frame = pd.DataFrame({
        "date": [pd.Timestamp(i["timestamp"][:6] + "01") for i in items],
        "views": [i["views"] for i in items],
    }).set_index("date")
    frame.to_csv(path)
    return frame["views"]


def build_quarterly(articles: list[str] | None = None,
                    use_cache: bool = True) -> pd.DataFrame:
    """Quarterly features from monthly pageviews.

    Cleaning decisions:

    The counters are not seasonally adjusted and the annual pattern is
    strong, so we take a twelve-month log difference. That removes the
    seasonal component without having to estimate it, which we could not do
    reliably on ten years of data anyway.

    The result is then averaged inside the quarter, exactly the same way the
    official monthly indicators are treated, so that the two panels are
    comparable.
    """
    articles = articles or ARTICLES
    this_month = pd.Timestamp.today().normalize().replace(day=1)
    monthly = {}
    for article in articles:
        views = fetch_article(article, use_cache=use_cache)
        # The API happily returns the month in progress. Its count is a
        # fraction of a real month, so its year-on-year change is nonsense.
        views = views[views.index < this_month]
        yoy = np.log(views.astype(float)).diff(12)
        monthly[f"wiki_{article}"] = yoy

    frame = pd.DataFrame(monthly).dropna(how="all")
    frame.index = pd.PeriodIndex(frame.index, freq="M")
    quarterly = frame.groupby(frame.index.asfreq("Q")).mean()
    quarterly.index = pd.PeriodIndex(quarterly.index, freq="Q")
    return quarterly.dropna(how="all")
