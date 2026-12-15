# Nowcasting US real GDP

This project estimates quarterly US real GDP growth before the BEA's first
release. It uses monthly and weekly indicators from FRED to measure how much
forecast accuracy improves as new data become available over the quarter.

The summary note is in [`report/report.pdf`](report/report.pdf).

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_analysis.py           # downloads data on first run, reuses local cache after that
python run_analysis.py --refresh # fetches fresh data from the original sources
```

No API key is needed. All FRED data comes through the public CSV endpoint
`fred.stlouisfed.org/graph/fredgraph.csv`, and the alternative data comes from
the Wikimedia pageviews REST API. Downloads are stored locally in `data_cache/`.
See the [FRED data terms](https://fred.stlouisfed.org/legal/) and the source
notes on each series page for attribution and reuse information.

Evaluation runs from 2000Q3 (the expanding window needs 32 training quarters
first) to 2026Q2 — 104 quarters, 100 once the COVID quarters are removed.

One run takes about two minutes, most of it the bootstrap. It writes every
figure in `figures/` and every table in `output/`, which are the same numbers
quoted in the note.

`notebook.ipynb` walks through the same analysis in narrative form and imports
the same modules, so the two cannot drift apart. It needs `jupyterlab`, which
is in `requirements.txt`.

## What is where

```
src/gdpnowcast/
    config.py     series list, publication lags, transform codes, sample dates
    data.py       FRED download and caching, daily/weekly -> monthly
    features.py   the ragged edge: what is published when, quarterly aggregation
    models.py     three benchmarks and three candidate models
    evaluate.py   expanding window, Diebold-Mariano, block bootstrap, ADF/KPSS
    altdata.py    Wikipedia pageviews
run_analysis.py   runs all of it end to end
```

`config.py` holds every judgement call: the publication lag of each series,
whether it is seasonally adjusted at the source, and how it is transformed to
stationarity.

## Design notes

**Four models, not one.** A nowcast depends on when you make it. `features.py`
computes, for each quarter and each of four nowcast dates, which months of that
quarter had already been published, using the release lag of each agency. A
model is then trained separately for each date on features built that way. The
resulting RMSE curve (`figures/fig2_rmse_by_horizon.png`) is the main result.

**The target is growth.** `GDPC1` has a unit root, so a regression in levels
on other trending series is spurious. `run_analysis.py` demonstrates this
directly: R² of 0.77 in levels with a Durbin-Watson of 0.028 and residuals that
are themselves non-stationary. The target is `400 · Δlog(GDPC1)`.

**Benchmarks.** Three of the six models are
benchmarks (historical mean, random walk, AR(1)). Relative RMSE is reported
against AR(1) with a paired moving block bootstrap interval, plus two tests.
Diebold-Mariano is the obvious one and it is also the wrong one here: AR(1) is
nested inside every candidate, so DM under-rejects. Clark-West is the test for
the nested case and it is the one to read (p = 0.005 to 0.012 from month 2
onward). Both are in `output/t3_significance.csv`.

## Known limitations

The evaluation is pseudo real time, not real time. The publication *calendar*
is simulated but the data *vintages* are not: training uses today's revised
values. Fixing this needs ALFRED and an API key, and would make the repository
harder to rerun. The direction of the bias is known and stated in the note.

Details of the other limitations are in section 6 of the note.
