---
title: "Nowcasting US Real GDP"
subtitle: "An evaluation with simulated publication lags"
author: "Nikolai Krekhov · 20 September 2026 · code: [github.com/tasticolly/gdp-nowcast](https://github.com/tasticolly/gdp-nowcast)"
documentclass: extarticle
fontsize: 9pt
geometry: "a4paper, margin=1.65cm"
colorlinks: true
header-includes:
  - \usepackage{setspace}
  - \setstretch{0.90}
  - \usepackage{caption}
  - \captionsetup{font=small,skip=3pt}
  - \usepackage{titlesec}
  - \titlespacing*{\section}{0pt}{5pt}{2pt}
---

## 1. Question and approach

`GDPC1` is published about thirty days after the end of quarter which it measures,
and then revised for years. My question is how well it can be estimated before that release using faster
indicators. The second half matters more for the design: how much the estimate
improves when the months of the quarter arrive one by one.

So a nowcast is not one model. It is a family of models, one for each date on
which you make it, because at an earlier date you simply know less. I
build four of them: end of month 1, of month 2, of month 3 of the target
quarter, and 25 days after the quarter closes, just before the BEA advance
estimate. Each one is trained on the features constructed exactly as they looked on
that date. The model itself is a bridge equation, which means monthly indicators
aggregated to the quarter and GDP growth regressed on them. I preferred it to
MIDAS or to a state space model because every coefficient can be read and
defended.

## 2. Level or difference

I model the quarterly log difference, annualised: `400·Δlog(GDPC1)`. The level
can always be restored by cumulation, so nothing is lost.

On the log level, ADF does not reject a unit root (p = 0.51) and KPSS rejects
stationarity (p $\leq$ 0.01). These two tests have opposite null hypotheses, so their agreement says more
than each of them alone. After differencing they agree the other way
(ADF p < 0.001, KPSS p $\geq$ 0.10). Both are statsmodels table bounds, not
interpolated values. The tests include COVID quarters. If we remove them, the growth series is
still stationary (ADF p < 0.001, KPSS p $\geq$ 0.10), so the verdict
does not rest on two outliers. Figure 1 shows it visually: the ACF of the level
decays almost linearly and is still high at lag 24; for growth it is gone after
two or three lags.

The consequence is spurious regression. If I regress log GDP on log of industrial
production, both in levels, I get R² = 0.77 and t = 21. It looks excellent,
until you notice that Durbin-Watson statistic is 0.028 and that residuals
themselves have a unit root (ADF p = 0.74). The two series are not
cointegrated, they only trend together. In the first differences R² is almost
the same, 0.75, but now Durbin-Watson is 1.97 and the fit is real one.

There is one more choice inside the differenced form. Year on year growth is
equal to `g_t + g_{t−1} + g_{t−2} + g_{t−3}`, and three of these four terms are
already published at the moment of the nowcast. So the model which targets YoY would show much better R², without being better
at the part which is really unknown. Because of this I use quarter on quarter.

![Level against difference. The level has a unit root and an ACF that barely decays; the growth rate has neither.](../figures/fig1_levels_vs_differences.png){width=68%}

## 3. Data and the ragged edge

Sixteen FRED series. **Hard data** is accurate but slow: payrolls, industrial
production, real retail sales, housing starts and permits, durable goods orders,
vehicle sales, manufacturing hours, unemployment rate, weekly claims. **Soft
data** comes first: Michigan sentiment, Empire State and Philadelphia Fed
surveys. **Financial data** has no lag in general: the 10y–3m term spread, the Baa
credit spread, the Chicago Fed NFCI.

Now about transformations. Everything is taken seasonally adjusted where such
version exists, because the target is adjusted, and mixing of the two would
push an annual cycle into residuals. Retail sales are the real `RRSFS` and not nominal
`RSAFS`. Michigan sentiment is differenced because its level has a unit root
(ADF p = 0.60), **not** because it is NSA: on month dummies the level shows no
seasonality (p = 0.998) while the difference does (p = 0.009), so the differencing would be
a wrong instrument against seasonality anyway. The two regional surveys
stay in levels, being already stationary (ADF p = 0.0001 and 0.0010). The level
sample starts 1992Q1, so growth starts 1992Q2.

Each series carries one publication lag taken from its agency release calendar,
from −10 days for the regional surveys (published before their reference month
even ends) to 26 days for durable goods orders. The month of the target quarter counts as available only if its reference
period ended not less than this number of days before the nowcast date. After
that available months are averaged. These are
**partial-quarter features, not estimates of the quarterly average**. Seasonal
adjustment does not make January and March interchangeable, so a two-month mean
is a biased proxy for a three-month one. But the availability is constant inside one
horizon, because binding gaps are from 28 to 31 days and the longest lag is 26.
So the distortion is constant too, and the fitted coefficient absorbs it. This
is a real reason why I need separate model for each horizon. Every indicator also
enters with its previous quarter, which is always complete. The code checks it with
assertion, so a slower series would fail loudly instead of leaking.

Six models, identical features and training windows. Benchmarks: historical
mean, random walk on the growth rate, AR(1). Candidates: a small OLS bridge on
payrolls, production, retail sales and the GDP lag; ridge on the full panel,
penalty chosen by a time-ordered inner split (not leave-one-out, which on
autocorrelated data lets each fold see its neighbours); a PCA factor model.
Validation is an expanding window, with refitting on everything strictly before
each quarter. K-fold is not usable here, because autocorrelation makes
neighbouring quarters almost duplicates, and random split would train on the
future.

## 4. Results

![RMSE falls monotonically as the months of the quarter arrive. This is the main result.](../figures/fig2_rmse_by_horizon.png){width=70%}

: Out of sample, 2000Q3–2026Q2, four COVID quarters removed (100 quarters). The evaluation starts in 2000Q3, not 2000Q1, because the expanding window needs 32 training quarters first. Relative RMSE against AR(1); CI from a paired moving block bootstrap (block 4 = one year). DM one-sided; CW = Clark-West, the nested-model test. The y-axis in Figure 2 does not start at zero: the total fall is 26% of the AR(1) RMSE.

| Horizon | Model | RMSE | MAE | bias | rel. RMSE | 95% CI | DM p | CW p |
|---|---|---|---|---|---|---|---|---|
| m1 | AR(1) | 2.29 | 1.64 | +0.45 | 1.00 | — | — | — |
| m1 | OLS bridge | 2.29 | 1.64 | +0.45 | 1.00 | — | — | — |
| m1 | ridge | 2.45 | 1.80 | +0.71 | 1.07 | [0.92, 1.28] | 0.80 | 0.061 |
| m2 | OLS bridge | 1.86 | 1.48 | +0.21 | 0.81 | [0.70, 1.01] | **0.045** | **0.005** |
| m3 | OLS bridge | 1.76 | 1.42 | +0.13 | 0.77 | [0.62, 1.02] | **0.043** | **0.010** |
| m3 | ridge | 1.93 | 1.47 | +0.35 | 0.84 | [0.66, 1.11] | 0.12 | **0.010** |
| m3+25d | OLS bridge | 1.70 | 1.35 | +0.18 | 0.74 | [0.59, 1.00] | **0.033** | **0.012** |
| m3+25d | ridge | 1.85 | 1.43 | +0.42 | 0.81 | [0.63, 1.06] | 0.075 | **0.010** |

RMSE falls monotonically from 2.29 to 1.70 as new releases enter the model.
At m1 the OLS bridge is
equal to AR(1) to the digit. Its three indicator columns are not published yet,
so the list of its variables reduces to GDP lag only. This is a property of my
specification and not of the m1 information set, which still holds 22 columns
including the surveys and the spreads. The ridge and the factor model use
them, and both are little worse than AR(1) there. This is what happens with
wide panel on weak signal.

The simplest model wins. The four-variable OLS bridge beats both ridge and the
factor model at every horizon. With about a hundred training quarters and
thirty-three columns, the extra indicators add more estimation noise than
signal.

The gain is real, but you need the right test to see it. AR(1) has RMSE
2.29 while the unconditional standard deviation of growth is 2.24, so this
benchmark predicts almost nothing, and the bridge cuts its RMSE approximately
on one quarter. The two-sided DM test gives p between 0.07 and 0.09, which looks
inconclusive. But this comes from the test itself, not from the data. AR(1) is
**nested** inside all of my candidates, because each of them contains the GDP
lag and adds regressors on top. Under the null hypothesis that the extra
regressors are useless, the two forecasts converge, the loss differential
degenerates, and the DM statistic loses its standard distribution and
under-rejects. Clark and West proposed a test for exactly this situation, and it
gives p = 0.005 to 0.012 from m2 onward for every candidate. The one-sided DM,
which matches the directional hypothesis I actually test, gives 0.033
to 0.045. I have objections against my own table. The bootstrap interval
describes the spread of the ratio around its estimate and does not impose the
null, so the fact that it excludes 1 is not a test. And the table makes twenty
comparisons with no correction for multiplicity.

All models over-predict, because the expanding training window has a higher
mean than the evaluation period: AR(1) by +0.45 pp and the bridge by +0.13 to
+0.21. A recursive intercept correction would remove most of this. I did not
implement it. COVID also dominates every metric that includes it. On the full sample AR(1) has RMSE 6.75 instead of 2.29,
because of two quarters of −33% and +30% annualised. The ranking of models does
not change, so the table above excludes these four quarters, and in the
repository both versions are reported.

Against **GDPNow** — FRED's `GDPNOW`, the final estimate of each quarter, paired
with my m3+25d model — RMSE over the 56 overlapping non-COVID quarters is 1.53
(ridge), 1.65 (OLS bridge) and 1.50 for GDPNow. On this shorter window after 2011
the order of my own two models reverses, which is itself a warning about how much
of the earlier ranking is only a sample. This is not a like-for-like contest, and
most of the gap favours me: GDPNow ran in real time while I use
revised data; against that, it targets the BEA *advance* estimate yet is scored
here against the revised series, and its final estimate lands a day or two
before the release with the advance trade and inventories reports in hand,
which my day-25 cutoff misses.

## 5. Alternative data

Monthly Wikipedia pageviews for `Layoff`, `Unemployment_benefits`, `Recession`,
`Bankruptcy`, `Unemployment` — people read about layoffs when they fear losing
work. Free, one day lag, start July 2015, not seasonally adjusted, so I take a
twelve month log difference and average inside the quarter. The correlations are
real and survive the obvious objection: `Layoff` is −0.41 against growth and
**−0.45 with 2020 removed**, `Unemployment_benefits` −0.40 and −0.39, so this is
not a COVID artefact. The forecasting claim is another matter, and I make none:

| ridge penalty rule | RMSE FRED only | RMSE + wiki | verdict |
|---|---|---|---|
| leave-one-out GCV (earlier run) | 2.54 | 3.13 | clearly harmful |
| time-ordered inner split (current) | 2.06 | 1.80 | apparently helpful |

The data and the features are the same in both rows. Only the rule of choosing
the ridge penalty was changed, and the conclusion reversed. It is what one
should expect from evaluation on 22 quarters of a ridge with 33 columns, tuned over
30 penalties starting from 16 observations. The apparent gain also does not
survive its own interval: relative RMSE 0.88, bootstrap [0.67, 1.01], DM p =
0.20. These RMSE are also not
comparable with the main table, because 2.06 against 1.76 is different and
much smaller estimation problem which starts only in 2016, and not a degraded
version of the same model. And the pageviews do not pass through the ragged edge
machinery at all: they receive all three months of the quarter, while every FRED
indicator next to them receives two.

## 6. Live nowcast, assumptions and limitations

Today is **20 September 2026**. The last origin which really passed is the
end of month 2, and that model gives **2.8%** (OLS bridge) and 4.9% (ridge)
annualised for 2026Q3. The month-3 model has its origin on 30 September, so it
is not reached yet; on the data published so far it gives 2.6% and 4.3%. The
code records which origins have passed instead of leaving this to the reader.
GDPNow stands at 5.08% in BEA units, which is 4.95% in the units used here. The
spread of two points between my own models is the useful part of the output.
How strong the quarter looks depends a lot from this, do you weight the survey
and financial block, or the hard data.

The largest weakness is that revisions are not handled. I simulate the
publication *calendar* but not the data *vintages*. The training values are
today's revised numbers, which did not exist on the date of the historical
nowcast, and the same is true for GDP lag. A real-time evaluation needs ALFRED
vintages and API key, and I preferred to keep the repository runnable without
any registration. So the reported accuracy is probably optimistic and the GDPNow
comparison is unfair in my favour. I write "probably" and not "certainly",
because the direction is not guaranteed series by series.

The release calendar is one fixed lag per series. Real dates move on several
days, and they follow working days and not calendar days. Durable goods at 26 days
is the important one, because it decides whether month 3 enters the day-25
nowcast. The weekly series are worse: `ICSA` and `NFCI` are averaged to a month
and then withheld until the end of that month, although most of their weeks are
known earlier. Both approximations remove the information instead of inventing it, so they
work against the model. But anyway they stay approximations.

Inventories and net export are small shares of GDP, but big share of its growth
variance, and no one monthly FRED indicator covers them.
`DGORDER` is nominal, contradicting the principle I applied to retail sales, and
FRED has no real equivalent. The specification is fixed across 1992–2026 though
coefficients are refitted quarterly.

## 7. Use of AI tools

I used Claude to explain me econometrics which I did not know (unit roots,
cointegration, Clark-West), to review the code and to improve wording here. All
the rest I checked myself: every series ID, its seasonal adjustment status and its publication lag
against the FRED page and the agency calendar, all reported numbers recomputed
from the output files, and the pipeline re-run from an empty cache.

*`python run_analysis.py` regenerates every figure and number above from public
data, no API key. See `README.md`.*
