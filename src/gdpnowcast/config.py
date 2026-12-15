"""Series definitions, publication lags and sample settings.

Everything that encodes a judgement call about the data lives here, so that
the choices are visible in one place instead of being buried in the code.
"""
from dataclasses import dataclass

# --- transform codes -------------------------------------------------------
# 1 = use the level as it is   (already stationary: spreads, diffusion indices)
# 2 = first difference         (rates in percent: unemployment, hours)
# 5 = log difference           (indices and volumes that grow over time)
LEVEL, DIFF, LOGDIFF = 1, 2, 5


@dataclass(frozen=True)
class Series:
    fred_id: str
    label: str
    block: str          # hard / soft / financial
    freq: str           # M = monthly, W = weekly, D = daily
    pub_lag_days: int   # days after the end of the reference period
    tcode: int
    sa: bool            # seasonally adjusted at the source?
    note: str = ""


TARGET = "GDPC1"

# Publication lags are the typical ones from the release calendars of BEA,
# BLS, Census and the Federal Reserve Board. They are approximate on purpose:
# the exact day moves by one or two days from month to month, and rounding it
# does not change which months are available at the nowcast origins we use.
SERIES = [
    # ---- hard data --------------------------------------------------------
    Series("PAYEMS",  "Nonfarm payrolls",        "hard", "M",  5, LOGDIFF, True),
    Series("INDPRO",  "Industrial production",   "hard", "M", 15, LOGDIFF, True),
    Series("RRSFS",   "Real retail sales",       "hard", "M", 15, LOGDIFF, True),
    Series("HOUST",   "Housing starts",          "hard", "M", 18, LOGDIFF, True),
    Series("PERMIT",  "Building permits",        "hard", "M", 18, LOGDIFF, True),
    Series("DGORDER", "Durable goods orders",    "hard", "M", 26, LOGDIFF, True),
    Series("TOTALSA", "Total vehicle sales",     "hard", "M",  4, LOGDIFF, True),
    Series("AWHMAN",  "Weekly hours, mfg",       "hard", "M",  5, DIFF,    True),
    Series("UNRATE",  "Unemployment rate",       "hard", "M",  5, DIFF,    True),
    Series("ICSA",    "Initial jobless claims",  "hard", "W",  5, LOGDIFF, True),
    # ---- soft data --------------------------------------------------------
    # UMCSENT is differenced because its LEVEL has a unit root (ADF p = 0.60),
    # not because it is NSA. Checked with month dummies: the level shows no
    # monthly seasonality at all (F test p = 0.998) while the difference
    # does (p = 0.009), so differencing would be the wrong tool against
    # seasonality anyway. The two regional Fed surveys are left in levels
    # because they are already stationary (ADF p = 0.0001 and 0.0010).
    Series("UMCSENT", "Michigan sentiment",      "soft", "M",  0, DIFF,    False,
           "NSA at source, but differenced for the unit root, not the season"),
    Series("GACDISA066MSFRBNY",  "Empire State survey",  "soft", "M", -10, LEVEL, True),
    Series("GACDFSA066MSFRBPHI", "Philadelphia Fed survey", "soft", "M", -10, LEVEL, True),
    # ---- financial --------------------------------------------------------
    Series("T10Y3M",  "Term spread 10y-3m",      "fin", "D", 0, LEVEL, True),
    Series("BAA10Y",  "Baa credit spread",       "fin", "D", 0, LEVEL, True),
    Series("NFCI",    "Financial conditions",    "fin", "W", 5, LEVEL, True),
]

# Atlanta Fed GDPNow, used only as an external reference, never as an input.
GDPNOW = "GDPNOW"

# Sample. RRSFS and DGORDER both start in 1992, and they are the binding
# constraint on how far back the panel can go.
SAMPLE_START = "1992-01-01"

# First quarter that is predicted out-of-sample. Everything before it is
# only ever used for training.
OOS_START = "2000Q1"

# COVID quarters. We report the metrics with and without them, because two
# observations otherwise decide the whole RMSE.
COVID_QUARTERS = ["2020Q1", "2020Q2", "2020Q3", "2020Q4"]
