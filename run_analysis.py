#!/usr/bin/env python
"""Reproduce the whole analysis: data, models, evaluation, figures, tables.

Run with:  python run_analysis.py
Everything it needs is public and no API key is required.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from gdpnowcast import altdata, config, data, evaluate, features, models  # noqa: E402

FIG = ROOT / "figures"
OUT = ROOT / "output"
FIG.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 140, "font.size": 9,
    "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white",
})
C_ACTUAL, C_MODEL, C_BENCH, C_ALT = "#1f2933", "#2f6f9f", "#b4532a", "#6b8e4e"


def log(msg: str) -> None:
    print(f"[run] {msg}", flush=True)


# --------------------------------------------------------------------------
# 1. data
# --------------------------------------------------------------------------
def load_everything(use_cache: bool = True):
    log("downloading FRED series")
    gdp_level = data.fetch(config.TARGET, use_cache)
    gdp_level = gdp_level[gdp_level.index >= "1947-01-01"]

    monthly = {}
    for spec in config.SERIES:
        raw = data.fetch(spec.fred_id, use_cache)
        monthly[spec.fred_id] = data.to_monthly(raw, spec.freq)

    gdpnow_raw = data.fetch(config.GDPNOW, use_cache)
    gdpnow = pd.Series(
        gdpnow_raw.to_numpy(),
        index=pd.PeriodIndex(gdpnow_raw.index, freq="Q"),
        name="gdpnow",
    )
    return gdp_level, monthly, gdpnow


# --------------------------------------------------------------------------
# 2. level or difference: the evidence
# --------------------------------------------------------------------------
def levels_vs_differences(gdp_level: pd.Series, monthly: dict) -> dict:
    log("stationarity tests and the spurious regression demonstration")
    quarterly = gdp_level.copy()
    quarterly.index = pd.PeriodIndex(quarterly.index, freq="Q")
    sample = quarterly[quarterly.index >= pd.Period("1992Q1", "Q")]

    log_level = np.log(sample)
    growth = log_level.diff().dropna() * 400.0

    covid = pd.PeriodIndex(config.COVID_QUARTERS, freq="Q")
    rows = [
        evaluate.stationarity_report(log_level, "log GDPC1 (level)"),
        evaluate.stationarity_report(growth, "400 x dlog GDPC1 (growth)"),
        # the growth tests are dominated by two enormous observations, so
        # check that the verdict does not depend on them
        evaluate.stationarity_report(growth[~growth.index.isin(covid)],
                                     "growth, COVID quarters removed"),
    ]
    # spurious regression: two trending series regressed on each other
    import statsmodels.api as sm
    ip_monthly = monthly["INDPRO"]
    ip_q = ip_monthly.groupby(pd.PeriodIndex(ip_monthly.index, freq="Q")).mean()
    common = log_level.index.intersection(ip_q.index)
    y_lvl = log_level.loc[common]
    x_lvl = np.log(ip_q.loc[common])

    fit_lvl = sm.OLS(y_lvl, sm.add_constant(x_lvl)).fit()
    resid = pd.Series(fit_lvl.resid, index=common)
    rows.append(evaluate.stationarity_report(resid, "residuals of level-on-level OLS"))

    from statsmodels.stats.stattools import durbin_watson
    spurious = {
        "R2_level_on_level": round(float(fit_lvl.rsquared), 4),
        "t_stat_level_on_level": round(float(fit_lvl.tvalues.iloc[1]), 1),
        "durbin_watson_level": round(float(durbin_watson(fit_lvl.resid)), 3),
    }

    y_d = y_lvl.diff().dropna() * 400.0
    x_d = x_lvl.diff().dropna() * 400.0
    fit_d = sm.OLS(y_d, sm.add_constant(x_d)).fit()
    spurious.update({
        "R2_diff_on_diff": round(float(fit_d.rsquared), 4),
        "t_stat_diff_on_diff": round(float(fit_d.tvalues.iloc[1]), 1),
        "durbin_watson_diff": round(float(durbin_watson(fit_d.resid)), 3),
    })

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "t1_stationarity.csv", index=False)
    (OUT / "t1b_spurious.json").write_text(json.dumps(spurious, indent=2))
    return {"table": table, "spurious": spurious,
            "log_level": log_level, "growth": growth}


def figure_levels_vs_differences(log_level: pd.Series, growth: pd.Series) -> None:
    from statsmodels.graphics.tsaplots import plot_acf

    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.0))
    t_lvl = log_level.index.to_timestamp()
    axes[0, 0].plot(t_lvl, log_level.to_numpy(), color=C_ACTUAL, lw=1.4)
    axes[0, 0].set_title("log real GDP, level")
    axes[0, 0].set_ylabel("log index")

    plot_acf(log_level.to_numpy(), lags=24, ax=axes[0, 1], color=C_ACTUAL,
             vlines_kwargs={"colors": C_ACTUAL})
    axes[0, 1].set_title("ACF of the level: decays almost linearly")
    axes[0, 1].set_xlabel("")

    t_g = growth.index.to_timestamp()
    axes[1, 0].plot(t_g, growth.to_numpy(), color=C_MODEL, lw=1.1)
    axes[1, 0].axhline(0, color="#999", lw=0.8)
    axes[1, 0].set_title("annualised quarterly growth")
    axes[1, 0].set_ylabel("percent, a.r.")

    plot_acf(growth.to_numpy(), lags=24, ax=axes[1, 1], color=C_MODEL,
             vlines_kwargs={"colors": C_MODEL})
    axes[1, 1].set_title("ACF of the growth: dies after a few lags")
    axes[1, 1].set_xlabel("lag, quarters", fontsize=8)

    # COVID dominates this panel, so label it.
    axes[1, 0].annotate(
        "2020Q2-Q3", xy=(pd.Timestamp("2020-06-30"), -28),
        xytext=(pd.Timestamp("2011-01-01"), -24), fontsize=7,
        arrowprops=dict(arrowstyle="->", lw=0.7, color="#555"),
    )

    for ax in axes.ravel():
        ax.tick_params(labelsize=7)
        ax.title.set_fontsize(8.5)
        ax.yaxis.label.set_size(8)
    fig.suptitle("Why the model is built on differences and not on levels", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_levels_vs_differences.png", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# 3. the nowcast itself, horizon by horizon
# --------------------------------------------------------------------------
def run_horizons(monthly, quarters, y):
    log("running the expanding window for every horizon")
    results, panels = {}, {}

    for horizon in features.ORIGINS:
        panel = features.build_panel(monthly, config.SERIES, quarters, horizon)
        panel[models.GDP_LAG] = y.shift(1)
        panel = features.drop_empty_columns(panel)
        panel = panel.loc[panel.index.intersection(y.index)]

        usable = panel.dropna(subset=[models.GDP_LAG]).index
        X = panel.loc[usable]
        y_h = y.loc[usable]

        forecasts = evaluate.expanding_window(
            X, y_h, models.all_models(), pd.Period(config.OOS_START, "Q")
        )
        results[horizon] = forecasts
        panels[horizon] = X
        log(f"  horizon {horizon}: {X.shape[1]} columns, "
            f"{len(forecasts)} quarters evaluated")
    return results, panels


def metrics_tables(results: dict) -> dict:
    out = {}
    for label, drop_covid in (("full", False), ("ex_covid", True)):
        frames = []
        for horizon, forecasts in results.items():
            sub = forecasts
            if drop_covid:
                covid = pd.PeriodIndex(config.COVID_QUARTERS, freq="Q")
                sub = sub.loc[~sub.index.isin(covid)]
            table = evaluate.metrics(sub)
            table["horizon"] = horizon
            table["model"] = table.index
            frames.append(table.reset_index(drop=True))
        merged = pd.concat(frames, ignore_index=True)
        merged = merged[["horizon", "model", "RMSE", "MAE", "bias", "rel_RMSE"]]
        merged.to_csv(OUT / f"t2_metrics_{label}.csv", index=False)
        out[label] = merged
    return out


# Models that contain the AR(1) specification as a special case.
NESTS_AR1 = {"bridge_ols", "bridge_ridge", "factor"}


def significance_table(results: dict, drop_covid: bool = True) -> pd.DataFrame:
    log("Diebold-Mariano tests and bootstrap intervals")
    rows = []
    covid = pd.PeriodIndex(config.COVID_QUARTERS, freq="Q")
    for horizon, forecasts in results.items():
        sub = forecasts.loc[~forecasts.index.isin(covid)] if drop_covid else forecasts
        err = evaluate.errors(sub)
        bench = err["ar1"].to_numpy()
        for name in err.columns:
            if name == "ar1":
                continue
            stat, pval = evaluate.diebold_mariano(err[name].to_numpy(), bench)
            _, p_one = evaluate.diebold_mariano_onesided(err[name].to_numpy(), bench)
            point, lo, hi = evaluate.block_bootstrap_rmse_ratio(
                err[name].to_numpy(), bench
            )
            # Clark-West only means something when the compared model
            # genuinely nests AR(1). The bridge and factor models do: they
            # all contain the GDP lag and add regressors on top of it. The
            # mean and the random walk do not, so they get no CW value.
            if name in NESTS_AR1:
                cw_stat, cw_p = evaluate.clark_west(
                    bench, err[name].to_numpy(), sub["ar1"].to_numpy(),
                    sub[name].to_numpy(),
                )
            else:
                cw_stat = cw_p = np.nan
            rows.append({
                "horizon": horizon, "model": name,
                "rel_RMSE_vs_ar1": round(point, 3),
                "ci_low": round(lo, 3), "ci_high": round(hi, 3),
                "DM_stat": round(stat, 2) if stat == stat else np.nan,
                "DM_p": round(pval, 4) if pval == pval else np.nan,
                "DM_p_onesided": round(p_one, 4) if p_one == p_one else np.nan,
                "CW_stat": round(cw_stat, 2) if cw_stat == cw_stat else np.nan,
                "CW_p": round(cw_p, 4) if cw_p == cw_p else np.nan,
                "beats_ar1_DM_5pct": bool(pval == pval and pval < 0.05 and point < 1),
                "beats_ar1_CW_5pct": bool(cw_p == cw_p and cw_p < 0.05),
            })
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "t3_significance.csv", index=False)
    return table


def figure_rmse_by_horizon(metrics_ex_covid: pd.DataFrame, n_eval: int,
                           first_q: str, last_q: str) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    order = ["mean", "rw", "ar1", "bridge_ols", "factor", "bridge_ridge"]
    styles = {
        "mean": ("#b0b0b0", ":", "o"), "rw": ("#8a8a8a", ":", "s"),
        "ar1": (C_BENCH, "--", "^"), "bridge_ols": ("#7aa6c2", "-", "v"),
        "factor": (C_ALT, "-", "D"), "bridge_ridge": (C_MODEL, "-", "o"),
    }
    for name in order:
        sub = metrics_ex_covid[metrics_ex_covid["model"] == name].sort_values("horizon")
        if sub.empty:
            continue
        color, ls, marker = styles[name]
        lw = 2.2 if name == "bridge_ridge" else 1.6
        # Hollow marker: at m1 the OLS bridge sits exactly on AR(1).
        ms, mfc = (9, "none") if name == "ar1" else (4.5, color)
        ax.plot(sub["horizon"], sub["RMSE"], color=color, ls=ls, marker=marker,
                lw=lw, ms=ms, mfc=mfc, label=name)
    ax.set_xticks(list(features.ORIGINS))
    ax.set_xticklabels(["m1", "m2", "m3", "m3 + 25d"])
    ax.set_xlabel("information available when the nowcast is made")
    ax.set_ylabel("RMSE, percentage points a.r.")
    ax.set_ylim(1.5, 2.8)
    ar1_rmse = float(
        metrics_ex_covid.loc[metrics_ex_covid["model"] == "ar1", "RMSE"].iloc[0]
    )
    ax.annotate(
        "at m1 the OLS bridge IS AR(1):\nonly the GDP lag is published yet",
        xy=(1, ar1_rmse), xytext=(1.10, 1.95), fontsize=7.5, ha="left",
        arrowprops=dict(arrowstyle="->", lw=0.7, color="#555"),
    )
    ax.set_title(f"Accuracy improves as the months of the quarter arrive\n"
                 f"(evaluation {first_q}-{last_q}, COVID quarters removed, "
                 f"n={n_eval})", fontsize=9.5)
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "fig2_rmse_by_horizon.png", bbox_inches="tight")
    plt.close(fig)


def figure_nowcast_path(results: dict, best: str = "bridge_ridge") -> None:
    forecasts = results[3]
    t = forecasts.index.to_timestamp()
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9.0, 5.2), sharex=True,
        gridspec_kw={"height_ratios": [2.1, 1]},
    )
    ax1.plot(t, forecasts["actual"], color=C_ACTUAL, lw=1.6, label="realised GDP growth")
    ax1.plot(t, forecasts[best], color=C_MODEL, lw=1.4, label=f"nowcast ({best}, m3)")
    ax1.plot(t, forecasts["ar1"], color=C_BENCH, lw=1.0, ls="--", label="AR(1) benchmark")
    ax1.axhline(0, color="#999", lw=0.8)
    ax1.set_ylabel("percent, a.r.")
    ax1.legend(frameon=False, fontsize=8)
    ax1.set_title("Out of sample nowcasts against the realised series", fontsize=10)

    err = forecasts[best] - forecasts["actual"]
    ax2.bar(t, err, width=70, color=C_MODEL, alpha=0.75)
    ax2.axhline(0, color="#555", lw=0.8)
    ax2.set_ylabel("error, p.p.")
    ax2.set_xlabel("quarter")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_nowcast_path.png", bbox_inches="tight")
    plt.close(fig)

    zoom = forecasts.loc[forecasts.index >= pd.Period("2021Q1", "Q")]
    tz = zoom.index.to_timestamp()
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    ax.plot(tz, zoom["actual"], color=C_ACTUAL, lw=1.8, marker="o", ms=3.5,
            label="realised")
    ax.plot(tz, zoom[best], color=C_MODEL, lw=1.5, marker="s", ms=3.5,
            label=f"nowcast ({best})")
    ax.plot(tz, zoom["ar1"], color=C_BENCH, lw=1.1, ls="--", label="AR(1)")
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_ylabel("percent, a.r.")
    ax.set_title("The same picture after the COVID period, 2021 onwards", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_nowcast_recent.png", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# 4. the external reference: Atlanta Fed GDPNow
# --------------------------------------------------------------------------
def compare_with_gdpnow(results: dict, gdpnow: pd.Series) -> pd.DataFrame:
    log("comparing against Atlanta Fed GDPNow")
    # GDPNow is published with the BEA compounding convention. Our target is
    # the annualised log growth, so we convert before comparing.
    converted = 100.0 * np.log1p(gdpnow / 100.0)
    forecasts = results[4].join(converted.rename("gdpnow"), how="inner").dropna()
    covid = pd.PeriodIndex(config.COVID_QUARTERS, freq="Q")
    forecasts = forecasts.loc[~forecasts.index.isin(covid)]

    rows = []
    for name in ["gdpnow", "bridge_ridge", "factor", "bridge_ols", "ar1", "rw", "mean"]:
        if name not in forecasts:
            continue
        err = forecasts[name] - forecasts["actual"]
        rows.append({
            "model": name,
            "RMSE": round(float(np.sqrt((err ** 2).mean())), 3),
            "MAE": round(float(err.abs().mean()), 3),
            "bias": round(float(err.mean()), 3),
        })
    table = pd.DataFrame(rows).sort_values("RMSE")
    table["n_quarters"] = len(forecasts)
    table.to_csv(OUT / "t4_vs_gdpnow.csv", index=False)

    # Reindex to the full quarterly range so that matplotlib breaks the
    # lines over the removed COVID quarters instead of drawing a straight
    # segment across a hole that never happened.
    full = pd.period_range(forecasts.index.min(), forecasts.index.max(), freq="Q")
    plotted = forecasts.reindex(full)
    t = plotted.index.to_timestamp()
    fig, ax = plt.subplots(figsize=(7.8, 3.6))
    ax.axvspan(pd.Timestamp("2020-01-01"), pd.Timestamp("2021-01-01"),
               color="#eeeeee", zorder=0)
    ax.text(pd.Timestamp("2020-02-01"), -1.5, "COVID\nexcluded", fontsize=7,
            color="#777")
    ax.plot(t, plotted["actual"], color=C_ACTUAL, lw=1.7, label="realised")
    ax.plot(t, plotted["bridge_ridge"], color=C_MODEL, lw=1.4, label="our nowcast")
    ax.plot(t, plotted["gdpnow"], color=C_ALT, lw=1.4, ls="--", label="GDPNow")
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_ylabel("percent, a.r.")
    ax.set_title("Against a professional nowcast, COVID quarters removed", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_vs_gdpnow.png", bbox_inches="tight")
    plt.close(fig)
    return table


# --------------------------------------------------------------------------
# 5. exploratory analysis: alternative data
# --------------------------------------------------------------------------
def alternative_data_experiment(panels: dict, y: pd.Series, use_cache: bool = True) -> dict:
    log("alternative data: Wikipedia pageviews")
    try:
        wiki = altdata.build_quarterly(use_cache=use_cache)
    except Exception as exc:  # network problems must not kill the whole run
        log(f"  skipped, could not download: {exc}")
        return {"status": "skipped", "reason": str(exc)}

    X_base = panels[3]
    common = X_base.index.intersection(wiki.index).intersection(y.index)
    X_base = X_base.loc[common]
    X_alt = X_base.join(wiki.loc[common])
    y_short = y.loc[common]

    corr = {
        col: round(float(np.corrcoef(wiki.loc[common, col], y_short)[0, 1]), 3)
        for col in wiki.columns
    }
    # Are these correlations just 2020? Recompute without it.
    no_2020 = [q for q in common if q.year != 2020]
    corr_ex_2020 = {
        col: round(float(np.corrcoef(wiki.loc[no_2020, col], y.loc[no_2020])[0, 1]), 3)
        for col in wiki.columns
    }

    oos = pd.Period("2021Q1", "Q")
    fc_base = evaluate.expanding_window(
        X_base, y_short, [models.BridgeRidge()], oos, min_train=16)
    fc_alt = evaluate.expanding_window(
        X_alt, y_short, [models.BridgeRidge()], oos, min_train=16)

    e_base = (fc_base["bridge_ridge"] - fc_base["actual"]).to_numpy()
    e_alt = (fc_alt["bridge_ridge"] - fc_alt["actual"]).to_numpy()
    stat, pval = evaluate.diebold_mariano(e_alt, e_base)
    point, lo, hi = evaluate.block_bootstrap_rmse_ratio(e_alt, e_base, block=2)

    result = {
        "status": "done",
        "n_quarters_evaluated": int(len(fc_base)),
        "sample_start": str(common.min()),
        "correlation_with_growth": corr,
        "correlation_excluding_2020": corr_ex_2020,
        "RMSE_fred_only": round(float(np.sqrt((e_base ** 2).mean())), 3),
        "RMSE_fred_plus_wiki": round(float(np.sqrt((e_alt ** 2).mean())), 3),
        "rel_RMSE": round(point, 3),
        "ci_low": round(lo, 3),
        "ci_high": round(hi, 3),
        "DM_stat": round(stat, 2) if stat == stat else None,
        "DM_p": round(pval, 4) if pval == pval else None,
    }
    (OUT / "t5_altdata.json").write_text(json.dumps(result, indent=2))

    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    t = common.to_timestamp()
    ax.plot(t, wiki.loc[common, "wiki_Layoff"], color=C_ALT, lw=1.4,
            label="Wikipedia 'Layoff' pageviews, yoy log change")
    ax2 = ax.twinx()
    ax2.plot(t, y_short, color=C_ACTUAL, lw=1.4, label="GDP growth (right)")
    ax.set_ylabel("yoy log change", color=C_ALT)
    ax2.set_ylabel("percent, a.r.", color=C_ACTUAL)
    ax.tick_params(axis="y", colors=C_ALT)
    ax2.tick_params(axis="y", colors=C_ACTUAL)
    ax2.grid(False)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], frameon=False, fontsize=8,
              loc="lower left")
    ax.set_title(f"Alternative data, exploratory only: "
                 f"{result['n_quarters_evaluated']} quarters evaluated out of sample",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_altdata.png", bbox_inches="tight")
    plt.close(fig)
    return result


# --------------------------------------------------------------------------
# 6. the live nowcast
# --------------------------------------------------------------------------
def live_nowcast(monthly, quarters, y, gdpnow: pd.Series) -> dict:
    log("live nowcast for the quarter that is not published yet")
    target_q = y.index[-1] + 1
    all_quarters = quarters.union(pd.PeriodIndex([target_q], freq="Q"))

    today = pd.Timestamp.today().normalize()
    output = {"target_quarter": str(target_q), "as_of": str(today.date())}
    for horizon in (2, 3):
        output.setdefault("origin_has_passed", {})[f"horizon_{horizon}"] = bool(
            features.origin_date(target_q, horizon) <= today
        )
        panel = features.build_panel(monthly, config.SERIES, all_quarters, horizon)
        panel[models.GDP_LAG] = y.reindex(all_quarters).shift(1)
        panel = features.drop_empty_columns(panel)
        train_idx = panel.index.intersection(y.index)
        X_train, y_train = panel.loc[train_idx], y.loc[train_idx]
        keep = X_train[models.GDP_LAG].notna()
        X_train, y_train = X_train[keep], y_train[keep]

        preds = {}
        for model in models.all_models():
            fitted = model.fit(X_train, y_train)
            preds[model.name] = round(float(fitted.predict(panel.loc[[target_q]])[0]), 2)
        output[f"horizon_{horizon}"] = preds

    if target_q in gdpnow.index:
        raw = float(gdpnow.loc[target_q])
        output["gdpnow_bea_units"] = round(raw, 2)
        output["gdpnow_log_units"] = round(float(100.0 * np.log1p(raw / 100.0)), 2)
    (OUT / "t6_live_nowcast.json").write_text(json.dumps(output, indent=2))
    return output


# --------------------------------------------------------------------------
def main(use_cache: bool = True) -> None:
    gdp_level, monthly, gdpnow = load_everything(use_cache)

    lv = levels_vs_differences(gdp_level, monthly)
    figure_levels_vs_differences(lv["log_level"], lv["growth"])

    y = lv["growth"]
    y = y[y.index >= pd.Period(config.SAMPLE_START, "Q")]
    quarters = pd.PeriodIndex(y.index, freq="Q")

    results, panels = run_horizons(monthly, quarters, y)
    tables = metrics_tables(results)

    # Read the evaluation sample off the run instead of typing it by hand:
    # expanding_window needs min_train quarters before it can start, so the
    # first forecast is later than OOS_START.
    evaluated = results[3].index
    ex_covid = evaluated[~evaluated.isin(pd.PeriodIndex(config.COVID_QUARTERS, freq="Q"))]
    eval_info = {
        "first_quarter": str(evaluated.min()),
        "last_quarter": str(evaluated.max()),
        "n_quarters": int(len(evaluated)),
        "n_quarters_ex_covid": int(len(ex_covid)),
        "sd_of_realised_ex_covid": round(
            float(results[3].loc[ex_covid, "actual"].std()), 3),
    }
    figure_rmse_by_horizon(tables["ex_covid"], eval_info["n_quarters_ex_covid"],
                           eval_info["first_quarter"], eval_info["last_quarter"])
    figure_nowcast_path(results)
    sig = significance_table(results)
    gdpnow_table = compare_with_gdpnow(results, gdpnow)
    alt = alternative_data_experiment(panels, y, use_cache)
    live = live_nowcast(monthly, quarters, y, gdpnow)

    summary = {
        "target": "400 x dlog(GDPC1), annualised log growth in percent",
        "sample": f"{y.index.min()} .. {y.index.max()}",
        "n_quarters": int(len(y)),
        "oos_start": config.OOS_START,
        "evaluation": eval_info,
        "n_features_by_horizon": {int(h): int(p.shape[1]) for h, p in panels.items()},
        "spurious": lv["spurious"],
        "live": live,
        "alt": alt,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    log("done")
    print("\n=== metrics, COVID removed ===")
    print(tables["ex_covid"].to_string(index=False))
    print("\n=== significance against AR(1) ===")
    print(sig.to_string(index=False))
    print("\n=== against GDPNow ===")
    print(gdpnow_table.to_string(index=False))
    print("\n=== live ===")
    print(json.dumps(live, indent=2))
    print("\n=== alt data ===")
    print(json.dumps(alt, indent=2))


if __name__ == "__main__":
    main(use_cache="--refresh" not in sys.argv)
