"""Graph catalogue: every graph is an independent entry that can be shown on its own."""
from dataclasses import dataclass
from typing import Callable

import numpy as np
import matplotlib.dates as mdates

from . import config as C
from .models import MODEL_NAMES


@dataclass
class Graph:
    id: str
    category: str
    title: str       # short name shown in the list
    heading: str     # title drawn on the chart
    needs: str       # data | dates | split | model:<name> | compare
    draw: Callable   # draw(ax, ctx)


GRAPHS = []
CAT_DATA, CAT_SPLIT, CAT_COMPARE = "Data & Sentiment", "Train / Test Split", "Model Comparison"


def register(gid, category, title, needs, heading=None):
    def deco(fn):
        GRAPHS.append(Graph(gid, category, title, heading or title, needs, fn))
        return fn
    return deco


def requirement(g, ctx):
    """Return None when the graph can be drawn, otherwise a short hint."""
    if g.needs in ("data", "dates"):
        return None if ctx["data"] is not None else "needs step 2"
    if g.needs == "split":
        return None if ctx["split"] is not None else "needs step 3"
    if g.needs == "compare":
        return None if len(ctx["results"]) >= 2 else "needs 2+ models"
    if g.needs.startswith("model:"):
        return None if g.needs[6:] in ctx["results"] else "not trained"
    return None


def _dates(ctx, idx=None):
    d = ctx["dates"]
    if d is None or d.isna().any():
        n = len(ctx["data"]) if idx is None else len(idx)
        return np.arange(n) if idx is None else np.asarray(idx)
    return d.values if idx is None else d.iloc[idx].values


def _date_axis(ax, x):
    """Readable date ticks when the x values are dates."""
    if np.issubdtype(np.asarray(x).dtype, np.datetime64):
        loc = mdates.AutoDateLocator(maxticks=6)
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))


def _style(ax, xlabel=None, ylabel=None):
    ax.grid(alpha=0.25)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


# ---- data & sentiment -------------------------------------------------------
@register("price_trend", CAT_DATA, "Closing price over time", "dates")
def _price(ax, ctx):
    x = _dates(ctx)
    ax.plot(x, ctx["data"]["close_price"], color=C.ACCENT, lw=1.4)
    _date_axis(ax, x)
    _style(ax, "Date", "Close price")


@register("sent_pie", CAT_DATA, "Average sentiment share", "data")
def _pie(ax, ctx):
    d = ctx["data"]
    ax.pie([d["Positive"].mean(), d["Negative"].mean(), d["Neutral"].mean()],
           labels=["Positive", "Negative", "Neutral"], autopct="%1.1f%%", startangle=90,
           colors=[C.GREEN, C.RED, C.MUTED])


@register("sent_hist", CAT_DATA, "Sentiment score distribution", "data")
def _hist(ax, ctx):
    d = ctx["data"]
    for col, color in (("Positive", C.GREEN), ("Negative", C.RED)):
        ax.hist(d[col], bins=25, alpha=0.6, color=color, label=col)
    ax.legend()
    _style(ax, "Score", "Number of days")


@register("sent_trend", CAT_DATA, "Sentiment trend (30-day average)", "dates")
def _trend(ax, ctx):
    d, x = ctx["data"], _dates(ctx)
    ax.plot(x, d["Positive"].rolling(30, min_periods=1).mean(), color=C.GREEN, label="Positive")
    ax.plot(x, d["Negative"].rolling(30, min_periods=1).mean(), color=C.RED, label="Negative")
    _date_axis(ax, x)
    ax.legend()
    _style(ax, "Date", "Average score")


@register("sent_vs_price", CAT_DATA, "Sentiment vs price", "data")
def _scatter_sent(ax, ctx):
    d = ctx["data"]
    ax.scatter(d["Positive"], d["close_price"], s=12, alpha=0.5, color=C.GREEN,
               label=f"Positive (r={d['Positive'].corr(d['close_price']):.2f})")
    ax.scatter(d["Negative"], d["close_price"], s=12, alpha=0.5, color=C.RED,
               label=f"Negative (r={d['Negative'].corr(d['close_price']):.2f})")
    ax.legend()
    _style(ax, "Sentiment score", "Close price")


@register("corr", CAT_DATA, "Correlation heatmap", "data")
def _corr(ax, ctx):
    corr = ctx["data"].corr()
    ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    names = list(corr.columns)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.set_yticklabels(names, fontsize=8)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8)


@register("split_pie", CAT_SPLIT, "Train vs test records", "split")
def _split(ax, ctx):
    s = ctx["split"]
    ax.pie([len(s["idx_train"]), len(s["idx_test"])],
           labels=[f"Training ({len(s['idx_train'])})", f"Testing ({len(s['idx_test'])})"],
           autopct="%1.0f%%", colors=[C.ACCENT, C.AMBER], startangle=90)


# ---- per-model graphs -------------------------------------------------------
def _sorted(res):
    o = np.argsort(res["idx_test"])
    return res["actual"][o], res["pred"][o], res["idx_test"][o]


def _over_time(ax, ctx, name):
    res = ctx["results"][name]
    a, p, idx = _sorted(res)
    x = _dates(ctx, idx)
    ax.plot(x, a, color=C.RED, lw=1.2, label="Original")
    ax.plot(x, p, color=C.GREEN, lw=1.2, label="Predicted")
    _date_axis(ax, x)
    ax.legend()
    _style(ax, "Date (test samples)", "Stock price")


def _actual_vs_pred(ax, ctx, name):
    res = ctx["results"][name]
    a, p = res["actual"], res["pred"]
    lo, hi = min(a.min(), p.min()), max(a.max(), p.max())
    ax.scatter(a, p, s=18, alpha=0.7, color=C.ACCENT)
    ax.plot([lo, hi], [lo, hi], "--", color=C.MUTED, label="Perfect prediction")
    ax.legend()
    _style(ax, "Actual", "Predicted")


def _residuals(ax, ctx, name):
    res = ctx["results"][name]
    ax.scatter(res["pred"], res["actual"] - res["pred"], s=18, alpha=0.7, color=C.AMBER)
    ax.axhline(0, color=C.MUTED, ls="--")
    _style(ax, "Predicted price", "Residual (actual - predicted)")


def _err_hist(ax, ctx, name):
    res = ctx["results"][name]
    ax.hist(res["actual"] - res["pred"], bins=25, color=C.ACCENT, alpha=0.8)
    ax.axvline(0, color=C.RED, ls="--")
    _style(ax, "Prediction error", "Frequency")


def _importance(ax, ctx, name):
    imp = ctx["results"][name]["importance"]
    feats = ctx["split"]["features"]
    bars = ax.barh(feats, imp * 100, color=C.ACCENT)
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_xlim(0, max(imp * 100) * 1.2 + 1)
    _style(ax, "Importance (%)")


for _name in MODEL_NAMES:
    for _gid, _title, _fn in (("time", "Original vs predicted over time", _over_time),
                              ("scatter", "Actual vs predicted", _actual_vs_pred),
                              ("resid", "Residual plot", _residuals),
                              ("errhist", "Error distribution", _err_hist),
                              ("imp", "Feature importance", _importance)):
        GRAPHS.append(Graph(f"{_gid}:{_name}", f"Model: {_name}", _title, f"{_name}: {_title}",
                            f"model:{_name}", lambda ax, ctx, fn=_fn, n=_name: fn(ax, ctx, n)))


# ---- comparison -------------------------------------------------------------
def _bars(ax, ctx, key, fmt):
    res = ctx["results"]
    names = list(res)
    bars = ax.bar(names, [res[n][key] for n in names], color=C.MODEL_COLORS[:len(names)])
    ax.bar_label(bars, fmt=fmt, padding=2)
    ax.tick_params(axis="x", labelsize=8, rotation=15)
    _style(ax)


for _gid, _title, _key, _fmt in (("cmp_rmse", "RMSE (lower is better)", "rmse", "%.1f"),
                                 ("cmp_mae", "MAE (lower is better)", "mae", "%.1f"),
                                 ("cmp_r2", "R\u00b2 score (higher is better)", "r2", "%.3f"),
                                 ("cmp_mape", "MAPE % (lower is better)", "mape", "%.2f")):
    GRAPHS.append(Graph(_gid, CAT_COMPARE, _title, "Comparison: " + _title, "compare",
                        lambda ax, ctx, k=_key, f=_fmt: _bars(ax, ctx, k, f)))


@register("cmp_overlay", CAT_COMPARE, "All models vs original price", "compare")
def _overlay(ax, ctx):
    first = next(iter(ctx["results"].values()))
    a, _, idx = _sorted(first)
    x = _dates(ctx, idx)
    ax.plot(x, a, color="black", lw=1.6, label="Original")
    for color, (name, res) in zip(C.MODEL_COLORS, ctx["results"].items()):
        ax.plot(x, _sorted(res)[1], lw=1, alpha=0.85, color=color, label=name)
    _date_axis(ax, x)
    ax.legend(fontsize=8)
    _style(ax, "Date (test samples)", "Stock price")


BY_ID = {g.id: g for g in GRAPHS}
