"""
Strategy research dashboard.

Run it with:
    streamlit run dashboard.py
Then open the link it prints (usually http://localhost:8501).

It uses exactly the same code as run.py (gold_algo/pipeline.py), so the
numbers here and on the command line always match.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from gold_algo import data, strategies
from gold_algo.backtest import run_backtest
from gold_algo.metrics import compare, summarize
from gold_algo.pipeline import Settings, run_all

st.set_page_config(page_title="Strategy Lab", layout="wide")

# ---------------------------------------------------------------- colours
# Fixed colour per strategy KIND (never by rank), from a colour-blind-checked palette.
COLORS = {
    "buy_and_hold": "#257de0",   # blue
    "ma_cross": "#f47230",       # orange
    "mean_rev": "#00b894",       # aqua
    "ml_gbm": "#6a4ce2",         # violet
    "ml_SHUFFLED": "#8a8a8a",    # grey: it is a control, not a strategy
}


def color_for(name: str) -> str:
    return next((c for k, c in COLORS.items() if name.startswith(k)), "#8a8a8a")


def thin(s: pd.Series, max_points: int = 4000) -> pd.Series:
    """Keep charts fast: plot at most ~4000 points (every n-th bar)."""
    step = max(1, len(s) // max_points)
    return s.iloc[::step]


def line_chart(series: dict[str, pd.Series], title: str, y_title: str, pct: bool = False) -> go.Figure:
    fig = go.Figure()
    for name, s in series.items():
        s = thin(s * 100 if pct else s)
        fig.add_trace(
            go.Scattergl(
                x=s.index, y=s.values, name=name, mode="lines",
                line=dict(width=2, color=color_for(name), dash="dot" if "SHUFFLED" in name else None),
                hovertemplate="%{x|%Y-%m-%d %H:%M}<br>%{y:.2f}" + ("%" if pct else "") + "<extra>" + name + "</extra>",
            )
        )
    fig.update_layout(
        title=title, yaxis_title=y_title, hovermode="x unified", height=380,
        margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.15),
    )
    return fig


# ---------------------------------------------------------------- data loading (cached)
@st.cache_data(show_spinner="Loading data ...")
def get_data(source: str, seed: int, days: int, ticker: str, csv_bytes: bytes | None, resample_to: str) -> pd.DataFrame:
    if source == "Synthetic (random walk)":
        df = data.make_synthetic(n_days=days, seed=seed)
    elif source == "Yahoo Finance":
        df = data.load_yahoo(ticker=ticker)
    else:
        df = data.load_csv(io.BytesIO(csv_bytes), resample_to=None)
    return data.resample(df, resample_to) if resample_to != "as is" else df


@st.cache_data(show_spinner="Running backtests (ML retrains many times, give it a few seconds) ...")
def get_results(df: pd.DataFrame, settings: dict):
    return run_all(df, Settings(**settings))


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Data")
    source = st.radio("Source", ["Synthetic (random walk)", "Yahoo Finance", "Upload CSV"])
    seed, days, ticker, csv_bytes = 0, 500, "GC=F", None
    if source == "Synthetic (random walk)":
        seed = st.number_input("Random seed", 0, 10_000, 0, help="Change it: watch 'great' strategies fall apart.")
        days = st.slider("Days of data", 100, 2000, 500, step=50)
    elif source == "Yahoo Finance":
        ticker = st.text_input("Ticker", "GC=F", help="GC=F = COMEX gold futures. Only ~60 days of 15m data.")
    else:
        up = st.file_uploader("OHLC CSV (time column first)", type="csv")
        if up is None:
            st.info("Upload a CSV to continue.")
            st.stop()
        csv_bytes = up.getvalue()
    resample_to = st.selectbox("Bar size", ["15min", "1h", "4h", "1D", "as is"],
                               help="Bigger bars = fewer trades = lower costs.")

    with st.form("settings"):
        st.header("Costs")
        cost = st.slider("Cost per unit traded (bp)", 0.0, 5.0, 1.0, 0.25,
                         help="1 bp = 0.01%. Check your broker's real spread.")
        st.header("Rules")
        ma_fast = st.number_input("MA fast (bars)", 2, 500, 20)
        ma_slow = st.number_input("MA slow (bars)", 3, 2000, 100)
        mr_look = st.number_input("Mean-rev lookback (bars)", 5, 1000, 48)
        mr_z = st.slider("Mean-rev entry z-score", 0.5, 4.0, 2.0, 0.25)
        st.header("Machine learning")
        use_ml = st.checkbox("Run ML strategy", True)
        horizon = st.number_input("Predict N bars ahead", 1, 200, 4)
        threshold = st.slider("Confidence needed to trade", 0.0, 0.25, 0.05, 0.01,
                              help="Trade only if P(up) > 0.5 + this, or < 0.5 - this.")
        st.form_submit_button("Run backtest", type="primary", use_container_width=True)

if ma_fast >= ma_slow:
    st.error("MA fast must be smaller than MA slow.")
    st.stop()

try:
    df = get_data(source, int(seed), int(days), ticker, csv_bytes, resample_to)
except Exception as e:  # show a readable message instead of a stack trace
    st.error(f"Could not load data: {e}")
    st.stop()

settings = dict(
    cost_bps=cost, ma_fast=int(ma_fast), ma_slow=int(ma_slow), mr_lookback=int(mr_look),
    mr_entry_z=float(mr_z), use_ml=use_ml, ml_horizon=int(horizon), ml_threshold=float(threshold),
)
out = get_results(df, settings)
table = compare(out.results)

# ---------------------------------------------------------------- header + warnings
st.title("Strategy Lab")
span_years = (df.index[-1] - df.index[0]).days / 365.25
st.caption(
    f"{len(df):,} bars · {df.index[0]:%Y-%m-%d} → {df.index[-1]:%Y-%m-%d} ({span_years:.1f} years) · "
    f"evaluated from {out.eval_start:%Y-%m-%d} · cost {cost:g} bp"
)

cautions = []
if source.startswith("Synthetic"):
    cautions.append("**Synthetic data is a pure random walk.** Nothing here is predictable, so any profit "
                    "you see is luck. Use this mode to learn how often luck looks like skill.")
if span_years < 2:
    cautions.append(f"Only {span_years:.1f} years of data: too little to trust any result. Aim for 3–5 years.")
cautions += out.notes
if cautions:
    st.warning("\n".join(f"- {c}" for c in cautions))

# ---------------------------------------------------------------- health checks
def health_checks() -> list[tuple[str, str]]:
    """Plain-language red flags. Returns (level, message) pairs."""
    msgs = []
    bh = table.loc["buy_and_hold"]
    for name, row in table.iterrows():
        if name.startswith(("buy_and_hold", "ml_SHUFFLED")):
            continue
        if row["gross_sum_%"] > 0 and row["costs_sum_%"] > 0.5 * row["gross_sum_%"]:
            msgs.append(("warn", f"**{name}**: costs ate {row['costs_sum_%'] / row['gross_sum_%']:.0%} of the gross profit."))
        if row["gross_sum_%"] <= 0 < row["costs_sum_%"]:
            msgs.append(("bad", f"**{name}**: loses money even before costs."))
        if row["sharpe"] > bh["sharpe"] and row["max_drawdown_%"] >= bh["max_drawdown_%"]:
            msgs.append(("good", f"**{name}**: beats buy-and-hold on Sharpe *and* drawdown. Now check the Noise test tab."))
        if row["sharpe"] > 2.5 and not source.startswith("Synthetic"):
            msgs.append(("warn", f"**{name}**: Sharpe {row['sharpe']:.1f} is suspiciously high. Look for a bug or overfitting first."))
    if "ml_gbm" in table.index and "ml_SHUFFLED_check" in table.index:
        gap = table.loc["ml_gbm", "sharpe"] - table.loc["ml_SHUFFLED_check", "sharpe"]
        if gap < 0.5:
            msgs.append(("bad", f"**ml_gbm** is not clearly better than the shuffled-label control "
                                f"(Sharpe gap {gap:+.2f}). The model has probably learned nothing real."))
    return msgs


tab_overview, tab_detail, tab_noise, tab_help = st.tabs(["Overview", "Strategy detail", "Noise test", "How to read this"])

# ---------------------------------------------------------------- overview
with tab_overview:
    checks = health_checks()
    if checks:
        for level, msg in checks:
            {"good": st.success, "warn": st.warning, "bad": st.error}[level](msg)

    best = table.drop(index=[i for i in table.index if "SHUFFLED" in i]).sort_values("sharpe", ascending=False)
    cols = st.columns(4)
    cols[0].metric("Best Sharpe", f"{best['sharpe'].iloc[0]:.2f}", best.index[0], delta_color="off")
    cols[1].metric("Buy & hold Sharpe", f"{table.loc['buy_and_hold', 'sharpe']:.2f}")
    cols[2].metric("Buy & hold max drawdown", f"{table.loc['buy_and_hold', 'max_drawdown_%']:.1f}%")
    cols[3].metric("Bars evaluated", f"{len(out.prices):,}")

    st.plotly_chart(
        line_chart({k: v.equity for k, v in out.results.items()}, "Growth of $1 (after costs)", "$"),
        use_container_width=True,
    )
    dd = {k: v.equity / v.equity.cummax() - 1 for k, v in out.results.items()}
    st.plotly_chart(line_chart(dd, "Drawdown: how far below the previous peak", "%", pct=True),
                    use_container_width=True)

    st.subheader("Metrics")
    st.dataframe(table, use_container_width=True)

# ---------------------------------------------------------------- strategy detail
with tab_detail:
    name = st.selectbox("Strategy", list(out.results))
    res = out.results[name]
    m = summarize(res)
    c = st.columns(5)
    c[0].metric("Sharpe", f"{m['sharpe']:.2f}")
    c[1].metric("CAGR", f"{m['CAGR_%']:.1f}%")
    c[2].metric("Max drawdown", f"{m['max_drawdown_%']:.1f}%")
    c[3].metric("Trades", f"{m['trades']:,}")
    c[4].metric("Time in market", f"{m['time_in_market_%']:.0f}%")

    # Gross vs net: the gap between the lines is what you paid the broker.
    gross_eq = (1 + res.gross).cumprod()
    fig = go.Figure()
    for label, s, dash in (("before costs", gross_eq, "dot"), ("after costs", res.equity, None)):
        s = thin(s)
        fig.add_trace(go.Scattergl(x=s.index, y=s.values, name=label, mode="lines",
                                   line=dict(width=2, color=color_for(name), dash=dash)))
    fig.update_layout(title="Before vs after costs: the gap is what the broker earned", hovermode="x unified",
                      height=340, margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, use_container_width=True)

    # Price with the position underneath (long / flat / short).
    price = thin(out.prices["close"])
    pos = res.position.reindex(price.index)
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=price.index, y=price.values, name="price", mode="lines",
                               line=dict(width=1.5, color="#666666")))
    for val, label, col in ((1, "long", "#257de0"), (-1, "short", "#ec4647")):
        sel = pos == val
        fig.add_trace(go.Scattergl(x=price.index[sel], y=price[sel], mode="markers", name=label,
                                   marker=dict(size=4, color=col)))
    fig.update_layout(title="Price, coloured by position held", height=360, hovermode="closest",
                      margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, use_container_width=True)

    # Monthly returns heatmap (blue = gain, red = loss, grey = flat).
    monthly = (1 + res.returns).groupby([res.returns.index.year, res.returns.index.month]).prod() - 1
    grid = (monthly * 100).unstack()
    grid.columns = [pd.Timestamp(2000, mth, 1).strftime("%b") for mth in grid.columns]
    lim = float(np.nanmax(np.abs(grid.values))) or 1.0
    fig = go.Figure(go.Heatmap(
        z=grid.values, x=list(grid.columns), y=[str(y) for y in grid.index], zmid=0, zmin=-lim, zmax=lim,
        colorscale=[[0, "#ec4647"], [0.5, "#efefef"], [1, "#257de0"]], xgap=2, ygap=2,
        text=[[("" if np.isnan(v) else f"{v:.1f}") for v in row] for row in grid.values], texttemplate="%{text}", hovertemplate="%{y} %{x}: %{z:.2f}%<extra></extra>",
        colorbar=dict(title="%"),
    ))
    fig.update_layout(title="Monthly returns (%)", height=120 + 40 * len(grid), margin=dict(l=10, r=10, t=50, b=10),
                      yaxis=dict(autorange="reversed", type="category"))
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- noise test
with tab_noise:
    st.markdown(
        "**Question: could this result be luck?** We run the same rule on many random-walk price series "
        "that have *no* edge, then see where the real result falls. If many random runs do as well, "
        "your result is not evidence of skill."
    )
    rule = st.selectbox("Rule to test", ["MA crossover", "Mean reversion"])
    n_runs = st.slider("Number of random runs", 20, 200, 50, 10)

    if st.button("Run noise test", type="primary"):
        fn = (lambda d: strategies.ma_crossover(d, int(ma_fast), int(ma_slow))) if rule == "MA crossover" \
            else (lambda d: strategies.mean_reversion(d, int(mr_look), float(mr_z)))
        # Reuse the exact result from the Overview table so the two tabs never disagree.
        prefix = "ma_cross" if rule == "MA crossover" else "mean_rev"
        real = table.loc[next(k for k in table.index if k.startswith(prefix)), "sharpe"]
        sim_days = max(60, int((out.prices.index[-1] - out.prices.index[0]).days))

        sharpes, bar = [], st.progress(0.0)
        for i in range(n_runs):
            fake = data.make_synthetic(n_days=sim_days, seed=10_000 + i)
            if resample_to != "15min" and resample_to != "as is":
                fake = data.resample(fake, resample_to)
            sharpes.append(summarize(run_backtest(fake["close"], fn(fake), cost))["sharpe"])
            bar.progress((i + 1) / n_runs)
        bar.empty()

        share = float(np.mean(np.array(sharpes) >= real))
        fig = go.Figure(go.Histogram(x=sharpes, nbinsx=25, marker=dict(color="#84b9f3", line=dict(width=2, color="white")),
                                     name="random runs", hovertemplate="Sharpe %{x}<br>%{y} runs<extra></extra>"))
        fig.add_vline(x=real, line=dict(color="#f47230", width=3),
                      annotation_text=f"your data: {real:.2f}", annotation_position="top")
        fig.update_layout(title=f"Sharpe of '{rule}' on {n_runs} random walks", xaxis_title="Sharpe",
                          yaxis_title="number of runs", height=360, margin=dict(l=10, r=10, t=50, b=10), bargap=0)
        st.plotly_chart(fig, use_container_width=True)

        msg = f"**{share:.0%}** of random runs did as well as or better than your result."
        (st.success if share < 0.05 else st.warning if share < 0.2 else st.error)(msg)
        st.caption("Rough guide: under 5% = worth investigating further; over 20% = indistinguishable from luck. "
                   "The random walks have no upward drift, so long-only rules on a rising market will look "
                   "a little better than they deserve here. Also remember: if you tried 20 settings, one of "
                   "them will pass the 5% test by chance.")

# ---------------------------------------------------------------- help
with tab_help:
    st.markdown(
        """
- **Growth of $1**: what $1 would have become, *after* costs.
- **Sharpe**: return per unit of risk, per year. Under 0.5 is weak, around 1 is decent.
  Above 2 on intraday data usually means a bug or overfitting.
- **Max drawdown**: the worst fall from a peak. Could you sit through it without quitting?
- **gross_sum_% vs costs_sum_%**: profit before costs vs what you paid. If costs are close to
  gross, the strategy works for your broker, not for you.
- **ml_SHUFFLED_check**: the same ML model trained on scrambled answers. `ml_gbm` must beat it
  clearly, or the model learned nothing.
- **Evaluation period**: when ML is on, every strategy is judged only on the period *after* the
  first ML training window, so the comparison is fair.

**Rules of thumb**
1. One good backtest proves nothing. Change the seed, the period and the costs.
2. Every setting you tune makes the backtest more optimistic. Keep a log of everything you tried.
3. Paper trade for months before real money.
"""
    )
