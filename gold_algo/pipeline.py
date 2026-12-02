"""
Run every strategy on one price DataFrame and return comparable results.

Both run.py (command line) and dashboard.py (web app) call this, so they can
never disagree about how a strategy was tested.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import ml, strategies
from .backtest import BacktestResult, run_backtest


@dataclass
class Settings:
    cost_bps: float = 1.0
    ma_fast: int = 20
    ma_slow: int = 100
    mr_lookback: int = 48
    mr_entry_z: float = 2.0
    use_ml: bool = True
    ml_horizon: int = 4
    ml_threshold: float = 0.05
    ml_train_bars: int = 22_000
    ml_test_bars: int = 2_000
    shuffled_check: bool = True


@dataclass
class RunOutput:
    prices: pd.DataFrame                       # prices over the evaluation period
    results: dict[str, BacktestResult]
    eval_start: pd.Timestamp
    notes: list[str] = field(default_factory=list)


def run_all(df: pd.DataFrame, s: Settings) -> RunOutput:
    notes: list[str] = []
    positions: dict[str, pd.Series] = {
        "buy_and_hold": strategies.buy_and_hold(df),
        f"ma_cross_{s.ma_fast}_{s.ma_slow}": strategies.ma_crossover(df, s.ma_fast, s.ma_slow),
        f"mean_rev_{s.mr_lookback}_z{s.mr_entry_z:g}": strategies.mean_reversion(
            df, s.mr_lookback, s.mr_entry_z
        ),
    }

    cut = 0
    if s.use_ml:
        # Shrink the windows when there is little data (e.g. Yahoo's 60 days).
        train = min(s.ml_train_bars, len(df) // 2)
        test = max(200, min(s.ml_test_bars, len(df) // 10))
        if train < s.ml_train_bars:
            notes.append(
                f"Only {len(df):,} bars: ML trained on {train:,} bars instead of "
                f"{s.ml_train_bars:,}. Treat ML results as unreliable."
            )
        kw = dict(horizon=s.ml_horizon, train_bars=train, test_bars=test, threshold=s.ml_threshold)
        positions["ml_gbm"], _ = ml.walk_forward(df, **kw)
        if s.shuffled_check:
            positions["ml_SHUFFLED_check"], _ = ml.walk_forward(df, shuffle_labels=True, **kw)
        # Judge every strategy on the same out-of-sample period only.
        cut = train

    df = df.iloc[cut:]
    results = {
        name: run_backtest(df["close"], pos.iloc[cut:], s.cost_bps) for name, pos in positions.items()
    }
    return RunOutput(prices=df, results=results, eval_start=df.index[0], notes=notes)
