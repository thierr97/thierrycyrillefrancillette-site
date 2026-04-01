"""
EMA Crossover Strategy – trend-following with multiple EMA layers.

Uses three EMAs:
  - Fast EMA (9)  – short-term momentum
  - Slow EMA (21) – medium-term trend
  - Trend EMA (50) – macro trend filter

Signals only in the direction of the macro trend (Trend EMA slope).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import ta

from src.strategies.base_strategy import BaseStrategy, Signal, SignalType
from src.utils.logger import get_logger

logger = get_logger("EMACrossover")


class EMACrossoverStrategy(BaseStrategy):

    DEFAULT_PARAMS = {
        "fast_ema": 9,
        "slow_ema": 21,
        "trend_ema": 50,
        "slope_lookback": 5,
    }

    def __init__(self, params: dict | None = None):
        super().__init__({**self.DEFAULT_PARAMS, **(params or {})})

    @property
    def name(self) -> str:
        return "EMACrossover"

    @property
    def required_candles(self) -> int:
        return self.params["trend_ema"] + self.params["slope_lookback"] + 5

    def generate_signal(self, df: pd.DataFrame, symbol: str) -> Signal:
        if not self.validate_df(df):
            return Signal(SignalType.HOLD, reason="Insufficient data", strategy=self.name)

        df = df.copy()
        df["ema_fast"] = ta.trend.EMAIndicator(df["close"], window=self.params["fast_ema"]).ema_indicator()
        df["ema_slow"] = ta.trend.EMAIndicator(df["close"], window=self.params["slow_ema"]).ema_indicator()
        df["ema_trend"] = ta.trend.EMAIndicator(df["close"], window=self.params["trend_ema"]).ema_indicator()
        df.dropna(inplace=True)

        if len(df) < 3:
            return Signal(SignalType.HOLD, reason="Not enough EMA values", strategy=self.name)

        fast_now = df["ema_fast"].iloc[-1]
        fast_prev = df["ema_fast"].iloc[-2]
        slow_now = df["ema_slow"].iloc[-1]
        slow_prev = df["ema_slow"].iloc[-2]
        trend_now = df["ema_trend"].iloc[-1]
        price = df["close"].iloc[-1]

        # Trend direction from slope
        slope_lb = self.params["slope_lookback"]
        trend_slope = (trend_now - df["ema_trend"].iloc[-slope_lb]) / df["ema_trend"].iloc[-slope_lb]
        bullish_trend = trend_slope > 0
        bearish_trend = trend_slope < 0

        # ── Golden cross (fast crosses above slow) ────────────────────────────
        if fast_prev < slow_prev and fast_now > slow_now:
            if bullish_trend:
                strength = min(0.90, 0.65 + abs(trend_slope) * 10)
                return Signal(
                    SignalType.BUY,
                    strength=round(strength, 2),
                    price=price,
                    reason=f"Golden cross (fast > slow) | trend bullish slope={trend_slope:.4f}",
                    strategy=self.name,
                )
            else:
                # Cross against trend = weak signal
                return Signal(
                    SignalType.BUY,
                    strength=0.35,
                    price=price,
                    reason="Golden cross but bearish macro trend",
                    strategy=self.name,
                )

        # ── Death cross (fast crosses below slow) ─────────────────────────────
        if fast_prev > slow_prev and fast_now < slow_now:
            if bearish_trend:
                strength = min(0.90, 0.65 + abs(trend_slope) * 10)
                return Signal(
                    SignalType.SELL,
                    strength=round(strength, 2),
                    price=price,
                    reason=f"Death cross (fast < slow) | trend bearish slope={trend_slope:.4f}",
                    strategy=self.name,
                )
            else:
                return Signal(
                    SignalType.SELL,
                    strength=0.35,
                    price=price,
                    reason="Death cross but bullish macro trend",
                    strategy=self.name,
                )

        # ── Alignment strength ─────────────────────────────────────────────────
        if fast_now > slow_now > trend_now:
            return Signal(SignalType.BUY, strength=0.55,
                          reason="Full EMA stack bullish alignment", strategy=self.name)
        if fast_now < slow_now < trend_now:
            return Signal(SignalType.SELL, strength=0.55,
                          reason="Full EMA stack bearish alignment", strategy=self.name)

        return Signal(SignalType.HOLD, reason="EMA no clear direction", strategy=self.name)
