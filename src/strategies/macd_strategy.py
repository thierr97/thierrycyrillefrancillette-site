"""
MACD Strategy with histogram momentum and zero-line cross filters.

Buy signals:
  - MACD line crosses above signal line (bullish crossover)
  - MACD histogram turning positive with increasing momentum
  - Zero-line cross from below

Sell signals:
  - MACD line crosses below signal line
  - Histogram momentum decelerating when above zero
  - Zero-line cross from above
"""
from __future__ import annotations

import pandas as pd
import ta

from src.strategies.base_strategy import BaseStrategy, Signal, SignalType
from src.utils.logger import get_logger

logger = get_logger("MACDStrategy")


class MACDStrategy(BaseStrategy):

    DEFAULT_PARAMS = {
        "fast_period": 12,
        "slow_period": 26,
        "signal_period": 9,
        "histogram_threshold": 0.0,
    }

    def __init__(self, params: dict | None = None):
        super().__init__({**self.DEFAULT_PARAMS, **(params or {})})

    @property
    def name(self) -> str:
        return "MACD"

    @property
    def required_candles(self) -> int:
        return self.params["slow_period"] + self.params["signal_period"] + 10

    def generate_signal(self, df: pd.DataFrame, symbol: str) -> Signal:
        if not self.validate_df(df):
            return Signal(SignalType.HOLD, reason="Insufficient data", strategy=self.name)

        df = df.copy()
        macd_ind = ta.trend.MACD(
            df["close"],
            window_fast=self.params["fast_period"],
            window_slow=self.params["slow_period"],
            window_sign=self.params["signal_period"],
        )
        df["macd"] = macd_ind.macd()
        df["macd_signal"] = macd_ind.macd_signal()
        df["macd_hist"] = macd_ind.macd_diff()
        df.dropna(inplace=True)

        if len(df) < 3:
            return Signal(SignalType.HOLD, reason="Not enough MACD values", strategy=self.name)

        macd_now = df["macd"].iloc[-1]
        macd_prev = df["macd"].iloc[-2]
        sig_now = df["macd_signal"].iloc[-1]
        sig_prev = df["macd_signal"].iloc[-2]
        hist_now = df["macd_hist"].iloc[-1]
        hist_prev = df["macd_hist"].iloc[-2]
        hist_prev2 = df["macd_hist"].iloc[-3]
        price_now = df["close"].iloc[-1]

        # ── Bullish crossover ──────────────────────────────────────────────────
        if macd_prev < sig_prev and macd_now > sig_now:
            strength = self._crossover_strength(df, bullish=True)
            # Extra confirmation: crossover below zero is stronger (oversold)
            if macd_now < 0:
                strength = min(0.95, strength + 0.10)
            return Signal(
                SignalType.BUY,
                strength=strength,
                price=price_now,
                reason=f"MACD bullish crossover (hist={hist_now:.4f})",
                strategy=self.name,
            )

        # ── Bearish crossover ──────────────────────────────────────────────────
        if macd_prev > sig_prev and macd_now < sig_now:
            strength = self._crossover_strength(df, bullish=False)
            if macd_now > 0:
                strength = min(0.95, strength + 0.10)
            return Signal(
                SignalType.SELL,
                strength=strength,
                price=price_now,
                reason=f"MACD bearish crossover (hist={hist_now:.4f})",
                strategy=self.name,
            )

        # ── Zero-line cross ────────────────────────────────────────────────────
        if macd_prev < 0 < macd_now:
            return Signal(
                SignalType.BUY,
                strength=0.60,
                price=price_now,
                reason="MACD zero-line bullish cross",
                strategy=self.name,
            )
        if macd_prev > 0 > macd_now:
            return Signal(
                SignalType.SELL,
                strength=0.60,
                price=price_now,
                reason="MACD zero-line bearish cross",
                strategy=self.name,
            )

        # ── Histogram momentum ─────────────────────────────────────────────────
        if hist_now > 0 and hist_now > hist_prev > hist_prev2:
            return Signal(SignalType.BUY, strength=0.45,
                          reason="MACD histogram accelerating up", strategy=self.name)

        if hist_now < 0 and hist_now < hist_prev < hist_prev2:
            return Signal(SignalType.SELL, strength=0.45,
                          reason="MACD histogram accelerating down", strategy=self.name)

        return Signal(SignalType.HOLD, reason=f"MACD neutral (hist={hist_now:.4f})", strategy=self.name)

    def _crossover_strength(self, df: pd.DataFrame, bullish: bool) -> float:
        """Score 0.5-0.85 based on histogram magnitude at crossover."""
        hist = df["macd_hist"].iloc[-1]
        magnitude = abs(hist)
        # Normalise against recent histogram range
        hist_range = df["macd_hist"].abs().tail(20).max()
        if hist_range == 0:
            return 0.60
        norm = min(magnitude / hist_range, 1.0)
        return round(0.55 + norm * 0.30, 2)
