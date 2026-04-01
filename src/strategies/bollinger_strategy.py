"""
Bollinger Bands Strategy with squeeze detection and %B oscillator.

Buy signals:
  - Price touches or breaks below lower band (mean-reversion)
  - Band squeeze followed by expansion upward
  - %B crosses above 0.05 from below

Sell signals:
  - Price touches or breaks above upper band
  - %B crosses below 0.95 from above
  - Band squeeze followed by expansion downward
"""
from __future__ import annotations

import pandas as pd
import ta

from src.strategies.base_strategy import BaseStrategy, Signal, SignalType
from src.utils.logger import get_logger

logger = get_logger("BollingerStrategy")


class BollingerStrategy(BaseStrategy):

    DEFAULT_PARAMS = {
        "period": 20,
        "std_dev": 2.0,
        "squeeze_threshold": 0.10,   # Bandwidth % to identify squeeze
        "percent_b_low": 0.05,
        "percent_b_high": 0.95,
    }

    def __init__(self, params: dict | None = None):
        super().__init__({**self.DEFAULT_PARAMS, **(params or {})})

    @property
    def name(self) -> str:
        return "BollingerBands"

    @property
    def required_candles(self) -> int:
        return self.params["period"] * 2

    def generate_signal(self, df: pd.DataFrame, symbol: str) -> Signal:
        if not self.validate_df(df):
            return Signal(SignalType.HOLD, reason="Insufficient data", strategy=self.name)

        df = df.copy()
        bb = ta.volatility.BollingerBands(
            df["close"],
            window=self.params["period"],
            window_dev=self.params["std_dev"],
        )
        df["bb_upper"] = bb.bollinger_hband()
        df["bb_lower"] = bb.bollinger_lband()
        df["bb_mid"] = bb.bollinger_mavg()
        df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"]
        df["percent_b"] = (df["close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"])
        df.dropna(inplace=True)

        if len(df) < 3:
            return Signal(SignalType.HOLD, reason="Not enough BB values", strategy=self.name)

        price = df["close"].iloc[-1]
        upper = df["bb_upper"].iloc[-1]
        lower = df["bb_lower"].iloc[-1]
        mid = df["bb_mid"].iloc[-1]
        pct_b_now = df["percent_b"].iloc[-1]
        pct_b_prev = df["percent_b"].iloc[-2]
        width_now = df["bb_width"].iloc[-1]
        width_prev = df["bb_width"].iloc[-2]

        # Detect squeeze: bandwidth very low
        squeeze = width_now < self.params["squeeze_threshold"]
        expanding = width_now > width_prev

        # ── Price below lower band ─────────────────────────────────────────────
        if price <= lower:
            strength = 0.80 + min(0.15, (lower - price) / lower)
            return Signal(
                SignalType.BUY,
                strength=round(strength, 2),
                price=price,
                stop_loss=price * 0.98,
                take_profit=mid,
                reason=f"Price below lower BB ({price:.2f} < {lower:.2f})",
                strategy=self.name,
            )

        # ── Price above upper band ─────────────────────────────────────────────
        if price >= upper:
            strength = 0.80 + min(0.15, (price - upper) / upper)
            return Signal(
                SignalType.SELL,
                strength=round(strength, 2),
                price=price,
                stop_loss=price * 1.02,
                take_profit=mid,
                reason=f"Price above upper BB ({price:.2f} > {upper:.2f})",
                strategy=self.name,
            )

        # ── Squeeze breakout ───────────────────────────────────────────────────
        if squeeze and expanding:
            if pct_b_now > 0.5:
                return Signal(
                    SignalType.BUY,
                    strength=0.75,
                    price=price,
                    reason=f"BB squeeze breakout upward (width={width_now:.3f})",
                    strategy=self.name,
                )
            else:
                return Signal(
                    SignalType.SELL,
                    strength=0.75,
                    price=price,
                    reason=f"BB squeeze breakout downward (width={width_now:.3f})",
                    strategy=self.name,
                )

        # ── %B crossover signals ───────────────────────────────────────────────
        low_thresh = self.params["percent_b_low"]
        high_thresh = self.params["percent_b_high"]

        if pct_b_prev < low_thresh and pct_b_now >= low_thresh:
            return Signal(
                SignalType.BUY,
                strength=0.60,
                price=price,
                reason=f"%B crossed above {low_thresh} ({pct_b_now:.2f})",
                strategy=self.name,
            )
        if pct_b_prev > high_thresh and pct_b_now <= high_thresh:
            return Signal(
                SignalType.SELL,
                strength=0.60,
                price=price,
                reason=f"%B crossed below {high_thresh} ({pct_b_now:.2f})",
                strategy=self.name,
            )

        return Signal(SignalType.HOLD,
                      reason=f"BB neutral (%B={pct_b_now:.2f})", strategy=self.name)
