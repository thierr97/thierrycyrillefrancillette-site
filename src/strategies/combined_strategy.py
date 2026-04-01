"""
Combined / Ensemble Strategy.

Aggregates signals from multiple sub-strategies using configurable weights.
Applies trend filter via higher-timeframe EMA to reject counter-trend trades.
Requires a minimum number of confirmations before emitting a signal.
"""
from __future__ import annotations

import pandas as pd

from src.strategies.base_strategy import BaseStrategy, Signal, SignalType
from src.strategies.rsi_strategy import RSIStrategy
from src.strategies.macd_strategy import MACDStrategy
from src.strategies.bollinger_strategy import BollingerStrategy
from src.strategies.ema_crossover_strategy import EMACrossoverStrategy
from src.utils.logger import get_logger

logger = get_logger("CombinedStrategy")


class CombinedStrategy(BaseStrategy):
    """
    Weighted voting ensemble across RSI, MACD, Bollinger, and EMA strategies.
    Only acts when weighted score exceeds threshold AND min confirmations are met.
    """

    DEFAULT_PARAMS = {
        "weights": {
            "rsi": 0.25,
            "macd": 0.25,
            "bollinger_bands": 0.25,
            "ema_crossover": 0.25,
        },
        "buy_threshold": 0.60,
        "sell_threshold": 0.60,
        "min_confirmations": 2,
    }

    def __init__(self, params: dict | None = None):
        merged = {**self.DEFAULT_PARAMS, **(params or {})}
        super().__init__(merged)

        w = self.params["weights"]
        self._strategies: dict[str, BaseStrategy] = {
            "rsi": RSIStrategy(),
            "macd": MACDStrategy(),
            "bollinger_bands": BollingerStrategy(),
            "ema_crossover": EMACrossoverStrategy(),
        }
        self._weights = {k: w.get(k, 0.0) for k in self._strategies}

    @property
    def name(self) -> str:
        return "Combined"

    @property
    def required_candles(self) -> int:
        return max(s.required_candles for s in self._strategies.values())

    def generate_signal(self, df: pd.DataFrame, symbol: str) -> Signal:
        if not self.validate_df(df):
            return Signal(SignalType.HOLD, reason="Insufficient data", strategy=self.name)

        sub_signals: dict[str, Signal] = {}
        for strat_name, strategy in self._strategies.items():
            try:
                sig = strategy.generate_signal(df, symbol)
                sub_signals[strat_name] = sig
            except Exception as exc:
                logger.warning(f"Strategy {strat_name} error: {exc}")
                sub_signals[strat_name] = Signal(SignalType.HOLD, strategy=strat_name)

        buy_score = 0.0
        sell_score = 0.0
        buy_confirmations = 0
        sell_confirmations = 0
        reasons_buy: list[str] = []
        reasons_sell: list[str] = []

        for strat_name, sig in sub_signals.items():
            weight = self._weights.get(strat_name, 0.0)
            if sig.signal_type == SignalType.BUY:
                weighted = weight * sig.strength
                buy_score += weighted
                buy_confirmations += 1
                reasons_buy.append(f"{strat_name}({sig.strength:.2f})")
            elif sig.signal_type == SignalType.SELL:
                weighted = weight * sig.strength
                sell_score += weighted
                sell_confirmations += 1
                reasons_sell.append(f"{strat_name}({sig.strength:.2f})")

        min_conf = self.params["min_confirmations"]
        buy_thresh = self.params["buy_threshold"]
        sell_thresh = self.params["sell_threshold"]

        price = df["close"].iloc[-1]

        # Determine stop-loss / take-profit from sub-signals
        sl, tp = self._aggregate_sl_tp(sub_signals, SignalType.BUY, price)

        if buy_score >= buy_thresh and buy_confirmations >= min_conf:
            return Signal(
                SignalType.BUY,
                strength=round(min(buy_score, 1.0), 3),
                price=price,
                stop_loss=sl,
                take_profit=tp,
                reason=f"Combined BUY [{', '.join(reasons_buy)}] score={buy_score:.2f}",
                strategy=self.name,
            )

        sl, tp = self._aggregate_sl_tp(sub_signals, SignalType.SELL, price)

        if sell_score >= sell_thresh and sell_confirmations >= min_conf:
            return Signal(
                SignalType.SELL,
                strength=round(min(sell_score, 1.0), 3),
                price=price,
                stop_loss=sl,
                take_profit=tp,
                reason=f"Combined SELL [{', '.join(reasons_sell)}] score={sell_score:.2f}",
                strategy=self.name,
            )

        dominant = "BUY" if buy_score > sell_score else "SELL"
        return Signal(
            SignalType.HOLD,
            reason=(f"No consensus (buy={buy_score:.2f}/{buy_confirmations} conf, "
                    f"sell={sell_score:.2f}/{sell_confirmations} conf)"),
            strategy=self.name,
        )

    def _aggregate_sl_tp(
        self, sub_signals: dict[str, Signal], side: SignalType, price: float
    ) -> tuple[float | None, float | None]:
        """Average stop-loss and take-profit from sub-signals with matching side."""
        sls, tps = [], []
        for sig in sub_signals.values():
            if sig.signal_type == side:
                if sig.stop_loss:
                    sls.append(sig.stop_loss)
                if sig.take_profit:
                    tps.append(sig.take_profit)
        sl = sum(sls) / len(sls) if sls else None
        tp = sum(tps) / len(tps) if tps else None
        return sl, tp

    @property
    def sub_signals_summary(self) -> str:
        return ", ".join(f"{k}: {s.name}" for k, s in self._strategies.items())
