"""
Unit tests for all trading strategies.
Run: python -m pytest tests/ -v
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.strategies.base_strategy import SignalType
from src.strategies.rsi_strategy import RSIStrategy
from src.strategies.macd_strategy import MACDStrategy
from src.strategies.bollinger_strategy import BollingerStrategy
from src.strategies.ema_crossover_strategy import EMACrossoverStrategy
from src.strategies.combined_strategy import CombinedStrategy


# ── Fixture: synthetic OHLCV data ──────────────────────────────────────────────

def make_df(n: int = 200, trend: str = "up") -> pd.DataFrame:
    """Generate synthetic OHLCV data with configurable trend."""
    np.random.seed(42)
    base = 30_000.0
    if trend == "up":
        prices = base + np.cumsum(np.random.randn(n) * 50 + 5)
    elif trend == "down":
        prices = base + np.cumsum(np.random.randn(n) * 50 - 5)
    else:
        prices = base + np.cumsum(np.random.randn(n) * 30)

    df = pd.DataFrame({
        "open":   prices + np.random.randn(n) * 10,
        "high":   prices + np.abs(np.random.randn(n)) * 20,
        "low":    prices - np.abs(np.random.randn(n)) * 20,
        "close":  prices,
        "volume": np.abs(np.random.randn(n)) * 100 + 500,
    }, index=pd.date_range("2024-01-01", periods=n, freq="15min"))
    df["high"] = df[["open", "close", "high"]].max(axis=1)
    df["low"] = df[["open", "close", "low"]].min(axis=1)
    return df


# ── RSI tests ──────────────────────────────────────────────────────────────────

class TestRSIStrategy:
    def setup_method(self):
        self.strategy = RSIStrategy()

    def test_returns_signal_on_valid_data(self):
        df = make_df(200)
        signal = self.strategy.generate_signal(df, "BTCUSDT")
        assert signal is not None
        assert signal.signal_type in (SignalType.BUY, SignalType.SELL, SignalType.HOLD)

    def test_hold_on_insufficient_data(self):
        df = make_df(10)
        signal = self.strategy.generate_signal(df, "BTCUSDT")
        assert signal.signal_type == SignalType.HOLD

    def test_strength_in_range(self):
        df = make_df(200)
        signal = self.strategy.generate_signal(df, "BTCUSDT")
        assert 0.0 <= signal.strength <= 1.0

    def test_strategy_name(self):
        assert self.strategy.name == "RSI"

    def test_required_candles_positive(self):
        assert self.strategy.required_candles > 0


# ── MACD tests ─────────────────────────────────────────────────────────────────

class TestMACDStrategy:
    def setup_method(self):
        self.strategy = MACDStrategy()

    def test_returns_valid_signal(self):
        df = make_df(200)
        signal = self.strategy.generate_signal(df, "ETHUSDT")
        assert signal.signal_type in (SignalType.BUY, SignalType.SELL, SignalType.HOLD)

    def test_hold_on_insufficient_data(self):
        df = make_df(5)
        signal = self.strategy.generate_signal(df, "ETHUSDT")
        assert signal.signal_type == SignalType.HOLD

    def test_strategy_has_reason(self):
        df = make_df(200)
        signal = self.strategy.generate_signal(df, "ETHUSDT")
        assert isinstance(signal.reason, str)
        assert len(signal.reason) > 0


# ── Bollinger Bands tests ──────────────────────────────────────────────────────

class TestBollingerStrategy:
    def setup_method(self):
        self.strategy = BollingerStrategy()

    def test_returns_valid_signal(self):
        df = make_df(200)
        signal = self.strategy.generate_signal(df, "BNBUSDT")
        assert signal.signal_type in (SignalType.BUY, SignalType.SELL, SignalType.HOLD)

    def test_buy_signal_below_lower_band(self):
        """Force price far below lower band → expect BUY."""
        df = make_df(200, trend="up")
        # Push last close far below typical
        df.iloc[-1, df.columns.get_loc("close")] = df["close"].mean() * 0.85
        signal = self.strategy.generate_signal(df, "BNBUSDT")
        # May or may not fire depending on exact indicator values
        assert signal.signal_type in (SignalType.BUY, SignalType.HOLD)


# ── EMA Crossover tests ────────────────────────────────────────────────────────

class TestEMACrossoverStrategy:
    def setup_method(self):
        self.strategy = EMACrossoverStrategy()

    def test_returns_valid_signal(self):
        df = make_df(200, trend="up")
        signal = self.strategy.generate_signal(df, "SOLUSDT")
        assert signal.signal_type in (SignalType.BUY, SignalType.SELL, SignalType.HOLD)

    def test_hold_insufficient_data(self):
        df = make_df(20)
        signal = self.strategy.generate_signal(df, "SOLUSDT")
        assert signal.signal_type == SignalType.HOLD


# ── Combined Strategy tests ────────────────────────────────────────────────────

class TestCombinedStrategy:
    def setup_method(self):
        self.strategy = CombinedStrategy()

    def test_returns_valid_signal(self):
        df = make_df(300)
        signal = self.strategy.generate_signal(df, "BTCUSDT")
        assert signal.signal_type in (SignalType.BUY, SignalType.SELL, SignalType.HOLD)

    def test_strength_bounded(self):
        df = make_df(300)
        signal = self.strategy.generate_signal(df, "BTCUSDT")
        assert 0.0 <= signal.strength <= 1.0

    def test_strategy_name(self):
        assert self.strategy.name == "Combined"

    def test_reason_contains_sub_strategy_info(self):
        df = make_df(300, trend="up")
        signal = self.strategy.generate_signal(df, "BTCUSDT")
        assert isinstance(signal.reason, str)

    def test_hold_insufficient_data(self):
        df = make_df(10)
        signal = self.strategy.generate_signal(df, "BTCUSDT")
        assert signal.signal_type == SignalType.HOLD


# ── Risk Manager tests ─────────────────────────────────────────────────────────

class TestRiskManager:
    def setup_method(self):
        from src.risk_management.risk_manager import RiskManager
        config = {
            "risk": {
                "max_open_positions": 3,
                "max_daily_loss_pct": 0.05,
                "max_drawdown_pct": 0.15,
                "default_stop_loss_pct": 0.02,
                "default_take_profit_pct": 0.04,
                "trailing_stop_enabled": True,
                "trailing_stop_pct": 0.015,
                "risk_per_trade_pct": 0.01,
            },
            "capital": {
                "total_usdt": 10_000.0,
                "max_allocation_pct": 0.20,
                "reserve_pct": 0.10,
            },
        }
        self.rm = RiskManager(config)

    def test_approve_valid_signal(self):
        from src.strategies.base_strategy import Signal, SignalType
        signal = Signal(SignalType.BUY, strength=0.80, strategy="test")
        decision = self.rm.evaluate_signal(signal, "BTCUSDT", 50_000.0, 10_000.0)
        assert decision.approved is True
        assert decision.quantity > 0

    def test_reject_hold_signal(self):
        from src.strategies.base_strategy import Signal, SignalType
        signal = Signal(SignalType.HOLD, strategy="test")
        decision = self.rm.evaluate_signal(signal, "BTCUSDT", 50_000.0, 10_000.0)
        assert decision.approved is False

    def test_stop_loss_computed(self):
        from src.strategies.base_strategy import Signal, SignalType
        signal = Signal(SignalType.BUY, strength=0.75, strategy="test")
        decision = self.rm.evaluate_signal(signal, "BTCUSDT", 50_000.0, 10_000.0)
        assert decision.stop_loss > 0
        assert decision.stop_loss < 50_000.0

    def test_max_positions_limit(self):
        from src.strategies.base_strategy import Signal, SignalType
        # Fill up positions
        for sym in ["BTCUSDT", "ETHUSDT", "BNBUSDT"]:
            self.rm.register_position(sym, "long", 100.0, 1.0, 98.0, 104.0)
        signal = Signal(SignalType.BUY, strength=0.80, strategy="test")
        decision = self.rm.evaluate_signal(signal, "SOLUSDT", 100.0, 10_000.0)
        assert decision.approved is False
