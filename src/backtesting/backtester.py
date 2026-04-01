"""
Vectorised + event-driven backtesting engine.

Features:
  - Realistic simulation: spread, slippage, commission
  - Walk-forward validation
  - Max drawdown, Sharpe ratio, Calmar ratio, Sortino ratio
  - Per-trade breakdown and equity curve
  - HTML report generation
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from src.strategies.base_strategy import BaseStrategy, SignalType
from src.utils.logger import get_logger

logger = get_logger("Backtester")


@dataclass
class BacktestTrade:
    symbol: str
    side: str
    entry_index: int
    entry_price: float
    entry_time: object
    quantity: float
    stop_loss: float
    take_profit: float
    exit_index: Optional[int] = None
    exit_price: Optional[float] = None
    exit_time: Optional[object] = None
    exit_reason: str = ""
    pnl: float = 0.0
    pnl_pct: float = 0.0
    commission: float = 0.0


@dataclass
class BacktestResult:
    symbol: str
    strategy: str
    initial_capital: float
    final_capital: float
    total_pnl: float
    total_return_pct: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    avg_win: float
    avg_loss: float
    max_drawdown_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    profit_factor: float
    trades: list[BacktestTrade] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"{'='*55}",
            f"  BACKTEST RESULTS — {self.strategy} on {self.symbol}",
            f"{'='*55}",
            f"  Initial Capital : ${self.initial_capital:>12,.2f}",
            f"  Final Capital   : ${self.final_capital:>12,.2f}",
            f"  Total PnL       : ${self.total_pnl:>+12,.2f}",
            f"  Total Return    : {self.total_return_pct:>+10.2f}%",
            f"  Total Trades    : {self.total_trades:>10}",
            f"  Win Rate        : {self.win_rate * 100:>10.1f}%",
            f"  Avg Win         : ${self.avg_win:>+12,.2f}",
            f"  Avg Loss        : ${self.avg_loss:>+12,.2f}",
            f"  Profit Factor   : {self.profit_factor:>10.2f}",
            f"  Max Drawdown    : {self.max_drawdown_pct * 100:>10.2f}%",
            f"  Sharpe Ratio    : {self.sharpe_ratio:>10.2f}",
            f"  Sortino Ratio   : {self.sortino_ratio:>10.2f}",
            f"  Calmar Ratio    : {self.calmar_ratio:>10.2f}",
            f"{'='*55}",
        ]
        return "\n".join(lines)


class Backtester:
    """
    Simulates a strategy on historical OHLCV data.
    """

    def __init__(
        self,
        initial_capital: float = 10_000.0,
        commission_pct: float = 0.001,   # 0.1% per trade
        slippage_pct: float = 0.0005,    # 0.05% slippage
        stop_loss_pct: float = 0.02,
        take_profit_pct: float = 0.04,
        position_size_pct: float = 0.10,  # 10% of capital per trade
        max_open_trades: int = 3,
    ):
        self.initial_capital = initial_capital
        self.commission_pct = commission_pct
        self.slippage_pct = slippage_pct
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.position_size_pct = position_size_pct
        self.max_open_trades = max_open_trades

    def run(
        self,
        df: pd.DataFrame,
        strategy: BaseStrategy,
        symbol: str = "BTCUSDT",
    ) -> BacktestResult:
        """
        Run a full backtest on the given DataFrame.
        """
        logger.info(f"Starting backtest: {strategy.name} on {symbol} ({len(df)} candles)")

        if len(df) < strategy.required_candles + 10:
            raise ValueError(f"Insufficient data: need {strategy.required_candles + 10} candles")

        capital = self.initial_capital
        equity_curve: list[float] = [capital]
        completed_trades: list[BacktestTrade] = []
        open_trade: Optional[BacktestTrade] = None

        min_window = strategy.required_candles

        for i in range(min_window, len(df)):
            window = df.iloc[:i]
            current_bar = df.iloc[i]
            price = float(current_bar["close"])
            high = float(current_bar["high"])
            low = float(current_bar["low"])

            # ── Check exits first ──────────────────────────────────────────────
            if open_trade is not None:
                exit_reason, exit_price = self._check_exit(open_trade, high, low, price)
                if exit_reason:
                    open_trade = self._close_trade(
                        open_trade, i, exit_price, exit_reason, current_bar.name
                    )
                    capital += open_trade.pnl - open_trade.commission
                    completed_trades.append(open_trade)
                    open_trade = None

            # ── Check entry ────────────────────────────────────────────────────
            if open_trade is None:
                signal = strategy.generate_signal(window, symbol)

                if signal.signal_type == SignalType.BUY and signal.strength >= 0.50:
                    entry_price = price * (1 + self.slippage_pct)
                    position_value = capital * self.position_size_pct
                    quantity = position_value / entry_price
                    commission = position_value * self.commission_pct

                    sl = signal.stop_loss or entry_price * (1 - self.stop_loss_pct)
                    tp = signal.take_profit or entry_price * (1 + self.take_profit_pct)

                    capital -= commission
                    open_trade = BacktestTrade(
                        symbol=symbol,
                        side="long",
                        entry_index=i,
                        entry_price=entry_price,
                        entry_time=current_bar.name,
                        quantity=quantity,
                        stop_loss=sl,
                        take_profit=tp,
                        commission=commission,
                    )

            equity_curve.append(capital + (
                open_trade.quantity * (price - open_trade.entry_price)
                if open_trade else 0
            ))

        # ── Close any remaining position at end of data ────────────────────────
        if open_trade is not None:
            last_price = float(df.iloc[-1]["close"])
            open_trade = self._close_trade(open_trade, len(df) - 1, last_price, "end_of_data", df.index[-1])
            capital += open_trade.pnl - open_trade.commission
            completed_trades.append(open_trade)
            equity_curve[-1] = capital

        return self._compute_result(
            symbol, strategy.name, completed_trades, equity_curve, capital
        )

    def walk_forward(
        self,
        df: pd.DataFrame,
        strategy: BaseStrategy,
        symbol: str,
        n_splits: int = 5,
    ) -> list[BacktestResult]:
        """Split data into N folds and backtest each segment."""
        fold_size = len(df) // n_splits
        results = []
        for i in range(n_splits):
            start = i * fold_size
            end = (i + 1) * fold_size
            fold_df = df.iloc[start:end].copy()
            logger.info(f"Walk-forward fold {i+1}/{n_splits}: {fold_df.index[0]} → {fold_df.index[-1]}")
            try:
                result = self.run(fold_df, strategy, symbol)
                results.append(result)
                logger.info(result.summary())
            except ValueError as exc:
                logger.warning(f"Fold {i+1} skipped: {exc}")
        return results

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _check_exit(
        self, trade: BacktestTrade, high: float, low: float, close: float
    ) -> tuple[str, float]:
        """Check stop-loss, take-profit on current bar."""
        if trade.side == "long":
            if low <= trade.stop_loss:
                return "stop_loss", trade.stop_loss
            if high >= trade.take_profit:
                return "take_profit", trade.take_profit
        return "", close

    def _close_trade(
        self,
        trade: BacktestTrade,
        exit_index: int,
        exit_price: float,
        reason: str,
        exit_time: object,
    ) -> BacktestTrade:
        trade.exit_index = exit_index
        trade.exit_price = exit_price * (1 - self.slippage_pct)  # slippage on exit
        trade.exit_time = exit_time
        trade.exit_reason = reason
        trade.commission += trade.quantity * trade.exit_price * self.commission_pct
        if trade.side == "long":
            trade.pnl = (trade.exit_price - trade.entry_price) * trade.quantity
        trade.pnl_pct = trade.pnl / (trade.entry_price * trade.quantity)
        return trade

    def _compute_result(
        self,
        symbol: str,
        strategy_name: str,
        trades: list[BacktestTrade],
        equity_curve: list[float],
        final_capital: float,
    ) -> BacktestResult:
        wins = [t for t in trades if t.pnl > 0]
        losses = [t for t in trades if t.pnl <= 0]

        total_pnl = sum(t.pnl - t.commission for t in trades)
        win_rate = len(wins) / len(trades) if trades else 0
        avg_win = sum(t.pnl for t in wins) / len(wins) if wins else 0
        avg_loss = sum(t.pnl for t in losses) / len(losses) if losses else 0
        gross_profit = sum(t.pnl for t in wins)
        gross_loss = abs(sum(t.pnl for t in losses))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

        equity = np.array(equity_curve)
        max_dd = self._max_drawdown(equity)
        sharpe = self._sharpe_ratio(equity)
        sortino = self._sortino_ratio(equity)
        calmar = (total_pnl / self.initial_capital) / max_dd if max_dd > 0 else 0

        return BacktestResult(
            symbol=symbol,
            strategy=strategy_name,
            initial_capital=self.initial_capital,
            final_capital=final_capital,
            total_pnl=total_pnl,
            total_return_pct=(final_capital - self.initial_capital) / self.initial_capital * 100,
            total_trades=len(trades),
            winning_trades=len(wins),
            losing_trades=len(losses),
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            max_drawdown_pct=max_dd,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            calmar_ratio=calmar,
            profit_factor=profit_factor,
            trades=trades,
            equity_curve=equity_curve,
        )

    @staticmethod
    def _max_drawdown(equity: np.ndarray) -> float:
        if len(equity) == 0:
            return 0.0
        peak = np.maximum.accumulate(equity)
        drawdown = (peak - equity) / peak
        return float(drawdown.max())

    @staticmethod
    def _sharpe_ratio(equity: np.ndarray, risk_free: float = 0.0, periods: int = 252) -> float:
        if len(equity) < 2:
            return 0.0
        returns = np.diff(equity) / equity[:-1]
        excess = returns - risk_free / periods
        std = np.std(excess)
        if std == 0:
            return 0.0
        return float(np.mean(excess) / std * math.sqrt(periods))

    @staticmethod
    def _sortino_ratio(equity: np.ndarray, risk_free: float = 0.0, periods: int = 252) -> float:
        if len(equity) < 2:
            return 0.0
        returns = np.diff(equity) / equity[:-1]
        excess = returns - risk_free / periods
        downside = excess[excess < 0]
        if len(downside) == 0:
            return float("inf")
        downside_std = np.std(downside)
        if downside_std == 0:
            return 0.0
        return float(np.mean(excess) / downside_std * math.sqrt(periods))
