"""
Risk Management Engine.

Responsibilities:
  - Position sizing (Kelly Criterion, fixed-fraction)
  - Dynamic stop-loss / take-profit computation
  - Trailing stop management
  - Daily drawdown & loss limits
  - Max concurrent positions enforcement
  - Trade approval / rejection
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Optional

from src.strategies.base_strategy import Signal, SignalType
from src.utils.helpers import format_pct, format_usdt
from src.utils.logger import get_logger

logger = get_logger("RiskManager")


@dataclass
class Position:
    symbol: str
    side: str                  # "long" | "short"
    entry_price: float
    quantity: float
    stop_loss: float
    take_profit: float
    trailing_stop_pct: float
    highest_price: float       # For trailing stop (long)
    lowest_price: float        # For trailing stop (short)
    opened_at: float = field(default_factory=time.time)
    order_id: str = ""

    @property
    def cost(self) -> float:
        return self.entry_price * self.quantity

    @property
    def current_stop(self) -> float:
        """Trailing stop based on highest seen price."""
        if self.side == "long":
            return self.highest_price * (1 - self.trailing_stop_pct)
        return self.lowest_price * (1 + self.trailing_stop_pct)

    def unrealised_pnl(self, current_price: float) -> float:
        if self.side == "long":
            return (current_price - self.entry_price) * self.quantity
        return (self.entry_price - current_price) * self.quantity

    def unrealised_pnl_pct(self, current_price: float) -> float:
        return self.unrealised_pnl(current_price) / self.cost

    def update_trailing(self, current_price: float) -> None:
        if self.side == "long" and current_price > self.highest_price:
            self.highest_price = current_price
        elif self.side == "short" and current_price < self.lowest_price:
            self.lowest_price = current_price


@dataclass
class RiskDecision:
    approved: bool
    quantity: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    reason: str = ""


class RiskManager:
    """
    Central risk authority. Every trade must be approved here before execution.
    """

    def __init__(self, config: dict):
        risk_cfg = config.get("risk", {})
        cap_cfg = config.get("capital", {})

        self.total_capital = cap_cfg.get("total_usdt", 1000.0)
        self.max_allocation_pct = cap_cfg.get("max_allocation_pct", 0.20)
        self.reserve_pct = cap_cfg.get("reserve_pct", 0.10)

        self.max_open_positions = risk_cfg.get("max_open_positions", 5)
        self.max_daily_loss_pct = risk_cfg.get("max_daily_loss_pct", 0.03)
        self.max_drawdown_pct = risk_cfg.get("max_drawdown_pct", 0.10)
        self.default_sl_pct = risk_cfg.get("default_stop_loss_pct", 0.02)
        self.default_tp_pct = risk_cfg.get("default_take_profit_pct", 0.04)
        self.trailing_enabled = risk_cfg.get("trailing_stop_enabled", True)
        self.trailing_pct = risk_cfg.get("trailing_stop_pct", 0.015)
        self.risk_per_trade_pct = risk_cfg.get("risk_per_trade_pct", 0.01)

        self._open_positions: dict[str, Position] = {}  # symbol -> Position
        self._daily_pnl: float = 0.0
        self._peak_equity: float = self.total_capital
        self._current_equity: float = self.total_capital
        self._daily_reset_ts: float = self._next_midnight()
        self._trading_halted: bool = False

    # ── Trade approval ─────────────────────────────────────────────────────────

    def evaluate_signal(
        self,
        signal: Signal,
        symbol: str,
        current_price: float,
        available_balance: float,
    ) -> RiskDecision:
        """
        Decide whether to act on a signal and with what parameters.
        Returns a RiskDecision (approved/rejected + sizing + SL/TP).
        """
        self._maybe_reset_daily()

        if self._trading_halted:
            return RiskDecision(False, reason="Trading halted (daily/drawdown limit hit)")

        if signal.signal_type == SignalType.HOLD:
            return RiskDecision(False, reason="Signal is HOLD")

        # Max positions
        if len(self._open_positions) >= self.max_open_positions:
            return RiskDecision(False, reason=f"Max positions ({self.max_open_positions}) reached")

        # Already in this symbol?
        if symbol in self._open_positions:
            return RiskDecision(False, reason=f"Already have open position in {symbol}")

        # Drawdown guard
        drawdown = (self._peak_equity - self._current_equity) / self._peak_equity
        if drawdown >= self.max_drawdown_pct:
            self._trading_halted = True
            logger.warning(f"Max drawdown hit ({format_pct(drawdown)}). Trading halted!")
            return RiskDecision(False, reason="Max drawdown limit reached")

        # Daily loss guard
        daily_loss_pct = abs(self._daily_pnl) / self.total_capital if self._daily_pnl < 0 else 0
        if daily_loss_pct >= self.max_daily_loss_pct:
            self._trading_halted = True
            logger.warning(f"Daily loss limit hit ({format_pct(-daily_loss_pct)}). Trading halted!")
            return RiskDecision(False, reason="Daily loss limit reached")

        # ── Position sizing ────────────────────────────────────────────────────
        usable_capital = available_balance * (1 - self.reserve_pct)
        max_position_value = self.total_capital * self.max_allocation_pct

        # Kelly / fixed-fraction sizing based on signal strength
        position_value = self._kelly_position_size(signal.strength, usable_capital, max_position_value)

        quantity = position_value / current_price
        if quantity <= 0 or position_value < 10:
            return RiskDecision(False, reason="Position size too small (< $10)")

        # ── Stop-loss / Take-profit ────────────────────────────────────────────
        sl, tp = self._compute_sl_tp(signal, current_price)

        # Risk/reward check: TP must be at least 1.5× risk
        risk = abs(current_price - sl) / current_price
        reward = abs(tp - current_price) / current_price
        if reward < risk * 1.5:
            # Adjust TP to maintain R:R
            if signal.signal_type == SignalType.BUY:
                tp = current_price * (1 + risk * 2.0)
            else:
                tp = current_price * (1 - risk * 2.0)
            logger.debug(f"TP adjusted for R:R: {tp:.4f}")

        logger.info(
            f"Risk approved: {symbol} {signal.signal_type.value} "
            f"qty={quantity:.6f} val={format_usdt(position_value)} "
            f"SL={format_pct(-risk)} TP={format_pct(reward)}"
        )

        return RiskDecision(
            approved=True,
            quantity=quantity,
            stop_loss=sl,
            take_profit=tp,
            reason=f"Approved | size={format_usdt(position_value)} strength={signal.strength:.2f}",
        )

    # ── Position tracking ──────────────────────────────────────────────────────

    def register_position(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        quantity: float,
        stop_loss: float,
        take_profit: float,
        order_id: str = "",
    ) -> Position:
        pos = Position(
            symbol=symbol,
            side=side,
            entry_price=entry_price,
            quantity=quantity,
            stop_loss=stop_loss,
            take_profit=take_profit,
            trailing_stop_pct=self.trailing_pct,
            highest_price=entry_price,
            lowest_price=entry_price,
            order_id=order_id,
        )
        self._open_positions[symbol] = pos
        logger.info(f"Position opened: {symbol} {side} {quantity:.6f} @ {entry_price:.4f}")
        return pos

    def close_position(self, symbol: str, exit_price: float) -> float:
        """Remove position and update equity/PnL. Returns realised PnL."""
        pos = self._open_positions.pop(symbol, None)
        if pos is None:
            return 0.0

        pnl = pos.unrealised_pnl(exit_price)
        self._daily_pnl += pnl
        self._current_equity += pnl
        if self._current_equity > self._peak_equity:
            self._peak_equity = self._current_equity

        logger.info(
            f"Position closed: {symbol} exit={exit_price:.4f} "
            f"PnL={format_usdt(pnl)} ({format_pct(pnl / pos.cost)}) "
            f"Equity={format_usdt(self._current_equity)}"
        )
        return pnl

    def check_exits(self, symbol: str, current_price: float) -> str | None:
        """
        Check if an open position should be closed.
        Returns 'stop_loss' | 'take_profit' | 'trailing_stop' | None
        """
        pos = self._open_positions.get(symbol)
        if pos is None:
            return None

        pos.update_trailing(current_price)

        if pos.side == "long":
            if current_price <= pos.stop_loss:
                return "stop_loss"
            if current_price >= pos.take_profit:
                return "take_profit"
            if self.trailing_enabled and current_price <= pos.current_stop:
                return "trailing_stop"
        else:  # short
            if current_price >= pos.stop_loss:
                return "stop_loss"
            if current_price <= pos.take_profit:
                return "take_profit"
            if self.trailing_enabled and current_price >= pos.current_stop:
                return "trailing_stop"
        return None

    # ── Portfolio stats ────────────────────────────────────────────────────────

    def portfolio_summary(self) -> dict:
        drawdown = (self._peak_equity - self._current_equity) / self._peak_equity
        return {
            "equity": self._current_equity,
            "peak_equity": self._peak_equity,
            "daily_pnl": self._daily_pnl,
            "drawdown_pct": drawdown,
            "open_positions": len(self._open_positions),
            "trading_halted": self._trading_halted,
        }

    @property
    def open_positions(self) -> dict[str, Position]:
        return self._open_positions

    def resume_trading(self) -> None:
        """Manually resume after halt (admin action)."""
        self._trading_halted = False
        logger.info("Trading manually resumed.")

    # ── Internals ──────────────────────────────────────────────────────────────

    def _kelly_position_size(
        self, strength: float, available: float, max_value: float
    ) -> float:
        """
        Simplified Kelly fraction: f = strength * risk_per_trade_pct.
        Clamps to max_allocation_pct.
        """
        fraction = strength * self.risk_per_trade_pct * 10  # scale to reasonable size
        fraction = min(fraction, self.max_allocation_pct)
        return min(self.total_capital * fraction, available, max_value)

    def _compute_sl_tp(self, signal: Signal, price: float) -> tuple[float, float]:
        """Derive stop-loss and take-profit, preferring strategy suggestions."""
        if signal.stop_loss:
            sl = signal.stop_loss
        else:
            if signal.signal_type == SignalType.BUY:
                sl = price * (1 - self.default_sl_pct)
            else:
                sl = price * (1 + self.default_sl_pct)

        if signal.take_profit:
            tp = signal.take_profit
        else:
            if signal.signal_type == SignalType.BUY:
                tp = price * (1 + self.default_tp_pct)
            else:
                tp = price * (1 - self.default_tp_pct)

        return sl, tp

    @staticmethod
    def _next_midnight() -> float:
        import datetime
        now = datetime.datetime.utcnow()
        midnight = (now + datetime.timedelta(days=1)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        return midnight.timestamp()

    def _maybe_reset_daily(self) -> None:
        if time.time() >= self._daily_reset_ts:
            logger.info(f"Daily reset. PnL was {format_usdt(self._daily_pnl)}.")
            self._daily_pnl = 0.0
            self._trading_halted = False
            self._daily_reset_ts = self._next_midnight()
