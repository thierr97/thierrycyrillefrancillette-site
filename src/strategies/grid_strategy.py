"""
Grid Trading Strategy – automatic buy-low/sell-high within a price range.

Divides a price range into N levels. Places buy orders below current price
and sell orders above it. Profits from oscillation in sideways markets.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from src.strategies.base_strategy import BaseStrategy, Signal, SignalType
from src.utils.logger import get_logger

logger = get_logger("GridStrategy")


@dataclass
class GridLevel:
    price: float
    side: str           # "buy" or "sell"
    order_id: Optional[str] = None
    filled: bool = False


class GridStrategy(BaseStrategy):
    """
    Creates a grid of limit orders within a configured price band.
    Re-places orders after they are filled (grid recycling).
    """

    DEFAULT_PARAMS = {
        "grid_levels": 10,
        "grid_spacing_pct": 0.005,   # 0.5% between levels
        "upper_limit_pct": 0.05,     # 5% above entry
        "lower_limit_pct": 0.05,     # 5% below entry
        "order_size_usdt": 20.0,
    }

    def __init__(self, params: dict | None = None):
        super().__init__({**self.DEFAULT_PARAMS, **(params or {})})
        self._grid: list[GridLevel] = []
        self._anchor_price: Optional[float] = None
        self._initialized = False

    @property
    def name(self) -> str:
        return "Grid"

    @property
    def required_candles(self) -> int:
        return 20

    def initialize_grid(self, current_price: float) -> list[GridLevel]:
        """Build the grid levels around the current price."""
        self._anchor_price = current_price
        n = self.params["grid_levels"]
        spacing = self.params["grid_spacing_pct"]
        upper = current_price * (1 + self.params["upper_limit_pct"])
        lower = current_price * (1 - self.params["lower_limit_pct"])

        step = (upper - lower) / n
        self._grid = []
        for i in range(n + 1):
            level_price = lower + i * step
            side = "buy" if level_price < current_price else "sell"
            self._grid.append(GridLevel(price=round(level_price, 4), side=side))

        self._initialized = True
        logger.info(f"Grid initialized: {n} levels, {lower:.2f}–{upper:.2f}, anchor={current_price:.2f}")
        return self._grid

    def generate_signal(self, df: pd.DataFrame, symbol: str) -> Signal:
        if not self.validate_df(df):
            return Signal(SignalType.HOLD, reason="Insufficient data", strategy=self.name)

        price = df["close"].iloc[-1]

        if not self._initialized:
            self.initialize_grid(price)
            return Signal(SignalType.HOLD, reason="Grid initialized", strategy=self.name)

        # Detect if price hit a grid level
        for level in self._grid:
            if level.filled:
                continue
            diff_pct = abs(price - level.price) / level.price
            if diff_pct < 0.001:  # Within 0.1% of level
                if level.side == "buy":
                    level.filled = True
                    return Signal(
                        SignalType.BUY,
                        strength=0.70,
                        price=level.price,
                        reason=f"Grid BUY level hit @ {level.price:.4f}",
                        strategy=self.name,
                    )
                else:
                    level.filled = True
                    return Signal(
                        SignalType.SELL,
                        strength=0.70,
                        price=level.price,
                        reason=f"Grid SELL level hit @ {level.price:.4f}",
                        strategy=self.name,
                    )

        # Check if price exited grid range — re-anchor
        upper = self._anchor_price * (1 + self.params["upper_limit_pct"])
        lower = self._anchor_price * (1 - self.params["lower_limit_pct"])
        if price > upper or price < lower:
            self.initialize_grid(price)
            return Signal(SignalType.HOLD, reason="Grid re-anchored (price out of range)", strategy=self.name)

        return Signal(SignalType.HOLD, reason="Grid: no level hit", strategy=self.name)

    @property
    def grid_levels(self) -> list[GridLevel]:
        return self._grid
