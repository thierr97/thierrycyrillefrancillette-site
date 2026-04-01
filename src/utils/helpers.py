"""
Utility helpers shared across the bot.
"""
from __future__ import annotations

import math
from decimal import Decimal, ROUND_DOWN
from typing import Any

import pandas as pd


# ── Precision helpers ──────────────────────────────────────────────────────────

def round_step_size(quantity: float, step_size: float) -> float:
    """Round a quantity down to the nearest allowed step size."""
    precision = int(round(-math.log(step_size, 10), 0))
    return float(Decimal(str(quantity)).quantize(Decimal(str(step_size)), rounding=ROUND_DOWN))


def round_price(price: float, tick_size: float) -> float:
    """Round a price to the nearest tick size."""
    return float(Decimal(str(price)).quantize(Decimal(str(tick_size)), rounding=ROUND_DOWN))


def pct_change(old: float, new: float) -> float:
    """Percentage change from old to new."""
    if old == 0:
        return 0.0
    return (new - old) / old


# ── DataFrame helpers ──────────────────────────────────────────────────────────

def klines_to_df(klines: list[list[Any]]) -> pd.DataFrame:
    """Convert raw Binance kline list to a clean DataFrame."""
    columns = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades",
        "taker_buy_base", "taker_buy_quote", "ignore",
    ]
    df = pd.DataFrame(klines, columns=columns)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms")
    for col in ["open", "high", "low", "close", "volume", "quote_volume",
                "taker_buy_base", "taker_buy_quote"]:
        df[col] = df[col].astype(float)
    df["trades"] = df["trades"].astype(int)
    df.set_index("open_time", inplace=True)
    return df


# ── Formatting ─────────────────────────────────────────────────────────────────

def format_usdt(value: float) -> str:
    return f"${value:,.2f}"


def format_pct(value: float) -> str:
    sign = "+" if value >= 0 else ""
    return f"{sign}{value * 100:.2f}%"


def format_qty(value: float, decimals: int = 6) -> str:
    return f"{value:.{decimals}f}"
