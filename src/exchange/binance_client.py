"""
Binance REST API client wrapper with retry logic, rate-limit awareness,
paper-trading simulation, and symbol info caching.
"""
from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from binance.client import Client
from binance.exceptions import BinanceAPIException, BinanceOrderException
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential

from src.utils.helpers import round_step_size, round_price
from src.utils.logger import get_logger

load_dotenv()
logger = get_logger("BinanceClient")


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP_LOSS_LIMIT = "STOP_LOSS_LIMIT"
    TAKE_PROFIT_LIMIT = "TAKE_PROFIT_LIMIT"
    OCO = "OCO"


class OrderStatus(str, Enum):
    NEW = "NEW"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELED = "CANCELED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


@dataclass
class SymbolInfo:
    symbol: str
    base_asset: str
    quote_asset: str
    step_size: float       # Minimum quantity increment
    tick_size: float       # Minimum price increment
    min_qty: float
    max_qty: float
    min_notional: float    # Minimum order value in USDT


@dataclass
class Order:
    symbol: str
    order_id: str
    client_order_id: str
    side: OrderSide
    order_type: OrderType
    status: OrderStatus
    price: float
    orig_qty: float
    executed_qty: float
    created_at: int        # Unix ms timestamp
    fills: list[dict] = field(default_factory=list)

    @property
    def avg_fill_price(self) -> float:
        if not self.fills:
            return self.price
        total_cost = sum(float(f["price"]) * float(f["qty"]) for f in self.fills)
        total_qty = sum(float(f["qty"]) for f in self.fills)
        return total_cost / total_qty if total_qty > 0 else self.price

    @property
    def is_filled(self) -> bool:
        return self.status == OrderStatus.FILLED


@dataclass
class PaperOrder:
    """Simulated order for paper trading."""
    symbol: str
    order_id: str
    side: OrderSide
    order_type: OrderType
    price: float
    orig_qty: float
    executed_qty: float = 0.0
    status: OrderStatus = OrderStatus.NEW
    created_at: int = field(default_factory=lambda: int(time.time() * 1000))
    fills: list[dict] = field(default_factory=list)

    @property
    def is_filled(self) -> bool:
        return self.status == OrderStatus.FILLED


class BinanceClient:
    """
    Wraps python-binance with:
    - Auto-retry on transient errors
    - Symbol info & precision caching
    - Paper-trading mode (no real orders)
    - Unified order interface
    """

    def __init__(
        self,
        api_key: str | None = None,
        secret_key: str | None = None,
        paper_mode: bool = True,
        use_testnet: bool = True,
    ):
        self.api_key = api_key or os.getenv("BINANCE_API_KEY", "")
        self.secret_key = secret_key or os.getenv("BINANCE_SECRET_KEY", "")
        self.paper_mode = paper_mode
        self.use_testnet = use_testnet

        self._client: Client | None = None
        self._symbol_cache: dict[str, SymbolInfo] = {}
        self._paper_orders: dict[str, PaperOrder] = {}
        self._paper_balance: dict[str, float] = {"USDT": 10_000.0}
        self._paper_order_counter = 0

    # ── Initialisation ─────────────────────────────────────────────────────────

    def connect(self) -> None:
        """Establish connection and load exchange info."""
        logger.info(f"Connecting to Binance {'TESTNET' if self.use_testnet else 'LIVE'} "
                    f"[mode={'PAPER' if self.paper_mode else 'LIVE'}]")
        try:
            self._client = Client(
                self.api_key,
                self.secret_key,
                testnet=self.use_testnet,
            )
            # Sync server time to avoid timestamp errors
            self._client.get_server_time()
            logger.info("Binance connection established.")
        except Exception as exc:
            logger.error(f"Failed to connect to Binance: {exc}")
            raise

    @property
    def client(self) -> Client:
        if self._client is None:
            raise RuntimeError("BinanceClient not connected. Call connect() first.")
        return self._client

    # ── Symbol info ────────────────────────────────────────────────────────────

    def get_symbol_info(self, symbol: str) -> SymbolInfo:
        if symbol in self._symbol_cache:
            return self._symbol_cache[symbol]

        info = self.client.get_symbol_info(symbol)
        if info is None:
            raise ValueError(f"Unknown symbol: {symbol}")

        filters = {f["filterType"]: f for f in info["filters"]}
        step_size = float(filters["LOT_SIZE"]["stepSize"])
        tick_size = float(filters["PRICE_FILTER"]["tickSize"])
        min_qty = float(filters["LOT_SIZE"]["minQty"])
        max_qty = float(filters["LOT_SIZE"]["maxQty"])
        min_notional = float(filters.get("MIN_NOTIONAL", {}).get("minNotional", 10.0))

        sym_info = SymbolInfo(
            symbol=symbol,
            base_asset=info["baseAsset"],
            quote_asset=info["quoteAsset"],
            step_size=step_size,
            tick_size=tick_size,
            min_qty=min_qty,
            max_qty=max_qty,
            min_notional=min_notional,
        )
        self._symbol_cache[symbol] = sym_info
        return sym_info

    # ── Market data ────────────────────────────────────────────────────────────

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=5))
    def get_klines(self, symbol: str, interval: str, limit: int = 500) -> list:
        return self.client.get_klines(symbol=symbol, interval=interval, limit=limit)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=5))
    def get_ticker_price(self, symbol: str) -> float:
        data = self.client.get_symbol_ticker(symbol=symbol)
        return float(data["price"])

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=5))
    def get_orderbook(self, symbol: str, limit: int = 10) -> dict:
        return self.client.get_order_book(symbol=symbol, limit=limit)

    # ── Account ────────────────────────────────────────────────────────────────

    def get_balance(self, asset: str = "USDT") -> float:
        if self.paper_mode:
            return self._paper_balance.get(asset, 0.0)
        account = self.client.get_account()
        for bal in account["balances"]:
            if bal["asset"] == asset:
                return float(bal["free"])
        return 0.0

    def get_all_balances(self) -> dict[str, float]:
        if self.paper_mode:
            return {k: v for k, v in self._paper_balance.items() if v > 0}
        account = self.client.get_account()
        return {
            b["asset"]: float(b["free"])
            for b in account["balances"]
            if float(b["free"]) > 0
        }

    # ── Orders ─────────────────────────────────────────────────────────────────

    def place_market_order(
        self, symbol: str, side: OrderSide, quantity: float
    ) -> Order | PaperOrder:
        info = self.get_symbol_info(symbol)
        qty = round_step_size(quantity, info.step_size)

        if qty < info.min_qty:
            raise ValueError(f"Quantity {qty} below minimum {info.min_qty} for {symbol}")

        if self.paper_mode:
            return self._paper_market_order(symbol, side, qty)

        try:
            raw = self.client.create_order(
                symbol=symbol,
                side=side.value,
                type=OrderType.MARKET.value,
                quantity=qty,
            )
            return self._parse_order(raw)
        except (BinanceAPIException, BinanceOrderException) as exc:
            logger.error(f"Market order failed {symbol} {side} {qty}: {exc}")
            raise

    def place_limit_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        price: float,
        time_in_force: str = "GTC",
    ) -> Order | PaperOrder:
        info = self.get_symbol_info(symbol)
        qty = round_step_size(quantity, info.step_size)
        px = round_price(price, info.tick_size)

        if self.paper_mode:
            return self._paper_limit_order(symbol, side, qty, px)

        try:
            raw = self.client.create_order(
                symbol=symbol,
                side=side.value,
                type=OrderType.LIMIT.value,
                timeInForce=time_in_force,
                quantity=qty,
                price=str(px),
            )
            return self._parse_order(raw)
        except (BinanceAPIException, BinanceOrderException) as exc:
            logger.error(f"Limit order failed {symbol} {side} {qty}@{px}: {exc}")
            raise

    def place_oco_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        price: float,
        stop_price: float,
        stop_limit_price: float,
    ) -> dict:
        """Place One-Cancels-the-Other order (take-profit + stop-loss)."""
        info = self.get_symbol_info(symbol)
        qty = round_step_size(quantity, info.step_size)
        px = round_price(price, info.tick_size)
        sp = round_price(stop_price, info.tick_size)
        slp = round_price(stop_limit_price, info.tick_size)

        if self.paper_mode:
            logger.info(f"[PAPER] OCO order: {symbol} {side} {qty} @ {px} | stop {sp}")
            return {"paper": True, "symbol": symbol, "qty": qty}

        try:
            return self.client.create_oco_order(
                symbol=symbol,
                side=side.value,
                quantity=qty,
                price=str(px),
                stopPrice=str(sp),
                stopLimitPrice=str(slp),
                stopLimitTimeInForce="GTC",
            )
        except (BinanceAPIException, BinanceOrderException) as exc:
            logger.error(f"OCO order failed {symbol}: {exc}")
            raise

    def cancel_order(self, symbol: str, order_id: str) -> bool:
        if self.paper_mode:
            if order_id in self._paper_orders:
                self._paper_orders[order_id].status = OrderStatus.CANCELED
            return True
        try:
            self.client.cancel_order(symbol=symbol, orderId=order_id)
            return True
        except BinanceAPIException as exc:
            logger.warning(f"Cancel order {order_id}: {exc}")
            return False

    def get_open_orders(self, symbol: str | None = None) -> list[dict]:
        if self.paper_mode:
            orders = [o for o in self._paper_orders.values() if o.status == OrderStatus.NEW]
            if symbol:
                orders = [o for o in orders if o.symbol == symbol]
            return [vars(o) for o in orders]
        return self.client.get_open_orders(symbol=symbol) if symbol else self.client.get_open_orders()

    # ── Paper trading internals ────────────────────────────────────────────────

    def _paper_market_order(self, symbol: str, side: OrderSide, qty: float) -> PaperOrder:
        price = self.get_ticker_price(symbol)
        self._paper_order_counter += 1
        order_id = f"PAPER-{self._paper_order_counter}"

        cost = price * qty
        info = self.get_symbol_info(symbol)
        base = info.base_asset
        quote = info.quote_asset

        if side == OrderSide.BUY:
            if self._paper_balance.get(quote, 0) < cost:
                raise ValueError(f"[PAPER] Insufficient {quote} balance")
            self._paper_balance[quote] = self._paper_balance.get(quote, 0) - cost
            self._paper_balance[base] = self._paper_balance.get(base, 0) + qty
        else:
            if self._paper_balance.get(base, 0) < qty:
                raise ValueError(f"[PAPER] Insufficient {base} balance")
            self._paper_balance[base] = self._paper_balance.get(base, 0) - qty
            self._paper_balance[quote] = self._paper_balance.get(quote, 0) + cost

        order = PaperOrder(
            symbol=symbol,
            order_id=order_id,
            side=side,
            order_type=OrderType.MARKET,
            price=price,
            orig_qty=qty,
            executed_qty=qty,
            status=OrderStatus.FILLED,
            fills=[{"price": str(price), "qty": str(qty), "commission": "0", "commissionAsset": quote}],
        )
        self._paper_orders[order_id] = order
        logger.info(f"[PAPER] {side.value} {qty} {symbol} @ {price:.4f} | "
                    f"Balance USDT: {self._paper_balance.get('USDT', 0):.2f}")
        return order

    def _paper_limit_order(self, symbol: str, side: OrderSide, qty: float, price: float) -> PaperOrder:
        self._paper_order_counter += 1
        order_id = f"PAPER-{self._paper_order_counter}"
        order = PaperOrder(
            symbol=symbol,
            order_id=order_id,
            side=side,
            order_type=OrderType.LIMIT,
            price=price,
            orig_qty=qty,
            status=OrderStatus.NEW,
        )
        self._paper_orders[order_id] = order
        logger.info(f"[PAPER] Limit {side.value} {qty} {symbol} @ {price:.4f}")
        return order

    # ── Parse helper ───────────────────────────────────────────────────────────

    @staticmethod
    def _parse_order(raw: dict) -> Order:
        return Order(
            symbol=raw["symbol"],
            order_id=str(raw["orderId"]),
            client_order_id=raw["clientOrderId"],
            side=OrderSide(raw["side"]),
            order_type=OrderType(raw["type"]),
            status=OrderStatus(raw["status"]),
            price=float(raw.get("price", 0) or 0),
            orig_qty=float(raw["origQty"]),
            executed_qty=float(raw["executedQty"]),
            created_at=raw["transactTime"],
            fills=raw.get("fills", []),
        )
