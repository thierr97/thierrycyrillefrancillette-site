"""
Async WebSocket manager for real-time Binance streams.
Subscribes to kline, ticker, and book-ticker streams.
Reconnects automatically on disconnection.
"""
from __future__ import annotations

import asyncio
import json
import time
from collections import defaultdict
from typing import Callable, Awaitable

import websockets
from websockets.exceptions import ConnectionClosedError, ConnectionClosedOK

from src.utils.logger import get_logger

logger = get_logger("WebSocketManager")

WS_BASE = "wss://stream.binance.com:9443/stream"
WS_TESTNET = "wss://testnet.binance.vision/stream"

# Callback type: async fn(event_type, symbol, data) -> None
Callback = Callable[[str, str, dict], Awaitable[None]]


class WebSocketManager:
    """
    Manages multiple Binance WebSocket streams with:
    - Automatic reconnection with exponential back-off
    - Multi-stream subscriptions via combined stream endpoint
    - Per-stream callbacks
    - Graceful shutdown
    """

    def __init__(self, use_testnet: bool = True):
        self._base_url = WS_TESTNET if use_testnet else WS_BASE
        self._subscriptions: dict[str, Callback] = {}  # stream_name -> callback
        self._ws: websockets.WebSocketClientProtocol | None = None
        self._running = False
        self._reconnect_delay = 1.0
        self._max_reconnect_delay = 60.0
        self._last_message_at: float = 0

        # Latest cached data
        self.latest_klines: dict[str, dict] = defaultdict(dict)
        self.latest_tickers: dict[str, dict] = {}
        self.latest_book: dict[str, dict] = {}

    # ── Public API ─────────────────────────────────────────────────────────────

    def subscribe_kline(self, symbol: str, interval: str, callback: Callback) -> None:
        stream = f"{symbol.lower()}@kline_{interval}"
        self._subscriptions[stream] = callback
        logger.debug(f"Subscribed kline stream: {stream}")

    def subscribe_ticker(self, symbol: str, callback: Callback) -> None:
        stream = f"{symbol.lower()}@ticker"
        self._subscriptions[stream] = callback

    def subscribe_book_ticker(self, symbol: str, callback: Callback) -> None:
        stream = f"{symbol.lower()}@bookTicker"
        self._subscriptions[stream] = callback

    def subscribe_mini_ticker(self, symbol: str, callback: Callback) -> None:
        stream = f"{symbol.lower()}@miniTicker"
        self._subscriptions[stream] = callback

    async def start(self) -> None:
        """Start the WebSocket loop (blocking coroutine)."""
        self._running = True
        while self._running:
            try:
                await self._connect_and_listen()
                self._reconnect_delay = 1.0  # Reset on clean disconnect
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning(f"WebSocket error: {exc}. Reconnecting in {self._reconnect_delay}s…")
                await asyncio.sleep(self._reconnect_delay)
                self._reconnect_delay = min(self._reconnect_delay * 2, self._max_reconnect_delay)

    async def stop(self) -> None:
        """Gracefully stop the WebSocket."""
        self._running = False
        if self._ws:
            await self._ws.close()
        logger.info("WebSocket stopped.")

    # ── Internal ───────────────────────────────────────────────────────────────

    async def _connect_and_listen(self) -> None:
        if not self._subscriptions:
            logger.warning("No streams subscribed. Waiting…")
            await asyncio.sleep(5)
            return

        streams = "/".join(self._subscriptions.keys())
        url = f"{self._base_url}?streams={streams}"
        logger.info(f"Connecting to {len(self._subscriptions)} stream(s)…")

        async with websockets.connect(url, ping_interval=20, ping_timeout=10) as ws:
            self._ws = ws
            self._last_message_at = time.time()
            logger.info("WebSocket connected.")

            async for raw_msg in ws:
                if not self._running:
                    break
                self._last_message_at = time.time()
                try:
                    msg = json.loads(raw_msg)
                    await self._dispatch(msg)
                except Exception as exc:
                    logger.debug(f"Message parse error: {exc}")

    async def _dispatch(self, msg: dict) -> None:
        stream_name = msg.get("stream", "")
        data = msg.get("data", msg)
        event_type = data.get("e", "unknown")

        # Cache latest values
        if event_type == "kline":
            symbol = data["s"]
            interval = data["k"]["i"]
            self.latest_klines[symbol][interval] = data["k"]
        elif event_type == "24hrTicker":
            self.latest_tickers[data["s"]] = data
        elif event_type == "bookTicker":
            self.latest_book[data["s"]] = data

        # Fire registered callback
        callback = self._subscriptions.get(stream_name)
        if callback:
            try:
                await callback(event_type, data.get("s", ""), data)
            except Exception as exc:
                logger.error(f"Callback error for {stream_name}: {exc}")

    @property
    def is_alive(self) -> bool:
        if not self._ws:
            return False
        elapsed = time.time() - self._last_message_at
        return self._running and elapsed < 60  # 60s timeout
