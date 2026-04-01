"""
Main Trading Bot Orchestrator.

Coordinates:
  - Market data service
  - Strategy signal generation
  - Risk management approval
  - Order execution
  - Position monitoring
  - Database persistence
  - Notification dispatch
"""
from __future__ import annotations

import asyncio
import time
from typing import Optional

import yaml
from dotenv import load_dotenv

from src.data.database import Database
from src.data.market_data import MarketDataService
from src.exchange.binance_client import BinanceClient, OrderSide
from src.exchange.websocket_manager import WebSocketManager
from src.risk_management.risk_manager import RiskManager
from src.strategies.base_strategy import BaseStrategy, SignalType
from src.strategies.bollinger_strategy import BollingerStrategy
from src.strategies.combined_strategy import CombinedStrategy
from src.strategies.ema_crossover_strategy import EMACrossoverStrategy
from src.strategies.grid_strategy import GridStrategy
from src.strategies.macd_strategy import MACDStrategy
from src.strategies.rsi_strategy import RSIStrategy
from src.utils.helpers import format_pct, format_usdt
from src.utils.logger import get_logger

load_dotenv()
logger = get_logger("TradingBot")


STRATEGY_MAP: dict[str, type[BaseStrategy]] = {
    "rsi": RSIStrategy,
    "macd": MACDStrategy,
    "bollinger_bands": BollingerStrategy,
    "ema_crossover": EMACrossoverStrategy,
    "grid": GridStrategy,
    "combined": CombinedStrategy,
}


class TradingBot:
    """
    The main bot. Call `start()` to run in live/paper mode.
    """

    def __init__(self, config_path: str = "config/config.yaml", strategies_path: str = "config/strategies.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        with open(strategies_path) as f:
            self.strategy_config = yaml.safe_load(f)

        self.symbols: list[str] = self.config["symbols"]
        self.mode: str = self.config["bot"]["mode"]
        self.paper_mode = self.mode != "live"
        self.use_testnet: bool = self.config["bot"].get("use_testnet", True)
        self.primary_tf: str = self.config["timeframes"]["primary"]
        self.secondary_tf: str = self.config["timeframes"]["secondary"]

        # Core components
        self._client = BinanceClient(paper_mode=self.paper_mode, use_testnet=self.use_testnet)
        self._market_data = MarketDataService(self._client)
        self._risk_manager = RiskManager(self.config)
        self._db = Database()
        self._ws_manager = WebSocketManager(use_testnet=self.use_testnet)

        # Strategy instances per symbol
        default_strat_name = self.config.get("default_strategy", "combined")
        strat_cls = STRATEGY_MAP.get(default_strat_name, CombinedStrategy)
        strat_params = self.strategy_config["strategies"].get(default_strat_name, {})
        self._strategies: dict[str, BaseStrategy] = {
            sym: strat_cls(strat_params) for sym in self.symbols
        }

        # Per-symbol open trade IDs (DB record IDs)
        self._active_trade_ids: dict[str, int] = {}
        self._running = False
        self._iteration = 0

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Entry point — runs the event loop."""
        logger.info(
            f"[bold green]ThierryBot-Pro[/bold green] starting | "
            f"mode={self.mode.upper()} | symbols={self.symbols}"
        )
        self._client.connect()
        self._market_data.preload(self.symbols, [self.primary_tf, self.secondary_tf])

        self._running = True
        asyncio.run(self._async_main())

    async def _async_main(self) -> None:
        # Start WebSocket streams
        for sym in self.symbols:
            self._ws_manager.subscribe_kline(sym, self.primary_tf, self._on_kline)
            self._ws_manager.subscribe_mini_ticker(sym, self._on_mini_ticker)

        ws_task = asyncio.create_task(self._ws_manager.start())
        loop_task = asyncio.create_task(self._trading_loop())
        monitor_task = asyncio.create_task(self._position_monitor_loop())

        try:
            await asyncio.gather(ws_task, loop_task, monitor_task)
        except asyncio.CancelledError:
            logger.info("Bot shutting down…")
        finally:
            await self._ws_manager.stop()

    async def stop(self) -> None:
        self._running = False
        await self._ws_manager.stop()
        logger.info("Bot stopped.")

    # ── Main trading loop ──────────────────────────────────────────────────────

    async def _trading_loop(self) -> None:
        interval = self._timeframe_to_seconds(self.primary_tf)
        while self._running:
            self._iteration += 1
            logger.info(f"── Trading cycle #{self._iteration} ──")

            for symbol in self.symbols:
                try:
                    await self._process_symbol(symbol)
                except Exception as exc:
                    logger.error(f"Error processing {symbol}: {exc}", exc_info=True)

            await self._save_equity_snapshot()
            await asyncio.sleep(interval)

    async def _process_symbol(self, symbol: str) -> None:
        df = self._market_data.get_ohlcv(symbol, self.primary_tf)
        if df.empty or len(df) < 60:
            logger.warning(f"{symbol}: insufficient data ({len(df)} candles)")
            return

        strategy = self._strategies[symbol]
        signal = strategy.generate_signal(df, symbol)

        current_price = float(df["close"].iloc[-1])
        available_balance = self._client.get_balance("USDT")

        # Log signal
        self._db.log_signal(
            symbol=symbol,
            timeframe=self.primary_tf,
            strategy=strategy.name,
            signal_type=signal.signal_type.value,
            strength=signal.strength,
            reason=signal.reason,
            acted_on=False,
        )

        logger.info(f"{symbol} | {signal}")

        # Close existing position if SELL signal and we hold
        if signal.signal_type == SignalType.SELL and symbol in self._risk_manager.open_positions:
            await self._close_position(symbol, current_price, "strategy_signal")
            return

        # Open new position on BUY signal
        if signal.signal_type == SignalType.BUY and symbol not in self._risk_manager.open_positions:
            decision = self._risk_manager.evaluate_signal(signal, symbol, current_price, available_balance)
            if decision.approved:
                await self._open_position(symbol, signal, decision, current_price)

    # ── Position management ────────────────────────────────────────────────────

    async def _open_position(self, symbol: str, signal, decision, current_price: float) -> None:
        logger.info(
            f"Opening {signal.signal_type.value} position: {symbol} "
            f"qty={decision.quantity:.6f} @ ~{current_price:.4f} "
            f"SL={decision.stop_loss:.4f} TP={decision.take_profit:.4f}"
        )
        try:
            order = self._client.place_market_order(symbol, OrderSide.BUY, decision.quantity)
            fill_price = current_price  # For paper trades use market price

            pos = self._risk_manager.register_position(
                symbol=symbol,
                side="long",
                entry_price=fill_price,
                quantity=decision.quantity,
                stop_loss=decision.stop_loss,
                take_profit=decision.take_profit,
                order_id=order.order_id,
            )

            trade_id = self._db.open_trade(
                symbol=symbol,
                side="BUY",
                entry_price=fill_price,
                quantity=decision.quantity,
                strategy=self._strategies[symbol].name,
                order_id=order.order_id,
                is_paper=self.paper_mode,
            )
            self._active_trade_ids[symbol] = trade_id

            logger.info(f"Position opened: {symbol} trade_id={trade_id}")

        except Exception as exc:
            logger.error(f"Failed to open position {symbol}: {exc}")

    async def _close_position(self, symbol: str, current_price: float, reason: str) -> None:
        pos = self._risk_manager.open_positions.get(symbol)
        if pos is None:
            return

        logger.info(f"Closing position: {symbol} @ {current_price:.4f} | reason={reason}")
        try:
            order = self._client.place_market_order(symbol, OrderSide.SELL, pos.quantity)
            pnl = self._risk_manager.close_position(symbol, current_price)

            trade_id = self._active_trade_ids.pop(symbol, None)
            if trade_id:
                self._db.close_trade(trade_id, current_price, pnl, reason)

            logger.info(
                f"Position closed: {symbol} PnL={format_usdt(pnl)} "
                f"({format_pct(pnl / pos.cost)}) | {reason}"
            )
        except Exception as exc:
            logger.error(f"Failed to close position {symbol}: {exc}")

    # ── Position monitor (exit conditions) ────────────────────────────────────

    async def _position_monitor_loop(self) -> None:
        """Check SL/TP/trailing every 10 seconds."""
        while self._running:
            for symbol in list(self._risk_manager.open_positions.keys()):
                try:
                    current_price = self._client.get_ticker_price(symbol)
                    exit_reason = self._risk_manager.check_exits(symbol, current_price)
                    if exit_reason:
                        await self._close_position(symbol, current_price, exit_reason)
                except Exception as exc:
                    logger.error(f"Monitor error {symbol}: {exc}")
            await asyncio.sleep(10)

    # ── WebSocket callbacks ────────────────────────────────────────────────────

    async def _on_kline(self, event_type: str, symbol: str, data: dict) -> None:
        if event_type != "kline":
            return
        k = data.get("k", {})
        if k.get("x"):  # Candle closed
            self._market_data.update_last_candle(symbol, k["i"], k)

    async def _on_mini_ticker(self, event_type: str, symbol: str, data: dict) -> None:
        pass  # Could use for price alerts

    # ── Helpers ────────────────────────────────────────────────────────────────

    async def _save_equity_snapshot(self) -> None:
        summary = self._risk_manager.portfolio_summary()
        self._db.save_equity_snapshot(
            equity=summary["equity"],
            daily_pnl=summary["daily_pnl"],
            open_positions=summary["open_positions"],
            drawdown_pct=summary["drawdown_pct"],
        )

    @staticmethod
    def _timeframe_to_seconds(tf: str) -> int:
        mapping = {"1m": 60, "3m": 180, "5m": 300, "15m": 900,
                   "30m": 1800, "1h": 3600, "4h": 14400}
        return mapping.get(tf, 900)

    def print_status(self) -> None:
        """Print portfolio status to console."""
        from rich.table import Table
        from rich.console import Console
        con = Console()
        summary = self._risk_manager.portfolio_summary()
        stats = self._db.get_performance_stats()

        con.rule("[bold cyan]Portfolio Status[/bold cyan]")
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("Metric")
        table.add_column("Value")
        table.add_row("Equity", format_usdt(summary["equity"]))
        table.add_row("Daily PnL", format_usdt(summary["daily_pnl"]))
        table.add_row("Drawdown", format_pct(summary["drawdown_pct"]))
        table.add_row("Open Positions", str(summary["open_positions"]))
        if stats.get("total_trades", 0) > 0:
            table.add_row("Total Trades", str(stats["total_trades"]))
            table.add_row("Win Rate", f"{stats['win_rate'] * 100:.1f}%")
            table.add_row("Profit Factor", f"{stats['profit_factor']:.2f}")
        con.print(table)
