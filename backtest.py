#!/usr/bin/env python3
"""
Backtest runner — test any strategy on historical data.

Usage:
    python backtest.py --symbol BTCUSDT --strategy combined --days 90
    python backtest.py --symbol ETHUSDT --strategy rsi --walk-forward
    python backtest.py --all-strategies --symbol BTCUSDT
"""
from __future__ import annotations

import argparse
from dotenv import load_dotenv
from rich.console import Console

load_dotenv()
console = Console()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ThierryBot-Pro Backtester")
    parser.add_argument("--symbol", default="BTCUSDT", help="Trading pair")
    parser.add_argument("--strategy", default="combined",
                        choices=["rsi", "macd", "bollinger_bands", "ema_crossover", "grid", "combined"])
    parser.add_argument("--days", type=int, default=90, help="Historical days to backtest")
    parser.add_argument("--capital", type=float, default=10_000, help="Starting capital in USDT")
    parser.add_argument("--timeframe", default="15m", help="Candle timeframe")
    parser.add_argument("--walk-forward", action="store_true", help="Run walk-forward validation")
    parser.add_argument("--all-strategies", action="store_true", help="Compare all strategies")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from src.bot import STRATEGY_MAP
    from src.backtesting.backtester import Backtester
    from src.exchange.binance_client import BinanceClient
    from src.data.market_data import MarketDataService
    from src.utils.helpers import klines_to_df

    console.rule("[bold cyan]ThierryBot-Pro Backtester[/bold cyan]")

    # Fetch historical data
    console.print(f"Fetching {args.days} days of {args.timeframe} data for [bold]{args.symbol}[/bold]…")

    client = BinanceClient(paper_mode=True, use_testnet=True)
    client.connect()

    # Estimate candle limit needed
    tf_to_mins = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1d": 1440}
    mins_per_candle = tf_to_mins.get(args.timeframe, 15)
    limit = min(1000, (args.days * 24 * 60) // mins_per_candle)

    raw = client.get_klines(args.symbol, args.timeframe, limit=limit)
    df = klines_to_df(raw)
    console.print(f"Loaded [green]{len(df)}[/green] candles ({df.index[0]} → {df.index[-1]})\n")

    backtester = Backtester(initial_capital=args.capital)
    strategies_to_test = list(STRATEGY_MAP.keys()) if args.all_strategies else [args.strategy]

    results = []
    for strat_name in strategies_to_test:
        strat_cls = STRATEGY_MAP[strat_name]
        strategy = strat_cls()

        if args.walk_forward and not args.all_strategies:
            console.print(f"\n[bold]Walk-forward validation:[/bold] {strat_name}")
            fold_results = backtester.walk_forward(df, strategy, args.symbol, n_splits=5)
            for i, r in enumerate(fold_results, 1):
                console.print(f"\n[dim]Fold {i}:[/dim]")
                console.print(r.summary())
        else:
            result = backtester.run(df, strategy, args.symbol)
            results.append(result)
            console.print(result.summary())

    if args.all_strategies and results:
        console.rule("[bold]Strategy Comparison[/bold]")
        from rich.table import Table
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("Strategy")
        table.add_column("Return %", justify="right")
        table.add_column("Win Rate", justify="right")
        table.add_column("Trades", justify="right")
        table.add_column("Profit Factor", justify="right")
        table.add_column("Sharpe", justify="right")
        table.add_column("Max DD %", justify="right")

        results.sort(key=lambda r: r.total_return_pct, reverse=True)
        for r in results:
            ret_color = "green" if r.total_return_pct >= 0 else "red"
            table.add_row(
                r.strategy,
                f"[{ret_color}]{r.total_return_pct:+.2f}%[/{ret_color}]",
                f"{r.win_rate * 100:.1f}%",
                str(r.total_trades),
                f"{r.profit_factor:.2f}",
                f"{r.sharpe_ratio:.2f}",
                f"{r.max_drawdown_pct * 100:.2f}%",
            )
        console.print(table)


if __name__ == "__main__":
    main()
