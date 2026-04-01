#!/usr/bin/env python3
"""
ThierryBot-Pro — Binance Trading Robot
Entry point for live / paper trading mode.

Usage:
    python main.py                          # Paper trading (default)
    python main.py --mode live              # Live trading (requires API keys)
    python main.py --config config/my.yaml  # Custom config
    python main.py --status                 # Print current portfolio status
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console

load_dotenv()
console = Console()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ThierryBot-Pro — Sophisticated Binance Trading Robot"
    )
    parser.add_argument("--config", default="config/config.yaml", help="Path to config.yaml")
    parser.add_argument("--strategies", default="config/strategies.yaml", help="Path to strategies.yaml")
    parser.add_argument("--mode", choices=["paper", "live"], help="Override trading mode")
    parser.add_argument("--status", action="store_true", help="Print portfolio status and exit")
    parser.add_argument("--dashboard", action="store_true", help="Start dashboard only")
    return parser.parse_args()


def print_banner() -> None:
    banner = """
[bold cyan]
 ████████╗██╗  ██╗██╗███████╗██████╗ ██████╗ ██╗   ██╗
    ██╔══╝██║  ██║██║██╔════╝██╔══██╗██╔══██╗╚██╗ ██╔╝
    ██║   ███████║██║█████╗  ██████╔╝██████╔╝ ╚████╔╝
    ██║   ██╔══██║██║██╔══╝  ██╔══██╗██╔══██╗  ╚██╔╝
    ██║   ██║  ██║██║███████╗██║  ██║██║  ██║   ██║
    ╚═╝   ╚═╝  ╚═╝╚═╝╚══════╝╚═╝  ╚═╝╚═╝  ╚═╝   ╚═╝
[/bold cyan]
[bold yellow]         B O T - P R O   v2.0  |  Binance Trading Robot[/bold yellow]
[dim]     RSI · MACD · Bollinger · EMA · Grid · Combined Strategy[/dim]
"""
    console.print(banner)


def main() -> None:
    args = parse_args()
    print_banner()

    if args.dashboard:
        from dashboard.monitor import run_dashboard
        run_dashboard()
        return

    from src.bot import TradingBot

    bot = TradingBot(config_path=args.config, strategies_path=args.strategies)

    # Override mode from CLI
    if args.mode:
        bot.mode = args.mode
        bot.paper_mode = args.mode != "live"
        console.print(f"[yellow]Mode overridden to: {args.mode.upper()}[/yellow]")

    if bot.mode == "live" and bot.paper_mode:
        # Safety guard
        console.print("[bold red]WARNING:[/bold red] Live mode requires BINANCE_API_KEY and BINANCE_SECRET_KEY.")
        console.print("Set USE_TESTNET=false in .env only when ready for real trading.")

    if args.status:
        bot._client.connect()
        bot.print_status()
        return

    try:
        bot.start()
    except KeyboardInterrupt:
        console.print("\n[bold yellow]Bot stopped by user.[/bold yellow]")
        bot.print_status()


if __name__ == "__main__":
    main()
