"""
Real-time dashboard using Rich live display.
Shows equity, open positions, recent trades, and signal feed.
Run independently: python dashboard/monitor.py
"""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
import sys

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich import box

from src.data.database import Database
from src.utils.helpers import format_pct, format_usdt

console = Console()
db = Database()


def make_header() -> Panel:
    grid = Table.grid(expand=True)
    grid.add_column(justify="left")
    grid.add_column(justify="center")
    grid.add_column(justify="right")
    grid.add_row(
        "[bold cyan]ThierryBot-Pro[/bold cyan]",
        "[bold yellow]⚡ BINANCE TRADING ROBOT[/bold yellow]",
        f"[dim]{datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC[/dim]",
    )
    return Panel(grid, style="bright_blue")


def make_stats_panel() -> Panel:
    stats = db.get_performance_stats()
    table = Table(box=box.SIMPLE, show_header=False, expand=True)
    table.add_column(style="bold cyan", width=22)
    table.add_column(style="bold white")

    if stats.get("total_trades", 0) == 0:
        table.add_row("Status", "[yellow]No completed trades yet[/yellow]")
    else:
        win_color = "green" if stats["win_rate"] >= 0.5 else "red"
        pnl_color = "green" if stats["total_pnl"] >= 0 else "red"
        table.add_row("Total Trades", str(stats["total_trades"]))
        table.add_row("Wins / Losses", f"[green]{stats['wins']}[/green] / [red]{stats['losses']}[/red]")
        table.add_row("Win Rate", f"[{win_color}]{stats['win_rate'] * 100:.1f}%[/{win_color}]")
        table.add_row("Total PnL", f"[{pnl_color}]{format_usdt(stats['total_pnl'])}[/{pnl_color}]")
        table.add_row("Avg Win", f"[green]{format_usdt(stats['avg_win'])}[/green]")
        table.add_row("Avg Loss", f"[red]{format_usdt(stats['avg_loss'])}[/red]")
        table.add_row("Profit Factor", f"{stats['profit_factor']:.2f}")

    return Panel(table, title="[bold]Performance Stats[/bold]", border_style="green")


def make_trades_table() -> Panel:
    trades = db.get_trade_history(limit=15)
    table = Table(box=box.SIMPLE_HEAVY, expand=True)
    table.add_column("Symbol", style="cyan", width=10)
    table.add_column("Side", width=6)
    table.add_column("Entry", justify="right", width=12)
    table.add_column("Exit", justify="right", width=12)
    table.add_column("PnL", justify="right", width=12)
    table.add_column("PnL %", justify="right", width=10)
    table.add_column("Strategy", width=14)
    table.add_column("Reason", width=14)
    table.add_column("Time", width=20)

    for t in trades:
        side_color = "green" if t["side"] == "BUY" else "red"
        pnl = t["pnl"]
        pnl_str = format_usdt(pnl) if pnl is not None else "—"
        pnl_pct_str = format_pct(t["pnl_pct"]) if t.get("pnl_pct") is not None else "—"
        pnl_color = "green" if (pnl or 0) > 0 else "red"
        exit_str = f"{t['exit_price']:.4f}" if t["exit_price"] else "[dim]open[/dim]"
        table.add_row(
            t["symbol"],
            f"[{side_color}]{t['side']}[/{side_color}]",
            f"{t['entry_price']:.4f}",
            exit_str,
            f"[{pnl_color}]{pnl_str}[/{pnl_color}]",
            f"[{pnl_color}]{pnl_pct_str}[/{pnl_color}]",
            t.get("strategy", "—"),
            t.get("exit_reason", "—") or "—",
            str(t["opened_at"])[:19] if t["opened_at"] else "—",
        )

    return Panel(table, title="[bold]Recent Trades[/bold]", border_style="blue")


def make_layout() -> Layout:
    layout = Layout()
    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="body"),
    )
    layout["body"].split_row(
        Layout(name="stats", ratio=1),
        Layout(name="trades", ratio=3),
    )
    return layout


def run_dashboard(refresh_interval: float = 5.0) -> None:
    layout = make_layout()
    console.print("[bold cyan]ThierryBot-Pro Dashboard[/bold cyan] — Press Ctrl+C to exit\n")

    with Live(layout, console=console, refresh_per_second=1, screen=True):
        while True:
            layout["header"].update(make_header())
            layout["stats"].update(make_stats_panel())
            layout["trades"].update(make_trades_table())
            time.sleep(refresh_interval)


if __name__ == "__main__":
    run_dashboard()
