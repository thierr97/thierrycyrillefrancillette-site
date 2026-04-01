# ThierryBot-Pro — Robot de Trading Binance

Robot de trading sophistiqué pour Binance avec stratégies multiples, gestion des risques avancée, backtesting et tableau de bord en temps réel.

## Architecture

```
binance-bot/
├── config/
│   ├── config.yaml          # Configuration principale
│   └── strategies.yaml      # Paramètres des stratégies
├── src/
│   ├── bot.py               # Orchestrateur principal
│   ├── exchange/
│   │   ├── binance_client.py    # Client REST Binance + Paper Trading
│   │   └── websocket_manager.py # Flux WebSocket temps réel
│   ├── strategies/
│   │   ├── base_strategy.py         # Classe abstraite
│   │   ├── rsi_strategy.py          # RSI + divergences
│   │   ├── macd_strategy.py         # MACD + histogramme
│   │   ├── bollinger_strategy.py    # Bollinger Bands + squeeze
│   │   ├── ema_crossover_strategy.py # Golden/Death cross
│   │   ├── grid_strategy.py         # Grid trading
│   │   └── combined_strategy.py     # Ensemble pondéré
│   ├── risk_management/
│   │   └── risk_manager.py      # Sizing Kelly, SL/TP, trailing stop
│   ├── data/
│   │   ├── market_data.py       # Cache OHLCV multi-timeframe
│   │   └── database.py          # Historique SQLite
│   └── backtesting/
│       └── backtester.py        # Backtest + métriques Sharpe/Sortino/Calmar
├── dashboard/
│   └── monitor.py           # Tableau de bord Rich console
├── tests/
│   └── test_strategies.py   # Tests unitaires
├── main.py                  # Point d'entrée principal
├── backtest.py              # Runner de backtesting
└── requirements.txt
```

## Fonctionnalités

### Stratégies
- **RSI** — Zones oversold/overbought + détection de divergences
- **MACD** — Crossover de lignes + momentum histogramme + zero-line
- **Bollinger Bands** — Rebond sur bandes + détection de squeeze/expansion
- **EMA Crossover** — Golden/Death cross avec filtre de tendance macro (EMA 50)
- **Grid Trading** — Ordres limite automatiques dans une plage de prix
- **Combined** — Vote pondéré des 4 stratégies, seuil de confirmation minimum

### Gestion des Risques
- Taille de position par critère de Kelly
- Stop-loss / Take-profit dynamiques (ratio R:R ≥ 1.5)
- Trailing stop automatique
- Limite de perte journalière
- Limite de drawdown maximum
- Nombre de positions simultanées plafonné

### Paper Trading
Simulation complète sans risque réel :
- Soldes virtuels mis à jour en temps réel
- Ordres market/limit simulés
- Historique identique au mode live

### Backtesting
- Slippage et commissions réalistes
- Métriques : Sharpe, Sortino, Calmar, Profit Factor, Win Rate
- Walk-forward validation (5 folds)
- Comparaison multi-stratégies

## Installation

```bash
pip install -r requirements.txt
cp .env.example .env
# Remplir BINANCE_API_KEY et BINANCE_SECRET_KEY dans .env
```

## Utilisation

### Paper Trading (mode par défaut)
```bash
python main.py
```

### Live Trading
```bash
# Éditer .env: TRADING_MODE=live, USE_TESTNET=false
python main.py --mode live
```

### Backtesting
```bash
# Tester une stratégie
python backtest.py --symbol BTCUSDT --strategy combined --days 90

# Walk-forward validation
python backtest.py --symbol ETHUSDT --walk-forward

# Comparer toutes les stratégies
python backtest.py --all-strategies --symbol BTCUSDT
```

### Dashboard
```bash
python main.py --dashboard
# ou
python dashboard/monitor.py
```

### Tests
```bash
python -m pytest tests/ -v
```

## Configuration

### config/config.yaml
- `symbols` : paires de trading actives
- `capital` : allocation et réserve
- `risk` : paramètres de gestion du risque
- `timeframes` : intervalles primaire/secondaire

### config/strategies.yaml
- Paramètres de chaque stratégie (périodes, seuils)
- Poids de la stratégie combinée

## Variables d'environnement (.env)

| Variable | Description |
|---|---|
| `BINANCE_API_KEY` | Clé API Binance |
| `BINANCE_SECRET_KEY` | Clé secrète Binance |
| `TRADING_MODE` | `paper` ou `live` |
| `USE_TESTNET` | `true` pour le testnet Binance |

## Avertissement

Ce robot est fourni à des fins éducatives. Le trading de cryptomonnaies comporte des risques importants. Testez toujours en paper trading avant le live. L'auteur n'est pas responsable des pertes financières.
