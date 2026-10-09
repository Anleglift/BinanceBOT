# Autonomous Regime-Adaptive Trading System - Implementation Mind Map

## 1. Data Pipeline & Storage Optimization (The Clean Slate)
│
├── 📂 Remove PostgreSQL Bloat
│   └── Drop `market_seconds` table and `market_seconds_queue` from `RealTimeStats.py` (saves ~7GB/month in DB overhead).
│
├── 💾 Lightweight Accounting Database
│   └── Retain `executed_trades`, `coin_state`, and `strategy_config` tables strictly for order execution, auditing, and state recovery.
│
├── 🔄 Nightly Historical Ingestion
│   └── Automate `DownloadHistoricalTrades.py` via cron to pull daily Binance ZIPs and update compressed `.parquet` files for backtesting.

## 2. Regime Detection Service (`regime_monitor.py`)
│
├── 📊 Macro Trend Indicators (BTC/ETH)
│   ├── Compute 50-period Exponential Moving Average (EMA) for directional bias.
│   └── Compute 14-period Average Directional Index (ADX) to separate trending from choppy/stagnant states.
│
├── 📈 Internal Strategy Health Metrics (TimescaleDB Query)
│   └── Query `executed_trades` for rolling 7-day trade frequency and average net profit margin per trade.
│
└── 🔀 Automated State Classifier
    ├── **Bullish:** BTC > 50 EMA AND ADX >= 22 AND 7d Margin > 1.0%
    ├── **Stagnant/Chop:** ADX < 18 OR 7d Margin < 0.4%
    └── **Defensive/Bear:** BTC < 50 EMA AND negative momentum

## 3. Bounded Orchestrator & Parameter Nudging (`FullAnalysis.py` Wrapper)
│
├── 🎯 Bounded Search Grid (The "Leash" Method)
│   ├── Read current live parameters (`DEFAULT_CONFIG` / DB).
│   └── Dynamically generate tight `INITIAL_REGIONS` bounding box ($\pm 0.2\%$ for SD, $\pm 2$ for MC) to prevent erratic overfitting.
│
├── 🔬 C++/Numba Optimization Engine (`HistoricalAnalysis.py`)
│   └── Execute Coarse → Detailed → Fine 3-phase density-clustering pipeline on the last 30–60 days of VWAP parquet data.
│
└── 📝 Database Commit
    └── Push winning robust parameter set into PostgreSQL `strategy_config` table.

## 4. Dynamic Coin & Capital Allocation (`regime_config.json`)
│
├── ⚙️ Asset Universe Switching
│   ├── **Stagnant Mode:** Activate deep-liquidity majors (`BTC`, `ETH`, `BNB`, `SOL`, `XRP`, `LTC`, `AVAX`, `LINK`); set high-beta/memes as zero-capital *Observers*.
│   └── **Bullish Mode:** Activate high-beta Layer-1s (`SOL`, `SUI`, `AVAX`, `NEAR`, `INJ`, `APT`) and momentum memes (`PEPE`, `WIF`, `DOGE`, `FLOKI`); use majors as market anchors.
│
└── 💰 Dynamic Compounding & Position Sizing
    └── Calculate slot sizing dynamically during 60-second loops: $\text{Position Size} = \frac{\text{Free USDT}}{\text{Target Active Slots}} \times \text{Allocation Weight}$.

## 5. Live Execution & Hot-Swapping Bot (`RealTimeStats.py`)
│
├── 🔄 60-Second `BulkUpdates` Sync Loop
│   ├── Query `strategy_config` for new parameters and hot-swap them into memory (`self.sd`, `self.gd`, etc.) without dropping active positions.
│   └── Query `coins` table to update `active` status and `money_to_invest` allocations seamlessly.
│
└── 🛡️ Market Crash & Order State Machine
    └── Process all 29 coins via WebSocket aggregates to maintain the global `MIN_MC`/`MAX_MC` counter while safely executing orders through Binance API.