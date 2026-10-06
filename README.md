# Binance 5D Quantitative Trading Engine & Backtesting Pipeline

A high-performance, end-to-end quantitative trading infrastructure built in Python, Numba, AsyncIO, and PostgreSQL/TimescaleDB. 

This repository contains a complete pipeline designed to:
1. Ingest microsecond/millisecond aggregate tick data from Binance Vision.
2. Run ultra-fast 5D parameter space grid searches using multi-core Numba state machines.
3. Apply density-peak clustering, robustness scoring, and region discretization to identify optimal parameter spaces.
4. Perform memory-mapped out-of-sample backtesting and validation.
5. Execute live trading on Binance (Spot / Testnet) with real-time WebSocket aggregation, low-latency execution, and persistent database telemetry.

---

## Architecture & System Overview
<pre>
            [ Download Module ] Download & Resample [ Binance Vision Data ] 
                                    (1s VWAP Parquet)  
                                            |  
                                            v  
            [ Analysis Module ] Numba-Accelerated Multi-Phase Grid Search [ Strategy Search ]  
                          (Coarse -> Detailed -> Fine Phases)  
                                            |  
                                            v  
            [ Analysis Module ] Peak Clustering & 5D Region Discretization [ Density Analysis ]
                                            |  
                                            v  
            [ Analysis Module ] Out-Of-Sample Memory-Mapped Backtesting [ Validation Engine ]
                                            |  
                                            v  
            [ Trading Module ] Live Binance Trading Engine/Bot [ Live Async Bot ]
                  ( Websocket -> Numba -> Order Execution -> TimescaleDB )
</pre>

---

## Strategy Core & 5D Parameter Space

The trading strategy evaluates structural price drops (dips), sudden recovery momentum, trailing profit-taking exits, and macro-market crash filters across a basket of **29 cryptocurrency pairs**.

### The 5 Strategy Parameters

| Parameter | Type | Description |
| :--- | :--- | :--- |
| **`SD`** *(Sudden Decrease %)* | `float` | Percentage price drop required from a recent high to flag an asset for potential buying. |
| **`GD`** *(Gradual Decrease %)* | `float` | Trailing stop-loss / profit-taking percentage drop from the highest price reached during an active trade. |
| **`GI`** *(Gradual Increase %)* | `float` | Price recovery percentage required from the local lowest price to confirm momentum and trigger an entry. |
| **`MIN_MC`** *(Min Market Crash)*| `int` | Minimum number of total tracked coins simultaneously experiencing an `SD` drop required to allow buy executions. |
| **`MAX_MC`** *(Max Market Crash)*| `int` | Maximum number of total tracked coins simultaneously experiencing an `SD` drop allowed before halting buy executions (panic filter). |

---

## Repository Structure
<pre>
├── AnalysisModule  
│   ├── AnalysisResults/             # Output folder for raw grid-search evaluation runs  
│   ├── ValidationsResults/          # Output folder for out-of-sample backtest snapshots  
│   ├── TempFiles/                   # Intermediate shared memory arrays & region files  
│   ├── FullAnalysis.py              # Strategy search pipeline & multi-phase orchestration  
│   ├── HistoricalAnalysis.py        # Numba-accelerated backtesting & shared-memory engine  
│   ├── ResultsAnalysis.py           # Density peak clustering & 5D region extraction  
│   └── AnalysisValidation.py        # Out-of-sample memory-mapped backtesting validator   
├── DownloadModule  
│   ├── HistoricalTrades/            # Local storage for historical 1s VWAP Parquet files  
│   └── DownloadHistoricalTrades.py  # Historical tick data downloader & VWAP aggregator  
├── TradingModule  
│   ├── Database/  
│   │   └── schema.sql               # PostgreSQL / TimescaleDB table definitions  
│   └── RealTimeStats.py             # Live trading bot engine (AsyncIO + Binance WebSockets)  
├── UtilityModule  
│   ├── BestValidationParameters.py  # Ranks the best parameters after the validation phase  
│   └── CombinationsCalculator.py    # Calculates the number of combinations for a given phase  
</pre>

---

## Module Breakdown

### 1. `DownloadHistoricalTrades.py`
* **Purpose:** Downloads raw `aggTrades` daily ZIP archives from `data.binance.vision`.
* **Processing:** Converts millisecond/microsecond trade timestamps into 1-second Volume Weighted Average Price (**VWAP**) data points.
* **Storage:** Compresses and saves daily trade files into `HistoricalTrades/YYYY-MM-DD/SYMBOL_aggTrades.parquet` using `zstd`.

### 2. `FullAnalysis.py`
* **Purpose:** Controller script for executing rolling historical window searches over the 5D parameter space.
* **Pipeline Hierarchy:**
  * **Coarse Phase:** Broad parameter scan (`P_Step: 0.5`, `MC_Div: 5`).
  * **Detailed Phase:** Medium-precision scan (`P_Step: 0.1`, `MC_Div: 3`).
  * **Fine Phase:** High-precision scan (`P_Step: 0.05`, `MC_Div: 1`).
* **Overlap Removal:** Features `MakeDisjointSearchRegions()` using 5D integer grid-box subtraction to eliminate redundant CPU evaluations across overlapping search spaces.

### 3. `HistoricalAnalysis.py`
* **Purpose:** High-throughput backtest evaluation engine.
* **Key Features:**
  * Uses **Numba (`@njit`)** to compile state machines down to native machine code.
  * Utilizes Python's `multiprocessing.shared_memory` to zero-copy memory-share market price arrays across CPU cores.
  * Calculates real-time Sharpe Ratio using **Welford's algorithm** for running variance.
  * Incorporates per-symbol dynamic slippage rates and exchange trading fees ($0.15\%$).

### 4. `ResultsAnalysis.py`
* **Purpose:** Post-processing framework that identifies structural clusters in high-dimensional strategy space.
* **Algorithms:**
  * Grouping and multi-window strategy scoring (Sharpe $\times$ Calmar $\times$ Evidence).
  * 5D Manhattan & Chebyshev distance grid mapping.
  * Local Density Peak Detection (`FindDensityPeaks`) and classification (`CORE`, `STRONG`, `SUPPORT`).
  * Robustness scoring factoring in point density and cluster volume.

### 5. `AnalysisValidation.py`
* **Purpose:** Validates top-performing strategy candidate regions out-of-sample.
* **Optimization:** Loads full historical price vectors once and saves them as memory-mapped binary files (`np.load(..., mmap_mode="r")`). Spawns a parallel `ProcessPoolExecutor` to stress-test parameters across multi-month holdout periods.
* **Output:** Produces daily equity curves, coin-level transaction logs, and drawdown metrics in `ValidationsResults/`.

### 6. `RealTimeStats.py`
* **Purpose:** Production execution daemon for live or testnet trading.
* **Architecture:**
  * Asynchronous event loops (`asyncio`) managing Binance `aggTrade` WebSockets.
  * Aggregate stream bucketing with grace-period handling for continuous strategy signals.
  * Async execution queue interacting with Binance REST API (Market Orders with step-size precision alignment).
  * Auto-reconnecting streams and `asyncpg` queue workers for persistent telemetry logging.

### 7. `BestValidationParameters.py`
* **Purpose:** Fast and concise ranker for final validation parameter winners.

### 8. `CombinationsCalculator.py`
* **Purpose:** Simple nested for loops that generates all of the possible parameter combinations.

---

## Database Architecture

The system utilizes **PostgreSQL** with the **TimescaleDB** extension.

### Core Tables (`Database/schema.sql`)

* `coins`: Tracks configured trading pairs, symbols, and activation status.
* `strategy_config`: Holds active 5D strategy parameter sets (`sd`, `gd`, `gi`, `min_mc`, `max_mc`).
* `coin_state`: Stores live runtime state per symbol (phase, entry prices, invested capital, current crashing state).
* `executed_trades`: Hypertable recording filled orders, executed prices, commissions, raw Binance JSON responses, and order IDs.
* `market_seconds`: Hypertable storing 1-second VWAP records generated from live WebSocket feeds.
* `bot_events`: System logs capturing warnings, API errors, and stream crash events.

---

## Infrastructure Setup & Installation

### Prerequisites
* **OS:** Ubuntu 24.04 LTS
* **Python:** 3.10+
* **Database:** PostgreSQL 16+ with TimescaleDB

### 1. System Dependencies & Virtual Environment
```bash
# Update system & install prerequisites
sudo apt update && sudo apt install python3-venv python3-dev build-essential postgresql-16 postgresql-16-timescaledb -y

# Configure TimescaleDB
sudo timescaledb-tune --quiet --yes
sudo systemctl restart postgresql

# Create virtual environment
cd ~/BinanceBOT
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Environment Configuration (.env)
Create a .env file in the project root:
```bash
API_KEY=your_binance_api_key_here
SECRET_KEY=your_binance_secret_key_here
DATABASE_URL=postgresql://binance:YOUR_PASSWORD@localhost:5432/binance_bot
```
### 3. Database Initialization
```bash
# Create database user and database
sudo -u postgres psql -c "CREATE DATABASE binance_bot;"
sudo -u postgres psql -c "CREATE USER binance WITH ENCRYPTED PASSWORD 'YOUR_PASSWORD';"
sudo -u postgres psql -c "GRANT ALL PRIVILEGES ON DATABASE binance_bot TO binance;"
sudo -u postgres psql -d binance_bot -c "CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;"

# Initialize schema
psql -U binance -d binance_bot -h localhost -f Database/schema.sql
```
### 4. Operating Instructions
All scripts will need to be run from root of the repository.
``` bash
# 1. Download Historical Data
# Fetch past historical tick data and generate 1s VWAP parquets:
python DownloadHistoricalTrades.py

# 2. Execute Strategy Search Pipeline
# Run the multi-phase grid search over designated rolling windows:
python FullAnalysis.py

# 3. Run Out-of-Sample Validation
# Validate top candidate regions against unseen datasets:
python AnalysisValidation.py

# 4. Start Live Trading Bot
# Migrate the best found parameter set and start the live trading bot.
python RealTimeStats.py
```