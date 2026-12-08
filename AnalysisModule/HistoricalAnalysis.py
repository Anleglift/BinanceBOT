from multiprocessing import Pool, shared_memory
from datetime import datetime, timedelta
from time import perf_counter
import pyarrow.parquet as pq
from pathlib import Path
from numba import njit
import pyarrow as pa
import pandas as pd
import numpy as np
import psutil
import atexit
import heapq
import math
import json
import os

SYMBOLS_ID = {
    "BTCUSDT": 0,
    "ETHUSDT": 1,
    "BNBUSDT": 2,
    "XRPUSDT": 3,
    "LTCUSDT": 4,
    "SOLUSDT": 5,
    "AVAXUSDT": 6,
    "LINKUSDT": 7,
    "ADAUSDT": 8,
    "DOTUSDT": 9,
    "NEARUSDT": 10,
    "UNIUSDT": 11,
    "AAVEUSDT": 12,
    "SUIUSDT": 13,
    "APTUSDT": 14,
    "DOGEUSDT": 15,
    "SHIBUSDT": 16,
    "PEPEUSDT": 17,
    "WIFUSDT": 18,
    "BONKUSDT": 19,
    "FLOKIUSDT": 20,
    "ORDIUSDT": 21,
    "JUPUSDT": 22,
    "ENAUSDT": 23,
    "PENDLEUSDT": 24,
    "WLDUSDT": 25,
    "TAOUSDT": 26,
    "RUNEUSDT": 27,
    "INJUSDT": 28,
}
SIZE = len(SYMBOLS_ID)
INITIAL_MONEY = 500.0
TRADING_FEE = 0.00150
MAX_PROCESSES = 8
POOL_CHUNKSIZE = 50

# Market Physics: Dynamic Slippage Penalties
SLIPPAGE_MAP = {
    "BTCUSDT": 0.0005,
    "ETHUSDT": 0.0005,
    "DOGEUSDT": 0.003,
    "SHIBUSDT": 0.003,
    "PEPEUSDT": 0.003,
    "WIFUSDT": 0.003,
    "BONKUSDT": 0.003,
    "FLOKIUSDT": 0.003,
}
SLIPPAGE_RATES = np.full(SIZE, 0.0015, dtype=np.float64)
for sym, idx in SYMBOLS_ID.items():
    if sym in SLIPPAGE_MAP:
        SLIPPAGE_RATES[idx] = SLIPPAGE_MAP[sym]

COINS_SHM, PRICES_SHM = None, None
WORKER_COINS_TRADES, WORKER_PRICES_TRADES, WORKER_ACTIVE_COINS = None, None, None

RESULT_COLUMNS = [
    "Window_ID",
    "Phase",
    "Batch_ID",
    "SD",
    "GD",
    "GI",
    "MIN_MC",
    "MAX_MC",
    "Average_Profit",
    "Max_Drawdown",
    "Sharpe_Ratio",
    "Calmar_Ratio",
    "Open_Position_Count",
    "Open_Position_Rate",
    "Total_Trade_Count",
    "Active_Coin_Count",
]

with open("TradingModule/Jobs/coins_regimes.json", "r") as f:
    REGIME_CONFIGS = json.load(f)

def BuildActiveCoinMask(regime="bullish_regime"):
    mask = np.ones(SIZE, dtype=np.bool_)
    regime_data = REGIME_CONFIGS.get(regime)
    if not regime_data or "coins" not in regime_data:
        return mask
    for coin_key, meta in regime_data["coins"].items():
        # Normalize BTCUSDC -> BTCUSDT to match SYMBOLS_ID
        usdt_sym = coin_key.replace("USDC", "USDT")
        if usdt_sym in SYMBOLS_ID:
            mask[SYMBOLS_ID[usdt_sym]] = bool(meta.get("active", True))
    return mask

def InitializeTradeState():
    """Function used in AnalysisValidation for coin statistics initialization."""
    return {
        "phase": np.zeros(SIZE, dtype=np.int8),
        "reference": np.zeros(SIZE, dtype=np.float64),
        "lowest": np.zeros(SIZE, dtype=np.float64),
        "highest": np.zeros(SIZE, dtype=np.float64),
        "money": np.full(SIZE, INITIAL_MONEY, dtype=np.float64),
        "shares": np.zeros(SIZE, dtype=np.float64),
        "last_price": np.zeros(SIZE, dtype=np.float64),
        "change_count": np.zeros(SIZE, dtype=np.int32),
        "initialized": np.zeros(SIZE, dtype=np.bool_),
        "market_reference": np.zeros(SIZE, dtype=np.float64),
        "market_lowest": np.zeros(SIZE, dtype=np.float64),
        "market_crashing": np.zeros(SIZE, dtype=np.bool_),
        "pending_action": np.zeros(SIZE, dtype=np.int8),
        "entry_cost": np.zeros(SIZE, dtype=np.float64),
        "portfolio_metrics": np.zeros(3, dtype=np.float64),
        "trade_metrics": np.zeros(10, dtype=np.float64),
    }


def CalculateMarkedPortfolio(state):
    """Function used in AnalysisValidation for coin statistics, identical to _CalculateMarkedPortfolioNumba."""
    final_money = state["money"].copy()
    open_pos = (state["phase"] == 2) & state["initialized"]
    final_money[open_pos] = (
        state["shares"][open_pos]
        * state["last_price"][open_pos]
        * (1.0 - SLIPPAGE_RATES[open_pos])
        * (1.0 - TRADING_FEE)
    )
    return final_money


def SummarizeTradeMetrics(metrics):
    """Closed-trade statistics; returns are percentages, P&L is quote currency."""
    n, wins, losses = int(metrics[0]), int(metrics[3]), int(metrics[4])
    gross_profit, gross_loss = float(metrics[5]), float(metrics[6])
    return {
        "Winning_Trades": wins,
        "Losing_Trades": losses,
        "Breakeven_Trades": n - wins - losses,
        "Win_Rate_Percent": 100.0 * wins / n if n else 0.0,
        "Expectancy_Percent": 100.0 * float(metrics[1]) if n else 0.0,
        "Gross_Profit": gross_profit,
        "Gross_Loss": gross_loss,
        "Average_Winner": gross_profit / wins if wins else 0.0,
        "Average_Loser": gross_loss / losses if losses else 0.0,
        "Profit_Factor": gross_profit / gross_loss if gross_loss else (
            float("inf") if gross_profit > 0 else float("nan")
        ),
        "Max_Losing_Streak": int(metrics[8]),
    }


@njit(cache=True, inline="always")
def UpdatePortfolioDrawdown(portfolio_metrics):
    equity = portfolio_metrics[0]
    if equity > portfolio_metrics[1]:
        portfolio_metrics[1] = equity
    peak = portfolio_metrics[1]
    if peak > 0.0:
        drawdown = (peak - equity) / peak
        if drawdown > portfolio_metrics[2]:
            portfolio_metrics[2] = drawdown


@njit(cache=True)
def ProcessTrades(
    prices,
    coins,
    SD,
    GD,
    GI,
    MIN_MC,
    MAX_MC,
    phase,
    reference,
    lowest,
    highest,
    money,
    shares,
    last_price,
    change_count,
    initialized,
    market_reference,
    market_lowest,
    market_crashing,
    crashing_counter,
    slippage,
    pending_action,
    entry_cost,
    portfolio_metrics,
    trade_metrics,
    active_coins,
):
    # All active allocations exist as cash before the first market tick.
    # The same metrics array is retained across daily validation chunks.
    if portfolio_metrics[1] == 0.0:
        initial_capital = INITIAL_MONEY * np.sum(active_coins)
        portfolio_metrics[0] = initial_capital
        portfolio_metrics[1] = initial_capital

    for i in range(len(prices)):
        coin = coins[i]
        price = prices[i]

        # Mark open positions to estimated net liquidation value.
        liquidation_factor = (1.0 - slippage[coin]) * (1.0 - TRADING_FEE)
        old_val = (money[coin] if phase[coin] != 2 else
                   shares[coin] * last_price[coin] * liquidation_factor)
        last_price[coin] = price
        new_val = (money[coin] if phase[coin] != 2 else
                   shares[coin] * price * liquidation_factor)

        if initialized[coin] and active_coins[coin]:
            portfolio_metrics[0] += new_val - old_val
            UpdatePortfolioDrawdown(portfolio_metrics)

        # We initialize the coin.
        if not initialized[coin]:
            reference[coin] = lowest[coin] = highest[coin] = price
            market_reference[coin] = market_lowest[coin] = price
            initialized[coin] = True
            continue

        # Pending action is BUY.
        if pending_action[coin] == 1:
            # Factor in slippage of the coin for the execution price.
            exec_price = price * (1.0 + slippage[coin])

            # Get the ammount of shares factoring in the TRADING_FEE.
            shares[coin] = money[coin] * (1.0 - TRADING_FEE) / exec_price

            # Remembering the ammount of money we entered with and resetting the available money to 0.
            entry_cost[coin] = money[coin]
            money[coin] = 0.0

            # The highest reference price becomes the execution price and we move to phase 2.
            highest[coin] = exec_price
            phase[coin] = 2

            # No more pending action and we update the coin's total portfolio value.
            pending_action[coin] = 0
            portfolio_metrics[0] += shares[coin] * price * liquidation_factor - new_val
            UpdatePortfolioDrawdown(portfolio_metrics)
            continue

        # Pending action is SELL.
        elif pending_action[coin] == 2:
            # Factor in slippage of the coin for the execution price.
            exec_price = price * (1.0 - slippage[coin])

            # We calculate the percentage return of the trade.
            trade_gross = shares[coin] * exec_price * (1.0 - TRADING_FEE)
            trade_ret = (trade_gross - entry_cost[coin]) / entry_cost[coin]

            # +1 to ammount of trades.
            trade_metrics[0] += 1.0

            # n = ammount of trades.
            # delta = current_return - mean_return.
            # mean_return = mean_return + delta / n.
            # delta2 = current_return - mean_return.
            # running_variance = running_variance + delta * delta2.
            n = trade_metrics[0]
            delta = trade_ret - trade_metrics[1]
            trade_metrics[1] += delta / n
            delta2 = trade_ret - trade_metrics[1]
            trade_metrics[2] += delta * delta2

            # Net realized P&L and exit-order losing streak across the portfolio.
            trade_pnl = trade_gross - entry_cost[coin]
            trade_metrics[9] += trade_ret
            if trade_pnl > 0.0:
                trade_metrics[3] += 1.0
                trade_metrics[5] += trade_pnl
                trade_metrics[7] = 0.0
            elif trade_pnl < 0.0:
                trade_metrics[4] += 1.0
                trade_metrics[6] -= trade_pnl
                trade_metrics[7] += 1.0
                trade_metrics[8] = max(trade_metrics[8], trade_metrics[7])
            else:
                trade_metrics[7] = 0.0

            # Update the available ammount of money for the coin and the shares to 0.
            money[coin] = trade_gross
            shares[coin] = 0.0

            # Reset the reference/lowest/highest prices to the current price.
            reference[coin] = lowest[coin] = highest[coin] = price

            # +1 to the ammount of trades.
            change_count[coin] += 1

            # Phase reset to start.
            phase[coin] = 0

            # No pending action and update the coin's portfolio.
            pending_action[coin] = 0
            portfolio_metrics[0] += money[coin] - new_val
            UpdatePortfolioDrawdown(portfolio_metrics)
            continue

        # Market crash counter logic
        market_crash_count = crashing_counter
        if not market_crashing[coin]:
            # If the coin is not crashing, we update the market high reference price
            if price > market_reference[coin]:
                market_reference[coin] = price
            # If the coin goes over the sudden decrease percentage that contributes to the market crash logic.
            if (price - market_reference[coin]) / market_reference[coin] * 100.0 <= -SD:
                market_crashing[coin] = True
                market_lowest[coin] = price
                crashing_counter += 1
            market_crash_count = crashing_counter
        else:
            # If the coin is crashing, we update the market low reference price
            if price < market_lowest[coin]:
                market_lowest[coin] = price
            # If the coin recovers by the gradual increase percentage we update the market crash logic.
            if (price - market_lowest[coin]) / market_lowest[coin] * 100.0 >= GI:
                market_crash_count = crashing_counter
                market_crashing[coin] = False
                crashing_counter -= 1
                market_reference[coin] = market_lowest[coin] = price
            else:
                market_crash_count = crashing_counter

        if phase[coin] == 0:
            # We wait for the sudden drop to occur and the reference price is the highest price recorded.
            if price > reference[coin]:
                reference[coin] = price
            if (price - reference[coin]) / reference[coin] * 100.0 <= -SD:
                lowest[coin] = price
                phase[coin] = 1
        elif phase[coin] == 1:
            # We wait for the gradual increase to signal a BUY.
            if price < lowest[coin]:
                lowest[coin] = price
            if (price - lowest[coin]) / lowest[coin] * 100.0 >= GI:
                if active_coins[coin] and MIN_MC <= market_crash_count <= MAX_MC:
                    pending_action[coin] = 1
                else:
                    reference[coin] = lowest[coin] = highest[coin] = price
                    phase[coin] = 0
        else:
            # We wait for the gradual decrease to signal a SELL.
            if price > highest[coin]:
                highest[coin] = price
            if (price - highest[coin]) / highest[coin] * 100.0 <= -GD:
                pending_action[coin] = 2

    return crashing_counter


@njit(cache=True)
def _CalculateMarkedPortfolioNumba(
    money, shares, last_price, phase, initialized, slippage
):
    """If any coin has open positions we update the final_money by simulating a forced sell with slippage and trading fees included."""
    final_money = money.copy()
    for coin in range(SIZE):
        if initialized[coin] and phase[coin] == 2:
            final_money[coin] = (
                shares[coin]
                * last_price[coin]
                * (1.0 - slippage[coin])
                * (1.0 - TRADING_FEE)
            )
    return final_money


@njit(cache=True)
def AnalyzeTrades(prices, coins, SD, GD, GI, MIN_MC, MAX_MC, active_coins):
    # Initialize all of the np arrays used to track the data about the coins

    # Current phase the coin is in.
    phase = np.zeros(SIZE, dtype=np.int8)

    # Reference prices used in different phases.
    reference = np.zeros(SIZE, dtype=np.float64)
    lowest = np.zeros(SIZE, dtype=np.float64)
    highest = np.zeros(SIZE, dtype=np.float64)

    # The money the coin has in their portfolio.
    money = np.full(SIZE, INITIAL_MONEY, dtype=np.float64)

    # Shares currently owned by that coin's portfolio.
    shares = np.zeros(SIZE, dtype=np.float64)

    # Last known price for that coin.
    last_price = np.zeros(SIZE, dtype=np.float64)

    # Number of transactions (changes to that coin's portfolio).
    change_count = np.zeros(SIZE, dtype=np.int32)

    # Which coin has been initialized (spotted at least once).
    initialized = np.zeros(SIZE, dtype=np.bool_)

    # Reference points used to track how many coins are crashing.
    market_reference = np.zeros(SIZE, dtype=np.float64)
    market_lowest = np.zeros(SIZE, dtype=np.float64)
    market_crashing = np.zeros(SIZE, dtype=np.bool_)

    # Pending action used to buy/sell and to simulate latency.
    pending_action = np.zeros(SIZE, dtype=np.int8)

    # Records the exact amount of fiat spent to enter an active trade. It is used to calculate the percentage return upon exiting the position.
    entry_cost = np.zeros(SIZE, dtype=np.float64)

    # A 3 element array that tracks the performance of the bot:
    # - index 0: current total portfolio value.
    # - index 1: all time high of the portfolio value.
    # - index 2: maximum percentage drawdown.
    portfolio_metrics = np.zeros(3, dtype=np.float64)

    # Trade metrics used to calculate the sharpe ratio using the Welford's algorithm.
    # - index 0: number of closed trades.
    # - index 1: running mean return.
    # - index 2: running M2 for sample variance.
    # - indices 3/4: wins/losses; 5/6: gross net realized profits/losses.
    # - indices 7/8: current/maximum losing streak; 9: sum of trade returns.
    trade_metrics = np.zeros(10, dtype=np.float64)

    ProcessTrades(
        prices,
        coins,
        SD,
        GD,
        GI,
        MIN_MC,
        MAX_MC,
        phase,
        reference,
        lowest,
        highest,
        money,
        shares,
        last_price,
        change_count,
        initialized,
        market_reference,
        market_lowest,
        market_crashing,
        0,
        SLIPPAGE_RATES,
        pending_action,
        entry_cost,
        portfolio_metrics,
        trade_metrics,
        active_coins
    )

    # Number of trades
    n = trade_metrics[0]

    # The mean return
    mean_ret = trade_metrics[1]

    # The sample variance
    variance = trade_metrics[2] / (n - 1) if n > 1 else 0.0

    # Standard deviation = sqrt(variance)
    std_ret = np.sqrt(variance)

    # Sharpe Ratio = (mean return / standard deviation)
    sharpe = (mean_ret / std_ret) if std_ret > 0 else 0.0

    # Drawdown Percentage
    max_dd = portfolio_metrics[2] * 100.0

    final_money = _CalculateMarkedPortfolioNumba(
        money, shares, last_price, phase, initialized, SLIPPAGE_RATES
    )
    return final_money, change_count, phase, initialized, max_dd, sharpe


def AnalyzeHistoricalTrades(SD, GD, GI, MIN_MC, MAX_MC, active_coins):
    try:
        final_money, change_count, phase, initialized, max_dd, sharpe = AnalyzeTrades(
            WORKER_PRICES_TRADES, WORKER_COINS_TRADES, SD, GD, GI, MIN_MC, MAX_MC, active_coins
        )

        tradable_initialized = active_coins
        active_coin_count = int(np.sum(active_coins))
        open_position_count = int(np.sum((phase == 2) & tradable_initialized))

        if active_coin_count > 0:
            open_position_rate = open_position_count / active_coin_count * 100.0
            average_profit = float(
                np.mean(
                    (final_money[tradable_initialized] - INITIAL_MONEY)
                    / INITIAL_MONEY
                    * 100.0
                )
            )
            calmar = average_profit / max_dd if max_dd > 0 else 0.0
        else:
            open_position_rate = average_profit = calmar = 0.0

        # Total trade count
        total_trade_count = int(np.sum(change_count[tradable_initialized]))

        return {
            "SD": float(SD),
            "GD": float(GD),
            "GI": float(GI),
            "MIN_MC": int(MIN_MC),
            "MAX_MC": int(MAX_MC),
            "Average_Profit": average_profit,
            "Max_Drawdown": max_dd,
            "Sharpe_Ratio": sharpe,
            "Calmar_Ratio": calmar,
            "Open_Position_Count": open_position_count,
            "Open_Position_Rate": float(open_position_rate),
            "Total_Trade_Count": total_trade_count,
            "Active_Coin_Count": active_coin_count,
        }
    except Exception as e:
        raise RuntimeError("Error in quantitative worker.") from e


def WorkerWrapper(args):
    return AnalyzeHistoricalTrades(*args, WORKER_ACTIVE_COINS)


def CleanupWorker():
    global PRICES_SHM, COINS_SHM
    if PRICES_SHM is not None:
        PRICES_SHM.close()
    if COINS_SHM is not None:
        COINS_SHM.close()


def InitializeWorker(shared_names, shapes, dtypes, active_coins):
    global WORKER_PRICES_TRADES, PRICES_SHM, WORKER_COINS_TRADES, COINS_SHM, WORKER_ACTIVE_COINS
    PRICES_SHM = shared_memory.SharedMemory(name=shared_names[0])
    WORKER_PRICES_TRADES = np.ndarray(shapes[0], dtype=dtypes[0], buffer=PRICES_SHM.buf)

    COINS_SHM = shared_memory.SharedMemory(name=shared_names[1])
    WORKER_COINS_TRADES = np.ndarray(shapes[1], dtype=dtypes[1], buffer=COINS_SHM.buf)

    WORKER_ACTIVE_COINS = active_coins

    # Automatically close shared memory buffers when worker process terminates
    atexit.register(CleanupWorker)


def DetectTimestampUnit(values):
    """Automatically detects the time units present in the Timestamp."""
    values = np.asarray(values)
    if not np.issubdtype(values.dtype, np.number):
        return None

    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        raise ValueError("No finite timestamps found.")

    magnitude = float(np.median(np.abs(finite[: min(len(finite), 100000)])))
    if magnitude >= 1e17:
        return "ns"
    if magnitude >= 1e14:
        return "us"
    if magnitude >= 1e11:
        return "ms"
    return "s"


def BuildDayTimestampMask(timestamps, DAY):
    """Creates a boolean filter (an array of True/False values) designed to select only the timestamps that fall within a specific 24-hour calendar day (DAY)
    The function returns a boolean numpy array of the same length as the input timestamps, where True indicates that the trade or data point occurred precisely on that target DAY.
    """

    values = np.asarray(timestamps)
    day_start = np.datetime64(str(DAY), "ns")
    day_end = day_start + np.timedelta64(1, "D")

    if np.issubdtype(values.dtype, np.datetime64):
        # If the types are simple datetimes, it simply compares dates.
        return (values >= day_start) & (values < day_end)
    if np.issubdtype(values.dtype, np.number):
        # If the types are numeric timestamps, we detect the time units.
        # We then scale the day's start and end boundaries to match that unit and performs a numerical range check.
        unit = DetectTimestampUnit(values)
        epoch = np.datetime64("1970-01-01T00:00:00", "ns")
        start_ns = int((day_start - epoch) / np.timedelta64(1, "ns"))
        end_ns = int((day_end - epoch) / np.timedelta64(1, "ns"))
        divisor = {"s": 1_000_000_000, "ms": 1_000_000, "us": 1_000, "ns": 1}[unit]
        return (values >= start_ns / divisor) & (values < end_ns / divisor)

    # If the input contains strings or other arbitrary objects, it converts them into UTC-aware pandas datetimes.
    # We then check if they fall within the 24-hour window starting at that day's UTC timestamp.
    converted = pd.to_datetime(values, utc=True, errors="coerce")
    start_timestamp = pd.Timestamp(str(DAY), tz="UTC")
    return np.asarray(
        (converted >= start_timestamp)
        & (converted < start_timestamp + pd.Timedelta(days=1))
    )


def NormalizeTimestampSeries(timestamps):
    """Normalizes various timestamp formats (datetimes, numeric epochs, string representations) into an uniform, timezone-naive pandas datetime series."""
    # Initialize the timestamp series
    series = pd.Series(timestamps, copy=False)

    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        # If the input series is already a datetime type, it ensures it is parsed in UTC and strips the timezone.
        converted = pd.to_datetime(series, utc=True, errors="coerce")
    elif pd.api.types.is_numeric_dtype(series.dtype):
        # If the input is numeric, it automatically detects the unit (seconds, milliseconds, microseconds, or nanoseconds).
        # It uses DetectTimestampUnit and converts it into a proper datetime series in UTC before stripping the timezone.
        numeric = pd.to_numeric(series, errors="coerce")
        valid_numeric = numeric.dropna().to_numpy()
        if len(valid_numeric) == 0:
            return pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
        converted = pd.to_datetime(
            numeric, unit=DetectTimestampUnit(valid_numeric), utc=True, errors="coerce"
        )
    else:
        # If the input is text or generic objects, it first checks if at least 95% of the values can be parsed as numbers.
        numeric = pd.to_numeric(series, errors="coerce")
        if float(numeric.notna().mean()) >= 0.95:
            # If they are numeric strings (e.g., "1710000000000"), it treats them as epoch numbers, automatically detects their unit, and converts them.
            valid_numeric = numeric.dropna().to_numpy()
            converted = pd.to_datetime(
                numeric,
                unit=DetectTimestampUnit(valid_numeric),
                utc=True,
                errors="coerce",
            )
        else:
            # If they are standard date strings (e.g., "2026-03-03 12:00:00"), it parses them as standard datetime strings.
            converted = pd.to_datetime(series, utc=True, errors="coerce")
    # Strips any timezone information, returning a clean, timezone-naive series.
    return converted.dt.tz_convert(None)


def LoadWindowTrades(WINDOW_ID, return_timestamps=False, module="DownloadModule"):
    """Load all of the trades from the given window frame."""

    # Parsing the Window ID and getting the start and end dates.
    if not WINDOW_ID.startswith("S") or "E" not in WINDOW_ID:
        raise ValueError("WINDOW_ID must follow format SYYYY-MM-DDEYYYY-MM-DD.")
    start_text, end_text = WINDOW_ID[1:].split("E", 1)
    start_date = datetime.strptime(start_text, "%Y-%m-%d").date()
    end_date = datetime.strptime(end_text, "%Y-%m-%d").date()
    if start_date > end_date:
        raise ValueError("Window start date cannot be after end date.")

    coins_trades, current_date = [], start_date
    removed_out_of_day_rows = 0

    while current_date <= end_date:
        day_folder = Path(f"{module}/HistoricalTrades") / str(current_date)
        if not day_folder.exists():
            raise FileNotFoundError(f"Missing folder: {day_folder}")

        parquet_files = sorted(day_folder.glob("*.parquet"))
        if not parquet_files:
            raise FileNotFoundError(f"No files in: {day_folder}")

        observed_symbols = set()
        for file in parquet_files:
            coin_name = file.name.split("_")[0]
            if coin_name not in SYMBOLS_ID:
                continue

            # Getting the data from the .parquet files
            database = pq.read_table(file, columns=["timestamp", "price"]).to_pandas()

            # Normalize the timestamps present in the databases.
            database["timestamp"] = NormalizeTimestampSeries(database["timestamp"])

            # Drop everything except timestamp and price collumns.
            database = database.dropna(subset=["timestamp", "price"])

            # Check that the price is positive and finite.
            database = database[
                np.isfinite(database["price"]) & (database["price"] > 0.0)
            ].copy()
            if len(database) == 0:
                continue

            day_mask = BuildDayTimestampMask(
                database["timestamp"].to_numpy(copy=False), current_date
            )
            removed_out_of_day_rows += int(len(database) - np.count_nonzero(day_mask))

            # Keeping only the trades that correspond to their respective day folders.
            database = database.loc[day_mask].copy()
            if len(database) == 0:
                continue

            observed_symbols.add(coin_name)
            database["coin_id"] = SYMBOLS_ID[coin_name]
            coins_trades.append(database[["timestamp", "price", "coin_id"]])

        # Every tracked symbol contributes to the market crash counter,
        # including those whose capital allocation is inactive.
        missing = set(SYMBOLS_ID) - observed_symbols
        if missing:
            raise RuntimeError(
                f"Missing valid market data on {current_date}: {', '.join(sorted(missing))}"
            )
        current_date += timedelta(days=1)

    if not coins_trades:
        raise RuntimeError(f"No trades found for {WINDOW_ID}.")

    # Generating the prices and coins np arrays we need for the analysis.
    coins_trades = pd.concat(coins_trades, ignore_index=True)
    coins_trades = coins_trades.sort_values(["timestamp", "coin_id"], kind="mergesort")
    prices = coins_trades["price"].to_numpy(dtype=np.float64)
    coins = coins_trades["coin_id"].to_numpy(dtype=np.int8)

    print(
        f"LOADED DATA | Rows: {len(coins_trades):,} | Removed out of day: {removed_out_of_day_rows:,}"
    )
    if return_timestamps:
        return coins_trades["timestamp"].to_numpy(copy=True), prices, coins
    return prices, coins


def GenerateMarketCrashValues(MINIMUM, MAXIMUM, MC_DIV):
    """Generate the range of values for the given parameter (MIN_MC/MAX_MC)"""
    if MC_DIV <= 0:
        raise ValueError("MC_DIV must be greater than zero.")
    if MINIMUM > MAXIMUM:
        raise ValueError("Min MC cannot be greater than Max MC.")
    first_value = ((int(MINIMUM) + MC_DIV - 1) // MC_DIV) * MC_DIV
    return list(range(first_value, int(MAXIMUM) + 1, MC_DIV))


def GenerateParameterValues(MINIMUM, MAXIMUM, STEP):
    """Generate the range of values for the given parameter (SD/GD/GI)"""
    if STEP <= 0:
        raise ValueError("STEP must be greater than zero.")
    if MINIMUM > MAXIMUM:
        raise ValueError("Min parameter cannot be greater than Max.")

    # Normalizing the values so that we get non-messy values (floating point math is messy).
    tolerance = abs(STEP) * 1e-9
    start_grid = int(np.ceil((MINIMUM - tolerance) / STEP))
    end_grid = int(np.floor((MAXIMUM + tolerance) / STEP))
    if start_grid > end_grid:
        return []

    # Getting the ammount of decimals to better round floating point values.
    text = np.format_float_positional(float(STEP), trim="-")
    if "." not in text:
        decimals = 0
    decimals = len(text.split(".", 1)[1])

    return [
        round(grid_value * STEP, decimals)
        for grid_value in range(start_grid, end_grid + 1)
    ]


def InitializeData(
    SD_MIN,
    GD_MIN,
    GI_MIN,
    SD_MAX,
    GD_MAX,
    GI_MAX,
    MIN_MC_LOWER,
    MIN_MC_UPPER,
    MAX_MC_LOWER,
    MAX_MC_UPPER,
    STEP,
    MC_DIV,
    WINDOW_ID,
    DOWNLOAD_MODULE="DownloadModule",
):
    sudden_decrease_values = GenerateParameterValues(SD_MIN, SD_MAX, STEP)
    gradual_decrease_values = GenerateParameterValues(GD_MIN, GD_MAX, STEP)
    gradual_increase_values = GenerateParameterValues(GI_MIN, GI_MAX, STEP)
    minimum_market_crash_values = GenerateMarketCrashValues(
        MIN_MC_LOWER, MIN_MC_UPPER, MC_DIV
    )
    maximum_market_crash_values = GenerateMarketCrashValues(
        MAX_MC_LOWER, MAX_MC_UPPER, MC_DIV
    )

    market_crash_ranges = [
        (m_min, m_max)
        for m_min in minimum_market_crash_values
        for m_max in maximum_market_crash_values
        if m_min <= m_max
    ]

    possible_combinations = [
        (sd, gd, gi, m_min, m_max)
        for sd in sudden_decrease_values
        for gd in gradual_decrease_values
        for gi in gradual_increase_values
        for m_min, m_max in market_crash_ranges
    ]
    if not possible_combinations:
        return None, None, None

    prices, coins = LoadWindowTrades(WINDOW_ID, module=DOWNLOAD_MODULE)
    return possible_combinations, prices, coins


def AnalyzeWindow(
    FOLDER,
    STEP,
    MC_DIV,
    TOP_N,
    PARAMETERS,
    PHASE,
    BATCH,
    analysis_root="AnalysisResults",
    download_module="DownloadModule",
    regime="bullish_regime"
):
    start = perf_counter()
    output_folder = Path(analysis_root) / FOLDER
    output_folder.mkdir(parents=True, exist_ok=True)
    output_path = output_folder / f"{PHASE}{BATCH}.parquet"

    if output_path.exists():
        print(f"Skipping existing analysis: {output_path}")
        return

    possible_combinations, prices, coins = InitializeData(
        *PARAMETERS, STEP, MC_DIV, FOLDER, DOWNLOAD_MODULE=download_module
    )
    if possible_combinations is None:
        print(f"No valid parameter combinations for {FOLDER}. Skipping analysis.")
        return

    price_shm, coin_shm = None, None

    try:
        price_shm = shared_memory.SharedMemory(create=True, size=prices.nbytes)
        coin_shm = shared_memory.SharedMemory(create=True, size=coins.nbytes)

        shared_prices = np.ndarray(
            prices.shape, dtype=prices.dtype, buffer=price_shm.buf
        )
        shared_coins = np.ndarray(coins.shape, dtype=coins.dtype, buffer=coin_shm.buf)
        shared_prices[:] = prices
        shared_coins[:] = coins

        SHARED_NAMES = [price_shm.name, coin_shm.name]
        SHARED_SHAPES = [shared_prices.shape, shared_coins.shape]
        SHARED_DTYPES = [shared_prices.dtype, shared_coins.dtype]

        Total = len(possible_combinations)

        # 1. Proportional CPU Limit
        cpu_count = os.cpu_count() or 1
        # Reserve 25% of cores for OS and the live bot (minimum 2)
        reserved_cores = max(2, int(cpu_count * 0.25))
        max_cpu_workers = max(1, cpu_count - reserved_cores)

        # 2. Available Memory Limit
        # Estimate ~100MB overhead per Python/Numba worker process
        estimated_worker_mb = 100
        available_mem_mb = psutil.virtual_memory().available / (1024 * 1024)
        # Leave a 500MB absolute safety buffer for the system
        safe_mem_mb = max(0, available_mem_mb - 500)
        max_mem_workers = max(1, int(safe_mem_mb // estimated_worker_mb))

        # 3. Task Chunking Limit
        # Don't spawn workers that will just sit idle because of chunk sizes
        max_task_workers = max(1, math.ceil(Total / POOL_CHUNKSIZE))

        # 4. Final Calculation
        PROCESSES = min(
            max_cpu_workers, max_mem_workers, max_task_workers, MAX_PROCESSES
        )

        print(
            f"Spawned {PROCESSES} processes "
            f"(CPU Bound: {max_cpu_workers}, Mem Bound: {max_mem_workers}, Task Bound: {max_task_workers})"
        )

        UPDATE_INTERVAL = max(1, Total // 100)
        POOL_START = perf_counter()

        top_results, tie_breaker = [], 0

        active_coins = BuildActiveCoinMask(regime)

        with Pool(
            processes=PROCESSES,
            initializer=InitializeWorker,
            initargs=(SHARED_NAMES, SHARED_SHAPES, SHARED_DTYPES, active_coins),
        ) as pool:
            for i, Result in enumerate(
                pool.imap_unordered(
                    WorkerWrapper, possible_combinations, chunksize=POOL_CHUNKSIZE
                ),
                start=1,
            ):
                if Result is not None:
                    Result.update(
                        {"Window_ID": FOLDER, "Phase": PHASE, "Batch_ID": int(BATCH)}
                    )
                    profit = Result["Average_Profit"]
                    tie_breaker += 1
                    item = (profit, tie_breaker, Result)

                    if len(top_results) < TOP_N:
                        heapq.heappush(top_results, item)
                    elif profit > top_results[0][0]:
                        heapq.heapreplace(top_results, item)

                if i % UPDATE_INTERVAL == 0 or i == Total:
                    elapsed = perf_counter() - POOL_START
                    speed = i / elapsed if elapsed > 0 else 0.0
                    print(
                        f"{i:,}/{Total:,} ({i/Total*100:.2f}%) | {speed:.2f} comb/sec"
                    )

        results = sorted(
            [r for p, t, r in top_results],
            key=lambda x: x["Average_Profit"],
            reverse=True,
        )
        df = (
            pd.DataFrame(results)[RESULT_COLUMNS]
            if results
            else pd.DataFrame(columns=RESULT_COLUMNS)
        )
        pq.write_table(
            pa.Table.from_pandas(df, preserve_index=False),
            output_path,
            compression="zstd",
        )

        print(f"Saved {len(df):,} winning strategies to: {output_path}")
        print(f"Finished Analysis in: {perf_counter() - start:.2f} seconds")

    finally:
        if price_shm:
            price_shm.close()
            price_shm.unlink()
        if coin_shm:
            coin_shm.close()
            coin_shm.unlink()
