from multiprocessing import Pool, shared_memory
from datetime import datetime, timedelta
from time import perf_counter
import pyarrow.parquet as pq
from pathlib import Path
from numba import njit
import pyarrow as pa
import pandas as pd
import numpy as np
import heapq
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

COINS_SHM = None
PRICES_SHM = None

WORKER_COINS_TRADES = None
WORKER_PRICES_TRADES = None
WORKER_COINS = None


def InitializeWorker(shared_name, shape, dtype, COINS):
    # Prices trade data
    global WORKER_PRICES_TRADES
    global PRICES_SHM

    PRICES_SHM = shared_memory.SharedMemory(name=shared_name[0])
    WORKER_PRICES_TRADES = np.ndarray(shape[0], dtype=dtype[0], buffer=PRICES_SHM.buf)

    # Coins trade data
    global WORKER_COINS_TRADES
    global COINS_SHM

    COINS_SHM = shared_memory.SharedMemory(name=shared_name[1])
    WORKER_COINS_TRADES = np.ndarray(shape[1], dtype=dtype[1], buffer=COINS_SHM.buf)

    # Coin and output data
    global WORKER_COINS

    WORKER_COINS = COINS


@njit
def AnalyzeTrades(prices, coins, SD, GD, GI, MIN_MC, MAX_MC):
    TRADING_FEE = 0.00150

    size = 29

    phase = np.zeros(size, dtype=np.int8)

    reference = np.zeros(size, dtype=np.float64)
    lowest = np.zeros(size, dtype=np.float64)
    highest = np.zeros(size, dtype=np.float64)

    money = np.full(size, 500.0)
    shares = np.zeros(size)
    last_price = np.zeros(size)

    # changes = np.zeros((size, 10000), dtype=np.float32)
    change_count = np.zeros(size, dtype=np.int32)

    initialized = np.zeros(size, dtype=np.bool_)

    market_reference = np.zeros(size, dtype=np.float64)
    market_lowest = np.zeros(size, dtype=np.float64)
    market_crashing = np.zeros(size, dtype=np.bool_)
    crashing_counter = 0

    for i in range(len(prices)):

        coin = coins[i]
        price = prices[i]

        last_price[coin] = price

        if not initialized[coin]:
            reference[coin] = price
            lowest[coin] = price
            highest[coin] = price

            market_reference[coin] = price
            market_lowest[coin] = price

            initialized[coin] = True
            continue

        market_crash_count = crashing_counter
        if not market_crashing[coin]:

            # Track latest/highest reference price
            if price > market_reference[coin]:
                market_reference[coin] = price

            market_change = (
                (price - market_reference[coin]) / market_reference[coin] * 100
            )

            # Coin enters market crash
            if market_change <= -SD:
                market_crashing[coin] = True
                market_lowest[coin] = price

                crashing_counter += 1

            market_crash_count = crashing_counter

        else:

            # Track lowest point of crash
            if price < market_lowest[coin]:
                market_lowest[coin] = price

            market_rebound = (price - market_lowest[coin]) / market_lowest[coin] * 100

            if market_rebound >= GI:
                market_crash_count = crashing_counter

                market_crashing[coin] = False
                crashing_counter -= 1

                # Begin a fresh market cycle
                market_reference[coin] = price
                market_lowest[coin] = price

            else:
                market_crash_count = crashing_counter

        if phase[coin] == 0:

            if price > reference[coin]:
                reference[coin] = price

            change = (price - reference[coin]) / reference[coin] * 100

            if change <= -SD:
                lowest[coin] = price
                phase[coin] = 1

        elif phase[coin] == 1:

            if price < lowest[coin]:
                lowest[coin] = price

            change = (price - lowest[coin]) / lowest[coin] * 100
            if change >= GI:
                should_buy = MIN_MC <= market_crash_count <= MAX_MC

                if should_buy:
                    shares[coin] = (money[coin] * (1 - TRADING_FEE)) / price

                    highest[coin] = price
                    phase[coin] = 2
                else:
                    reference[coin] = price
                    lowest[coin] = price
                    highest[coin] = price

                    phase[coin] = 0

        else:  # phase == 2

            if price > highest[coin]:
                highest[coin] = price

            change = (price - highest[coin]) / highest[coin] * 100

            if change <= -GD:
                money[coin] = shares[coin] * price * (1 - TRADING_FEE)
                change_count[coin] += 1

                reference[coin] = price
                lowest[coin] = price
                highest[coin] = price

                phase[coin] = 0

    final_money = money.copy()

    for coin in range(size):
        if phase[coin] == 2:
            final_money[coin] = shares[coin] * last_price[coin]

    return money, final_money, change_count, phase, initialized


# Sudden Decrease, Gradual Decrease and Gradual Increase
def AnalyzeHistoricalTrades(SD, GD, GI, MIN_MC, MAX_MC):
    try:
        money, final_money, change_count, phase, initialized = AnalyzeTrades(
            WORKER_PRICES_TRADES, WORKER_COINS_TRADES, SD, GD, GI, MIN_MC, MAX_MC
        )

        Results = []
        for coin in SYMBOLS_ID.values():
            Results.append(
                {
                    "ID": int(coin),
                    "Final Portfolio": float(final_money[coin]),
                    "Realized Money": float(money[coin]),
                    "Open Position": bool(phase[coin] == 2),
                    "Trade Count": int(change_count[coin]),
                }
            )
        Results.sort(key=lambda x: x["Final Portfolio"], reverse=True)

        active_coin_count = int(np.sum(initialized))
        open_position_count = int(np.sum((phase == 2) & initialized))
        if active_coin_count > 0:
            open_position_rate = open_position_count / active_coin_count * 100
        else:
            open_position_rate = 0.0
        total_trade_count = int(np.sum(change_count[initialized]))

        if active_coin_count > 0:
            Average_Profit = np.mean((final_money[initialized] - 500.0) / 500.0 * 100.0)
        else:
            Average_Profit = 0.0

        return {
            "SD": SD,
            "GD": GD,
            "GI": GI,
            "MIN_MC": MIN_MC,
            "MAX_MC": MAX_MC,
            "Average_Profit": Average_Profit,
            "Open_Position_Count": open_position_count,
            "Open_Position_Rate": open_position_rate,
            "Total_Trade_Count": total_trade_count,
            "Active_Coin_Count": active_coin_count,
            "Statistics": Results,
        }
    except Exception as e:
        print(
            f"There has been an error for analytics of trades with Sudden Decrease: {SD:.2f}%,\nGradual Decrease: {GD:.2f}%,\nGradual Increase: {GI:.2f}%,\nMinimum Market Crash: {MIN_MC},\nMaximum Market Crash: {MAX_MC},\nERROR --> {e}"
        )


def InitializeData(
    MINIMUM_SD,
    MINIMUM_GD,
    MINIMUM_GI,
    MAXIMUM_SD,
    MAXIMUM_GD,
    MAXIMUM_GI,
    MIN_MC_MIN,
    MAX_MC_MIN,
    MIN_MC_MAX,
    MAX_MC_MAX,
    STEP,
    MC_DIV,
    DAY,
):
    global WORKER_COINS

    start_date = str(str(DAY).split("E")[0]).split("S")[1]
    end_date = str(DAY).split("E")[1]

    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")

    days = []
    current_day = start

    while current_day <= end:
        days.append(current_day.strftime("%Y-%m-%d"))
        current_day += timedelta(days=1)

    COINS = os.listdir(f"HistoricalTrades/{start_date}")

    #######################################################
    # INITIALIZE ALL POSSIBLE COMBINATIONS FOR PARAMETERS #
    #######################################################

    possible_combinations = []

    sudden_decrease = MINIMUM_SD
    while sudden_decrease <= MAXIMUM_SD:

        gradual_decrease = MINIMUM_GD
        while gradual_decrease <= MAXIMUM_GD:

            gradual_increase = MINIMUM_GI
            while gradual_increase <= MAXIMUM_GI:

                for MIN_MC in [
                    x for x in range(MIN_MC_MIN, MAX_MC_MIN + 1) if x % MC_DIV == 0
                ]:
                    for MAX_MC in [
                        x for x in range(MIN_MC_MAX, MAX_MC_MAX + 1) if x % MC_DIV == 0
                    ]:
                        if MIN_MC < MAX_MC:
                            possible_combinations.append(
                                (
                                    sudden_decrease,
                                    gradual_decrease,
                                    gradual_increase,
                                    MIN_MC,
                                    MAX_MC,
                                )
                            )

                gradual_increase += STEP

            gradual_decrease += STEP

        sudden_decrease += STEP

    ##################################################
    # INITIALIZE ALL COIN DATA FOR UPCOMING ANALYSIS #
    ##################################################

    coins_trades = []
    for file in COINS:
        for DAY in days:
            if file.endswith(".parquet"):
                table = pq.read_table(f"HistoricalTrades/{DAY}/{file}")

                database = table.to_pandas()
                coin_name = file.split("_")[0]
                database["coin_id"] = SYMBOLS_ID[coin_name]
                coins_trades.append(database)

    coins_trades = pd.concat(coins_trades, ignore_index=True)
    coins_trades = coins_trades.sort_values("timestamp")

    prices = coins_trades["price"].to_numpy(dtype=np.float64)
    coins = coins_trades["coin_id"].to_numpy(dtype=np.int8)

    WORKER_COINS = []
    for coin in COINS:
        coin_name = coin.split("_")[0]
        WORKER_COINS.append(coin_name)

    print(
        f"TOTAL POSSIBLE COMBINATIONS: {len(possible_combinations)}\nTOTAL TRADES: {len(coins_trades)}\nNEEDED RENDITIONS: {len(possible_combinations)/25}\n"
    )
    return possible_combinations, WORKER_COINS, prices, coins


def WorkerWrapper(args):
    return AnalyzeHistoricalTrades(*args)


def AnalyzeWindow(FOLDER, STEP, MC_DIV, TOP_N, PARAMETERS, PHASE, BATCH):
    start = perf_counter()

    if not Path(f"AnalysisResults/{FOLDER}").exists():
        os.mkdir(f"AnalysisResults/{FOLDER}")

    if Path(f"AnalysisResults/{FOLDER}/{PHASE}{BATCH}.parquet").exists():
        return

    (
        MINIMUM_SD,
        MINIMUM_GD,
        MINIMUM_GI,
        MAXIMUM_SD,
        MAXIMUM_GD,
        MAXIMUM_GI,
        MIN_MC_MIN,
        MAX_MC_MIN,
        MIN_MC_MAX,
        MAX_MC_MAX,
    ) = PARAMETERS

    possible_combinations, WORKER_COINS, prices, coins = InitializeData(
        MINIMUM_SD,
        MINIMUM_GD,
        MINIMUM_GI,
        MAXIMUM_SD,
        MAXIMUM_GD,
        MAXIMUM_GI,
        MIN_MC_MIN,
        MAX_MC_MIN,
        MIN_MC_MAX,
        MAX_MC_MAX,
        STEP,
        MC_DIV,
        FOLDER,
    )

    price_shm = shared_memory.SharedMemory(create=True, size=prices.nbytes)
    coin_shm = shared_memory.SharedMemory(create=True, size=coins.nbytes)

    try:
        # Putting all the trades in shared memory.
        shared_prices = np.ndarray(
            prices.shape, dtype=prices.dtype, buffer=price_shm.buf
        )
        shared_coins = np.ndarray(coins.shape, dtype=coins.dtype, buffer=coin_shm.buf)

        shared_prices[:] = prices
        shared_coins[:] = coins

        SHARED_NAMES = [price_shm.name, coin_shm.name]
        SHARED_SHAPES = [shared_prices.shape, shared_coins.shape]
        SHARED_DTYPES = [shared_prices.dtype, shared_coins.dtype]

        CPU_COUNT = os.cpu_count() or 1
        # PROCESSES = min(max(1, CPU_COUNT - 2), 8)
        PROCESSES = CPU_COUNT
        print(f"Spawned {PROCESSES} processes")

        Total = len(possible_combinations)
        UPDATE_INTERVAL = max(1, Total // 100)
        POOL_START = perf_counter()

        Results = []
        diferentiator = 0
        with Pool(
            processes=PROCESSES,
            initializer=InitializeWorker,
            initargs=(
                SHARED_NAMES,
                SHARED_SHAPES,
                SHARED_DTYPES,
                WORKER_COINS,
            ),
        ) as pool:
            for i, Result in enumerate(
                pool.imap_unordered(
                    WorkerWrapper,
                    possible_combinations,
                    chunksize=50,
                ),
                start=1,
            ):
                if Result is not None and Result["Average_Profit"] > 0:
                    profit = Result["Average_Profit"]
                    diferentiator += 1

                    item = (
                        profit,
                        diferentiator,
                        Result,
                    )

                    if len(Results) < TOP_N:
                        heapq.heappush(Results, item)
                    elif profit > Results[0][0]:
                        heapq.heapreplace(Results, item)

                if i % UPDATE_INTERVAL == 0 or i == Total:
                    elapsed = perf_counter() - POOL_START

                    speed = i / elapsed
                    remaining = (Total - i) / speed if speed > 0 else 0

                    print(
                        f"{i:,}/{Total:,} "
                        f"({i / Total * 100:.2f}%) | "
                        f"{speed:.2f} combinations/sec | "
                        f"ETA: {remaining / 60:.1f} min"
                    )

            Results = [result for profit, diferentiator, result in Results]
            Results.sort(key=lambda x: x["Average_Profit"], reverse=True)

            df = pd.DataFrame(Results)
            Database_Results = pa.Table.from_pandas(df)
            pq.write_table(
                Database_Results,
                f"AnalysisResults/{FOLDER}/{PHASE}{BATCH}.parquet",
            )

            end = perf_counter()
            print(f"Finished Analysis in: {end - start}")
    finally:
        price_shm.close()
        price_shm.unlink()

        coin_shm.close()
        coin_shm.unlink()
