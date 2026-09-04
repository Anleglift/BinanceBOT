from multiprocessing import Pool, TimeoutError, shared_memory
import pyarrow.parquet as pq
from numba import njit
import pyarrow as pa
import pandas as pd
import numpy as np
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

WORKER_COINS_TRADES = None
WORKER_SHM = None
WORKER_COINS = None
WORKER_RESULTS_FOLDER = None


def InitializeWorker(shared_name, shape, dtype, COINS, results_folder):
    print("INITIALISING WORKER")

    # Trade data
    global WORKER_COINS_TRADES
    global WORKER_SHM

    WORKER_SHM = shared_memory.SharedMemory(name=shared_name)
    WORKER_COINS_TRADES = np.ndarray(shape, dtype=dtype, buffer=WORKER_SHM.buf)

    # Coin and output data
    global WORKER_COINS
    global WORKER_RESULTS_FOLDER

    WORKER_COINS = COINS
    WORKER_RESULTS_FOLDER = results_folder

    print("FINISHED INITIALISING WORKER")


@njit
def AnalyzeTrades(prices, coins, SD, GD, GI):
    size = 29

    phase = np.zeros(size, dtype=np.int8)
    reference = np.zeros(size, dtype=np.float64)
    lowest = np.zeros(size, dtype=np.float64)
    highest = np.zeros(size, dtype=np.float64)

    money = np.full(size, 500.0)
    shares = np.zeros(size)

    changes = np.zeros((size, 10000), dtype=np.float32)
    change_count = np.zeros(size, dtype=np.int32)

    initialized = np.zeros(size, dtype=np.bool_)

    for i in range(len(prices)):

        coin = coins[i]
        price = prices[i]

        if not initialized[coin]:
            reference[coin] = price
            lowest[coin] = price
            highest[coin] = price
            initialized[coin] = True
            continue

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
                shares[coin] = money[coin] / price
                highest[coin] = price
                phase[coin] = 2

        else:  # phase == 2

            if price > highest[coin]:
                highest[coin] = price

            change = (price - highest[coin]) / highest[coin] * 100

            if change <= -GD:

                money[coin] = shares[coin] * price

                money_change = (money[coin] - 500) / 500 * 100

                idx = change_count[coin]

                if idx < 10000:
                    changes[coin, idx] = money_change
                    change_count[coin] += 1

                reference[coin] = price
                lowest[coin] = price
                highest[coin] = price

                phase[coin] = 0

    return money, changes, change_count


# Sudden Decrease, Gradual Decrease and Gradual Increase
def AnalyzeHistoricalTrades(SD, GD, GI, MIN_MC, MAX_MC):
    try:
        TRADE_DATA = WORKER_COINS_TRADES
        RESULTS_FOLDER = WORKER_RESULTS_FOLDER

        # Initialising the coin and price numpy arrays
        prices = TRADE_DATA[:, 1]
        coins = TRADE_DATA[:, 8].astype(np.int8)

        money, changes, change_count = AnalyzeTrades(prices, coins, SD, GD, GI)

        Average_Profit = 0
        Result = {"Coin": [], "Final_Money": [], "Changes": []}
        for coin in SYMBOLS_ID.values():
            Result["Coin"].append(coin)
            Result["Final_Money"].append(money[coin])
            Average_Profit += (money[coin] - 500) * 100 / 500
            Result["Changes"].append(
                " -> ".join(
                    f"{change:.4f}%" for change in changes[coin, : change_count[coin]]
                )
            )

        sorted_indices = sorted(
            range(len(Result["Final_Money"])),
            key=lambda i: Result["Final_Money"][i],
            reverse=True,
        )

        Result = {key: [Result[key][i] for i in sorted_indices] for key in Result}

        Average_Profit /= len(SYMBOLS_ID.values())
        if Average_Profit:
            df = pd.DataFrame(Result)
            Database_Results = pa.Table.from_pandas(df)
            pq.write_table(
                Database_Results,
                f"{RESULTS_FOLDER}/P{Average_Profit:.2f}_SD{SD:.2f}_GD{GD:.2f}_GI{GI:.2f}.parquet",
            )

        print(
            f"Analyzed trades with Sudden Decrease: {SD:.2f}%,\nGradual Decrease: {GD:.2f}%,\nGradual Increase: {GI:.2f}%,\nMinimum Market Crash: {MIN_MC},\nMaximum Market Crash: {MAX_MC},\nPROFIT --> {Average_Profit:.2f}%\n"
        )
    except Exception as e:
        print(
            f"There has been an error for analytics of trades with Sudden Decrease: {SD:.2f}%,\nGradual Decrease: {GD:.2f}%,\nGradual Increase: {GI:.2f}%,\nMinimum Market Crash: {MIN_MC},\nMaximum Market Crash: {MAX_MC},\nERROR --> {e}"
        )


# DEFAULT VALUES

# MINIMUM_SD = 0.5
# MINIMUM_GD = 0.5
# MINIMUM_GI = 0.0
# MAXIMUM_SD = 10.0
# MAXIMUM_GD = 5.0
# MAXIMUM_GI = 5.0
# STEP = 0.5


def InitializeData():
    global WORKER_COINS_TRADES
    global WORKER_COINS
    global WORKER_RESULTS_FOLDER

    COINS = os.listdir("HistoricalTrades")

    #######################################################
    # INITIALIZE ALL POSSIBLE COMBINATIONS FOR PARAMETERS #
    #######################################################

    MINIMUM_SD = 1.5
    MINIMUM_GD = 0.6
    MINIMUM_GI = 0.0

    MAXIMUM_SD = 2.4
    MAXIMUM_GD = 2.2
    MAXIMUM_GI = 0.8

    STEP = 0.01

    RESULTS_FOLDER = f"ComputationalAnalysis_SD{MINIMUM_SD}-{MAXIMUM_SD}_GD{MINIMUM_GD}-{MAXIMUM_GD}_GI{MINIMUM_GI}-{MAXIMUM_GI}_Step{STEP}"
    if not os.path.exists(RESULTS_FOLDER):
        os.makedirs(RESULTS_FOLDER)

    possible_combinations = []

    sudden_decrease = MINIMUM_SD
    while sudden_decrease <= MAXIMUM_SD:

        gradual_decrease = MINIMUM_GD
        while gradual_decrease <= MAXIMUM_GD:

            gradual_increase = MINIMUM_GI
            while gradual_increase <= MAXIMUM_GI:

                # for MIN_MC in [x for x in range(1) if x % 5 == 0]:
                #     for MAX_MC in [x for x in range(1) if x % 5 == 0]:
                #         if MIN_MC < MAX_MC:
                possible_combinations.append(
                    (
                        sudden_decrease,
                        gradual_decrease,
                        gradual_increase,
                        0,
                        0,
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
        if file.endswith(".parquet"):
            table = pq.read_table(f"HistoricalTrades/{file}")

            database = table.to_pandas()
            coin_name = file.split("_")[0]
            database["coin_id"] = SYMBOLS_ID[coin_name]
            coins_trades.append(database)

    coins_trades = pd.concat(coins_trades, ignore_index=True)
    coins_trades = coins_trades.sort_values("timestamp").to_numpy(dtype=np.float64)

    WORKER_COINS = []
    for coin in COINS:
        coin_name = coin.split("_")[0]
        WORKER_COINS.append(coin_name)

    WORKER_COINS_TRADES = coins_trades
    WORKER_RESULTS_FOLDER = RESULTS_FOLDER

    print(
        f"TOTAL POSSIBLE COMBINATIONS: {len(possible_combinations)}\nTOTAL TRADES: {len(coins_trades)}\nNEEDED RENDITIONS: {len(possible_combinations)/25}\n"
    )
    return possible_combinations, WORKER_COINS, coins_trades, RESULTS_FOLDER


if __name__ == "__main__":
    print("INITIALISING DATA\n")
    possible_combinations, WORKER_COINS, coins_trades, RESULTS_FOLDER = InitializeData()
    print("INITIALISED DATA\n")

    # Putting all the trades in shared memory.
    shm = shared_memory.SharedMemory(create=True, size=coins_trades.nbytes)
    shared_array = np.ndarray(
        coins_trades.shape, dtype=coins_trades.dtype, buffer=shm.buf
    )
    shared_array[:] = coins_trades[:]

    SHARED_NAME = shm.name
    SHARED_SHAPE = coins_trades.shape
    SHARED_DTYPE = coins_trades.dtype

    print("DTYPE:", coins_trades.dtype)
    print("SHAPE:", coins_trades.shape)
    print("NBYTES:", coins_trades.nbytes)

    CPU_COUNT = os.cpu_count() or 1
    PROCESSES = min(max(1, CPU_COUNT - 2), 8)
    print(f"Spawned {PROCESSES} processes")

    Total = len(possible_combinations)

    try:
        with Pool(
            processes=PROCESSES,
            initializer=InitializeWorker,
            initargs=(
                SHARED_NAME,
                SHARED_SHAPE,
                SHARED_DTYPE,
                WORKER_COINS,
                RESULTS_FOLDER,
            ),
        ) as pool:
            while possible_combinations:
                try:
                    multiple_processes = []
                    for i in range(PROCESSES):
                        if possible_combinations:
                            combination = possible_combinations.pop()

                            multiple_processes.append(
                                pool.apply_async(AnalyzeHistoricalTrades, combination)
                            )

                    [res.get(timeout=300) for res in multiple_processes]
                    print(
                        f"Finished analyzing {Total - len(possible_combinations)}/{Total} combinations"
                    )
                except TimeoutError:
                    print(f"Timeout occurred")
    finally:
        shm.close()
        shm.unlink()
