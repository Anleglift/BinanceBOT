from multiprocessing import Pool, TimeoutError
import pyarrow.parquet as pq
import pyarrow as pa
import pandas as pd
import json
import os


# Sudden Decrease, Gradual Decrease and Gradual Increase
def AnalyzeHistoricalTrades(SD, GD, GI, PARQUET_DATA, FILE_NAMES, RESULTS_FOLDER):
    print(
        f"Analyzing trades with Sudden Decrease: {SD:.2f}%, Gradual Decrease: {GD:.2f}%, Gradual Increase: {GI:.2f}%"
    )

    Profit = 0

    Result = {"Coin": [], "Final_Money": [], "Changes": []}
    for i, database in enumerate(PARQUET_DATA):
        # Phase index
        Phase = 0

        reference_price = database[0]
        lowest_price = database[0]
        highest_rebound_price = database[0]

        Money = 500.0
        Shares_Bought = 0.0
        Last_Money = Money

        Changes = []
        for price in database[1:]:
            # Waiting for the sudden decrease to occur
            if Phase == 0:
                # keep track of the highest reference price to calculate the percentage change
                if price > reference_price:
                    reference_price = price

                change = (price - reference_price) * 100 / reference_price
                # Sudden drop detected, move to phase 1
                if change <= -SD:
                    lowest_price = price
                    Phase = 1

            # Waiting for the gradual increase to occur
            elif Phase == 1:
                # keep track of the lowest reference price to calculate the percentage change
                if price < lowest_price:
                    lowest_price = price

                change = (price - lowest_price) * 100 / lowest_price
                # Gradual increase detected, buy shares and move to phase 2
                if change >= GI:
                    # BUY
                    Shares_Bought = Money / price

                    highest_rebound_price = price
                    Phase = 2

            # Waiting for the gradual decrease to occur
            elif Phase == 2:
                if price > highest_rebound_price:
                    highest_rebound_price = price

                change = (price - highest_rebound_price) * 100 / highest_rebound_price
                # Gradual decrease detected, sell shares and move to phase 0
                if change <= -GD:
                    Money = Shares_Bought * price

                    Money_Change = (Money - Last_Money) * 100 / Last_Money
                    Changes.append(f"{Money_Change:.4f}%")
                    Last_Money = Money

                    reference_price = price
                    lowest_price = price
                    highest_rebound_price = price

                    Phase = 0

        Profit += (Money - 500) * 100 / 500

        Result["Coin"].append(FILE_NAMES[i].split("_")[0])
        Result["Final_Money"].append(Money)
        Result["Changes"].append(" -> ".join(Changes))

    sorted_indices = sorted(
        range(len(Result["Final_Money"])),
        key=lambda i: Result["Final_Money"][i],
        reverse=True,
    )

    Result = {key: [Result[key][i] for i in sorted_indices] for key in Result}

    Profit /= len(PARQUET_DATA)
    if Profit:
        df = pd.DataFrame(Result)
        Database_Results = pa.Table.from_pandas(df)
        pq.write_table(
            Database_Results,
            f"{RESULTS_FOLDER}/P{Profit:.2f}_SD{SD:.2f}_GD{GD:.2f}_GI{GI:.2f}.parquet",
        )

    print(
        f"Finished analyzing trades with Sudden Decrease: {SD:.2f}%, Gradual Decrease: {GD:.2f}%, Gradual Increase: {GI:.2f}% -> Profit: {Profit:.2f}%"
    )


# DEFAULT VALUES

# MINIMUM_SD = 0.5
# MINIMUM_GD = 0.5
# MINIMUM_GI = 0.0

# MAXIMUM_SD = 10.0
# MAXIMUM_GD = 5.0
# MAXIMUM_GI = 5.0

# STEP = 0.5

if __name__ == "__main__":
    MINIMUM_SD = 1.5
    MINIMUM_GD = 0.5
    MINIMUM_GI = 0.0

    MAXIMUM_SD = 3.5
    MAXIMUM_GD = 2.5
    MAXIMUM_GI = 1.0

    STEP = 0.1

    PROCESSES = 25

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
                possible_combinations.append(
                    (sudden_decrease, gradual_decrease, gradual_increase)
                )
                gradual_increase += STEP
            gradual_decrease += STEP
        sudden_decrease += STEP

    Total = len(possible_combinations)

    databases = []
    file_names = []
    for file in os.listdir("HistoricalTrades"):
        if file.endswith(".parquet"):
            table = pq.read_table(f"HistoricalTrades/{file}")
            database = table.to_pandas().price.astype(float).to_numpy()

            file_names.append(file)
            databases.append(database)

    with Pool(processes=PROCESSES) as pool:
        while possible_combinations:
            try:
                multiple_processes = []
                for i in range(PROCESSES):
                    if possible_combinations:
                        combination = possible_combinations.pop()

                        args = (
                            combination[0],
                            combination[1],
                            combination[2],
                            databases,
                            file_names,
                            RESULTS_FOLDER,
                        )
                        multiple_processes.append(
                            pool.apply_async(AnalyzeHistoricalTrades, args)
                        )

                [res.get(timeout=60) for res in multiple_processes]
                print(
                    f"Finished analyzing {Total - len(possible_combinations)}/{Total} combinations"
                )
            except TimeoutError:
                print(
                    f"Timeout occurred for Sudden Decrease: {sudden_decrease}%, Gradual Decrease: {gradual_decrease}%, Gradual Increase: {gradual_increase}%"
                )
