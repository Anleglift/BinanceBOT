from multiprocessing import Pool, TimeoutError
import pyarrow.parquet as pa
import os


# Sudden Decrease, Gradual Decrease and Gradual Increase
def AnalyzeHistoricalTrades(SD, GD, GI):
    print(
        f"Analyzing trades with Sudden Decrease: {SD:.2f}%, Gradual Decrease: {GD:.2f}%, Gradual Increase: {GI:.2f}%"
    )

    Files = os.listdir("HistoricalTrades")
    Profit = 0

    Result = ""
    for file in Files:
        if file.endswith(".parquet"):
            # Read the parquet file
            table = pa.read_table(f"HistoricalTrades/{file}")

            # Phase index
            Phase = 0

            # Money and shares bought
            Shares_Bought = 0
            Money = 500

            # Analytics
            Last_Money = Money
            Changes = []

            last_price = table.to_pandas().price[0]
            for price in table.to_pandas().price[1:]:
                change = (price - last_price) * 100 / last_price

                if Phase == 0:
                    if change <= -SD:
                        Phase = 1

                if Phase == 1:
                    if change >= GI:
                        Shares_Bought = Money / price
                        Phase = 2

                if Phase == 2:
                    if change <= -GD:
                        Money = Shares_Bought * price

                        Phase = 0

                Money_Change = (Money - Last_Money) * 100 / Last_Money
                if Money_Change:
                    Changes.append(f"{Money_Change:.2f}%")

            Profit += (Money - 500) * 100 / 500
            Result += f"Final Money after analyzing {file}: {Money:.2f} (Initial: 500.00) Changes: {"->".join(Changes)}\n"

    Profit /= len(Files)
    if Profit:
        with open(
            f"ComputationalAnalysis/Results_P{Profit:.2f}_SD{SD:.2f}_GD{GD:.2f}_GI{GI:.2f}.txt",
            "w",
        ) as f:
            f.write(Result)

    print(
        f"Finished analyzing trades with Sudden Decrease: {SD:.2f}%, Gradual Decrease: {GD:.2f}%, Gradual Increase: {GI:.2f}% -> Profit: {Profit:.2f}%"
    )


if __name__ == "__main__":
    MAXIMUM_SD = 2.0
    MAXIMUM_GD = 1.0
    MAXIMUM_GI = 1.0

    PROCESSES = 30

    STEP = 0.1

    possible_combinations = []

    sudden_decrease = 0.0
    while sudden_decrease <= MAXIMUM_SD + STEP:
        gradual_decrease = 0.0
        while gradual_decrease <= MAXIMUM_GD + STEP:
            gradual_increase = 0.0
            while gradual_increase <= MAXIMUM_GI + STEP:
                possible_combinations.append(
                    (sudden_decrease, gradual_decrease, gradual_increase)
                )
                gradual_increase += STEP
            gradual_decrease += STEP
        sudden_decrease += STEP

    Total = len(possible_combinations)

    with Pool(processes=PROCESSES) as pool:
        while possible_combinations:
            try:
                multiple_processes = []
                for i in range(PROCESSES):
                    if possible_combinations:
                        multiple_processes.append(
                            pool.apply_async(
                                AnalyzeHistoricalTrades, possible_combinations.pop()
                            )
                        )

                [res.get(timeout=300) for res in multiple_processes]
                print(
                    f"Finished analyzing {Total - len(possible_combinations)}/{Total} combinations"
                )
            except TimeoutError:
                print(
                    f"Timeout occurred for Sudden Decrease: {sudden_decrease}%, Gradual Decrease: {gradual_decrease}%, Gradual Increase: {gradual_increase}%"
                )
