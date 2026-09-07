import pyarrow.parquet as pq
import pandas as pd
import os


def WriteStatistics(Phase, df, grouped, best, top_n, output_path="AnalysisResults"):
    os.makedirs(output_path, exist_ok=True)

    stats_file = os.path.join(output_path, f"{Phase}_Statistics.txt")

    with open(stats_file, "w") as file:

        file.write("=" * 70 + "\n")
        file.write(f"{Phase.upper()} ANALYSIS STATISTICS\n")
        file.write("=" * 70 + "\n\n")

        # --------------------------------------------------
        # GENERAL
        # --------------------------------------------------

        file.write("GENERAL\n")
        file.write("-" * 70 + "\n")
        file.write(f"Total strategy results: {len(df):,}\n")
        file.write(f"Unique parameter combinations: {len(grouped):,}\n")
        file.write(f"Selected top strategies: {top_n:,}\n")
        file.write(f"Selected percentage: " f"{top_n / len(grouped) * 100:.4f}%\n\n")

        # --------------------------------------------------
        # ALL STRATEGIES
        # --------------------------------------------------

        file.write("ALL STRATEGIES\n")
        file.write("-" * 70 + "\n")
        file.write(f"Mean profit:   {grouped['Mean_Profit'].mean():.4f}%\n")
        file.write(f"Median profit: {grouped['Mean_Profit'].median():.4f}%\n")
        file.write(f"Std profit:    {grouped['Mean_Profit'].std():.4f}%\n")
        file.write(f"Minimum:       {grouped['Mean_Profit'].min():.4f}%\n")
        file.write(f"Maximum:       {grouped['Mean_Profit'].max():.4f}%\n")

        # --------------------------------------------------
        # BEST STRATEGY
        # --------------------------------------------------

        best_strategy = grouped.iloc[0]

        file.write("BEST STRATEGY\n")
        file.write("-" * 70 + "\n")
        file.write(f"SD:      {best_strategy['SD']:.4f}%\n")
        file.write(f"GD:      {best_strategy['GD']:.4f}%\n")
        file.write(f"GI:      {best_strategy['GI']:.4f}%\n")
        file.write(f"MIN_MC:  {int(best_strategy['MIN_MC'])}\n")
        file.write(f"MAX_MC:  {int(best_strategy['MAX_MC'])}\n")
        file.write(f"Mean:    {best_strategy['Mean_Profit']:.4f}%\n")
        file.write(f"Median:  {best_strategy['Median_Profit']:.4f}%\n")
        file.write(f"Minimum: {best_strategy['Min_Profit']:.4f}%\n")
        file.write(f"Maximum: {best_strategy['Max_Profit']:.4f}%\n")
        file.write(f"Win rate:{best_strategy['Win_Rate'] * 100:.2f}%\n")
        file.write(f"Std:     {best_strategy['Std_Profit']:.4f}%\n")
        file.write(f"Score:   {best_strategy['Score']:.4f}\n\n")

        # --------------------------------------------------
        # PARAMETER DISTRIBUTIONS
        # --------------------------------------------------

        file.write("\n\nTOP STRATEGY PARAMETER RANGES\n")
        file.write("-" * 70 + "\n")

        for parameter in [
            "SD",
            "GD",
            "GI",
            "MIN_MC",
            "MAX_MC",
        ]:
            series = best[parameter]
            file.write(
                f"\n{parameter}\n"
                f"  Minimum: {series.min():.4f}\n"
                f"  5%:     {series.quantile(0.05):.4f}\n"
                f"  25%:    {series.quantile(0.25):.4f}\n"
                f"  Median: {series.median():.4f}\n"
                f"  75%:    {series.quantile(0.75):.4f}\n"
                f"  95%:    {series.quantile(0.95):.4f}\n"
                f"  Maximum: {series.max():.4f}\n"
                f"  Mean:    {series.mean():.4f}\n"
                f"  Std:     {series.std():.4f}\n"
            )


def ResultBias(Phase, Top_Percentage):

    all_results = []

    for root, dirs, files in os.walk("AnalysisResults"):
        for file in files:
            print(file, dirs, root)
            if file == f"{Phase}.parquet":
                table = pq.read_table(f"{root}/{file}")
                df = table.to_pandas()
                all_results.append(df)

    if len(all_results) == 0:
        raise ValueError(f"No {Phase} result files were found.")

    # Combine all windows
    df = pd.concat(all_results, ignore_index=True)

    # Aggregate identical parameter combinations
    grouped = (
        df.groupby(["SD", "GD", "GI", "MIN_MC", "MAX_MC"])["Average_Profit"]
        .agg(
            Mean_Profit="mean",
            Median_Profit="median",
            Std_Profit="std",
            Min_Profit="min",
            Max_Profit="max",
            Count="count",
        )
        .reset_index()
    )

    # Win rate
    win_rate = (
        df.assign(Win=df["Average_Profit"] > 0)
        .groupby(["SD", "GD", "GI", "MIN_MC", "MAX_MC"])["Win"]
        .mean()
        .reset_index(name="Win_Rate")
    )

    grouped = grouped.merge(
        win_rate,
        on=["SD", "GD", "GI", "MIN_MC", "MAX_MC"],
    )

    # Replace NaN std when there is only one result
    grouped["Std_Profit"] = grouped["Std_Profit"].fillna(0)

    # Create a robustness score
    grouped["Score"] = (
        grouped["Mean_Profit"] * 1.0
        + grouped["Median_Profit"] * 0.5
        + grouped["Min_Profit"] * 0.5
        + grouped["Win_Rate"] * 5.0
        - grouped["Std_Profit"] * 0.5
    )

    # Sort by robustness score
    grouped = grouped.sort_values("Score", ascending=False)

    # Take best X%
    top_n = max(1, len(grouped) // Top_Percentage)

    best = grouped.iloc[:top_n]

    WriteStatistics(Phase, df, grouped, best, top_n)

    # Ignore extreme 5%
    minimum_SD = best["SD"].quantile(0.05)
    maximum_SD = best["SD"].quantile(0.95)

    minimum_GD = best["GD"].quantile(0.05)
    maximum_GD = best["GD"].quantile(0.95)

    minimum_GI = best["GI"].quantile(0.05)
    maximum_GI = best["GI"].quantile(0.95)

    return (
        minimum_SD,
        minimum_GD,
        minimum_GI,
        maximum_SD,
        maximum_GD,
        maximum_GI,
    )
