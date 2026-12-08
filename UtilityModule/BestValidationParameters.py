from datetime import datetime
import pandas as pd
import json
import math

with open("TradingModule/Jobs/coins_regimes.json", "r") as f:
    REGIME_CONFIGS = json.load(f)


def AnalyzeValidationResults(base_dir, regime, top_n_show=10):
    if regime not in REGIME_CONFIGS:
        raise ValueError(
            f"Unknown regime '{regime}'. Choose from {list(REGIME_CONFIGS.keys())}"
        )

    config = REGIME_CONFIGS[regime]

    START_DATE, END_DATE = (
        str(str(base_dir).split("S")[1]).split("E")[0],
        str(base_dir).split("E")[1],
    )
    START_DATE, END_DATE = datetime.strptime(START_DATE, "%Y-%m-%d"), datetime.strptime(
        END_DATE, "%Y-%m-%d"
    )

    days_count = max(1, (END_DATE - START_DATE).days + 1)
    min_trades = days_count * config["min_trades_per_day"]
    max_trades = (
        days_count * config["max_trades_per_day"]
        if config["max_trades_per_day"] is not None
        else float("inf")
    )

    years_count = days_count / 365.25
    dynamic_max_dd = config["base_max_dd"] + (
        config["dd_annual_expansion"] * years_count
    )

    summary_files = list(base_dir.rglob("Summary.parquet"))
    if not summary_files:
        raise RuntimeError(f"No Summary.parquet files found in {base_dir}")

    records = []
    for i, filepath in enumerate(summary_files):
        try:
            df = pd.read_parquet(filepath)
            if df.empty:
                continue

            final_row = df.iloc[-1]
            if final_row.get("Metrics_Version") != 8:
                print(f"Skipping pre-v8 metrics: {filepath}")
                continue

            profit = float(final_row["Total_Profit_Percent"])
            max_dd = abs(float(final_row["Max_Drawdown_Percent"]))
            raw_sharpe = float(final_row["Sharpe_Ratio"])
            trades = int(final_row["Total_Trade_Count"])

            # 1. Calculate the annualized frequency of trades
            if days_count > 0 and trades > 0:
                trades_per_year = (trades / days_count) * 365.25
                annualized_sharpe = raw_sharpe * math.sqrt(trades_per_year)
            else:
                annualized_sharpe = 0.0

            # Calmar Ratio: Return per unit of Max Drawdown
            calmar = profit / max_dd if max_dd > 0 else (profit if profit > 0 else 0.0)

            records.append(
                {
                    "ID": i,
                    "Window": filepath.parent.parent.name,
                    "SD": float(final_row["SD"]),
                    "GD": float(final_row["GD"]),
                    "GI": float(final_row["GI"]),
                    "MIN_MC": int(final_row["MIN_MC"]),
                    "MAX_MC": int(final_row["MAX_MC"]),
                    "Profit_%": profit,
                    "Max_DD_%": max_dd,
                    "Calmar": calmar,
                    "Sharpe": annualized_sharpe,
                    "Trades": trades,
                    "Score": 0,
                    "Folder": filepath.parent.name,
                    "Winning_Trades": int(final_row["Winning_Trades"]),
                    "Losing_Trades": int(final_row["Losing_Trades"]),
                    "Breakeven_Trades": int(final_row["Breakeven_Trades"]),
                    "Win_Rate_Percent": float(final_row["Win_Rate_Percent"]),
                    "Expectancy_Percent": float(final_row["Expectancy_Percent"]),
                    "Gross_Profit": float(final_row["Gross_Profit"]),
                    "Gross_Loss": float(final_row["Gross_Loss"]),
                    "Average_Winner": float(final_row["Average_Winner"]),
                    "Average_Loser": float(final_row["Average_Loser"]),
                    "Profit_Factor": float(final_row["Profit_Factor"]),
                    "Max_Losing_Streak": int(final_row["Max_Losing_Streak"]),
                }
            )
        except Exception as e:
            print(f"While processing file {filepath}: {e}")
            continue

    if not records:
        raise RuntimeError("No valid v8 summary data extracted.")

    leaderboard = pd.DataFrame(records)

    current_max_dd = dynamic_max_dd
    current_min_sharpe = config["min_annual_sharpe"]

    filtered = leaderboard[
        (leaderboard["Trades"] >= min_trades)
        & (leaderboard["Trades"] <= max_trades)
        & (leaderboard["Max_DD_%"] <= current_max_dd)
        & (leaderboard["Sharpe"] >= current_min_sharpe)
        & (leaderboard["Sharpe"] <= config["max_annual_sharpe"])
    ].copy()

    relax_steps = 0
    max_relax_steps = 40

    while filtered.empty and relax_steps < max_relax_steps:
        relax_steps += 1

        # Calculate the next micro-step thresholds (5% DD expansion, 0.05 Sharpe drop)
        next_max_dd = current_max_dd * 1.05
        next_min_sharpe = current_min_sharpe - 0.05

        # Attempt A: Relax ONLY Sharpe
        test_sharpe = leaderboard[
            (leaderboard["Trades"] >= min_trades)
            & (leaderboard["Trades"] <= max_trades)
            & (leaderboard["Max_DD_%"] <= current_max_dd)
            & (leaderboard["Sharpe"] >= next_min_sharpe)
            & (leaderboard["Sharpe"] <= config["max_annual_sharpe"])
        ].copy()

        if not test_sharpe.empty:
            filtered = test_sharpe
            current_min_sharpe = next_min_sharpe
            break

        # Attempt B: Relax ONLY Drawdown
        test_dd = leaderboard[
            (leaderboard["Trades"] >= min_trades)
            & (leaderboard["Trades"] <= max_trades)
            & (leaderboard["Max_DD_%"] <= next_max_dd)
            & (leaderboard["Sharpe"] >= current_min_sharpe)
            & (leaderboard["Sharpe"] <= config["max_annual_sharpe"])
        ].copy()

        if not test_dd.empty:
            filtered = test_dd
            current_max_dd = next_max_dd
            break

        # Attempt C: Relax BOTH (Only if neither worked independently)
        test_both = leaderboard[
            (leaderboard["Trades"] >= min_trades)
            & (leaderboard["Trades"] <= max_trades)
            & (leaderboard["Max_DD_%"] <= next_max_dd)
            & (leaderboard["Sharpe"] >= next_min_sharpe)
            & (leaderboard["Sharpe"] <= config["max_annual_sharpe"])
        ].copy()

        if not test_both.empty:
            filtered = test_both
            current_max_dd = next_max_dd
            current_min_sharpe = next_min_sharpe
            break

        # Advance loop state if completely empty
        current_max_dd = next_max_dd
        current_min_sharpe = next_min_sharpe

    if relax_steps > 0:
        if not filtered.empty:
            print(
                f"\n[Notice] Strict filters yielded 0 results. Relaxed over {relax_steps} steps -> Max DD: {current_max_dd:.2f}%, Min Sharpe: {current_min_sharpe:.2f}"
            )
        else:
            print(
                f"\n[Warning] Could not find viable parameters even after maximum relaxation. Falling back to trade limits only."
            )
            filtered = leaderboard[
                (leaderboard["Trades"] >= min_trades)
                & (leaderboard["Trades"] <= max_trades)
            ].copy()
            if filtered.empty:
                filtered = leaderboard.copy()

    # 3. Deduplicate functionally identical parameters
    filtered = filtered.drop_duplicates(
        subset=["Profit_%", "Max_DD_%", "Trades"]
    ).copy()
    filtered = filtered.reset_index(drop=True)

    # 2. Independent Sorts for Borda Count Ranking
    filtered_profit = filtered.sort_values(
        by=["Profit_%", "Max_DD_%"], ascending=[False, True]
    ).reset_index(drop=True)
    filtered_calmar = filtered.sort_values(
        by=["Calmar", "Max_DD_%"], ascending=[False, True]
    ).reset_index(drop=True)
    filtered_sharpe = filtered.sort_values(
        by=["Sharpe", "Max_DD_%"], ascending=[False, True]
    ).reset_index(drop=True)

    # Create fast ID-to-rank lookup dictionaries (lower index number = better rank)
    profit_ranks = {row["ID"]: idx for idx, row in filtered_profit.iterrows()}
    calmar_ranks = {row["ID"]: idx for idx, row in filtered_calmar.iterrows()}
    sharpe_ranks = {row["ID"]: idx for idx, row in filtered_sharpe.iterrows()}

    weights = config["rank_weights"]
    filtered["Score"] = filtered["ID"].apply(
        lambda x: (
            (profit_ranks[x] * weights["profit"])
            + (calmar_ranks[x] * weights["calmar"])
            + (sharpe_ranks[x] * weights["sharpe"])
        )
    )

    # Final sort by Score (descending) and Max Drawdown (ascending)
    filtered = filtered.sort_values(
        by=["Score", "Max_DD_%"], ascending=[True, True]
    ).reset_index(drop=True)

    # Display Top N
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)

    print(
        f"[Info] Regime: {regime} | Min Trades: {min_trades:.1f} | Max Trades: {max_trades if max_trades != float('inf') else 'None'} | Max DD: {dynamic_max_dd}"
    )

    print("\n" + "=" * 95)
    print(f" VALIDATION LEADERBOARD [{regime.upper()}] — TOP {top_n_show} PARAMETERS")
    print("=" * 95)

    display_cols = [
        "SD",
        "GD",
        "GI",
        "MIN_MC",
        "MAX_MC",
        "Profit_%",
        "Max_DD_%",
        "Calmar",
        "Sharpe",
        "Trades",
        "Score",
        "Win_Rate_Percent",
        "Expectancy_Percent",
        "Profit_Factor",
        "Max_Losing_Streak",
    ]
    print(
        filtered[display_cols]
        .head(top_n_show)
        .to_string(index=True, float_format=lambda x: f"{x:.2f}")
    )

    # Save complete sorted list to CSV
    output_csv = base_dir / f"Validation_Leaderboard_{regime}.csv"
    filtered.to_csv(output_csv, index=False)
