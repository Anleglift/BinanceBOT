from datetime import datetime, timedelta
import pandas as pd

# Comprehensive Regime-Aware Thresholds & Risk Limits
REGIME_CONFIGS = {
    "bullish_regime": {
        "min_trades_per_day": 1.5,
        "max_trades_per_day": None,  # No upper limit in bull markets
        "max_allowed_dd": 5.0,
        "min_sharpe": 0.1,
        "primary_sort": "Profit_%",
    },
    "overheated_regime": {
        "min_trades_per_day": 1.0,
        "max_trades_per_day": 3.0,  # Controlled exposure in high volatility
        "max_allowed_dd": 2.5,
        "min_sharpe": 0.4,
        "primary_sort": "Sharpe",
    },
    "stagnant_regime": {
        "min_trades_per_day": 0.0,  # Zero minimum (allow quiet parameter sets)
        "max_trades_per_day": 0.8,  # Strict upper cap to avoid over-trading in chop
        "max_allowed_dd": 2.0,
        "min_sharpe": 0.2,
        "primary_sort": "Calmar",
    },
}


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

    days_count = max(1, (END_DATE - START_DATE).days)
    min_trades = days_count * config["min_trades_per_day"]
    max_trades = (
        days_count * config["max_trades_per_day"]
        if config["max_trades_per_day"] is not None
        else float("inf")
    )

    print(
        f"Regime: {regime} | Min Trades: {min_trades:.1f} | Max Trades: {max_trades if max_trades != float('inf') else 'None'}"
    )

    summary_files = list(base_dir.rglob("Summary.parquet"))
    if not summary_files:
        print(f"No Summary.parquet files found in {base_dir}")
        return

    records = []
    for i, filepath in enumerate(summary_files):
        try:
            print(f"Currently on: {i}/{len(summary_files)}")
            df = pd.read_parquet(filepath)
            if df.empty:
                continue

            final_row = df.iloc[-1]

            profit = float(final_row["Total_Profit_Percent"])
            max_dd = abs(float(final_row["Max_Drawdown_Percent"]))
            sharpe = float(final_row["Sharpe_Ratio"])
            trades = int(final_row["Total_Trade_Count"])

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
                    "Sharpe": sharpe,
                    "Trades": trades,
                    "Score": 0,
                    "Folder": filepath.parent.name,
                }
            )
        except Exception:
            continue

    if not records:
        print("No valid summary data extracted.")
        return

    leaderboard = pd.DataFrame(records)

    # 1. Apply Regime-Aware Filters (Activity Bounds + Risk Caps)
    filtered = leaderboard[
        (leaderboard["Trades"] >= min_trades)
        & (leaderboard["Trades"] <= max_trades)
        & (leaderboard["Max_DD_%"] <= config["max_allowed_dd"])
        & (leaderboard["Sharpe"] >= config["min_sharpe"])
    ].copy()

    if filtered.empty:
        print(
            f"\n[Notice] Strict filters for '{regime}' yielded 0 results. Relaxing risk bounds."
        )
        filtered = leaderboard[
            (leaderboard["Trades"] >= min_trades)
            & (leaderboard["Trades"] <= max_trades)
        ].copy()
        if filtered.empty:
            filtered = leaderboard.copy()

    # Reset index so positional loops / lookups align perfectly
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

    filtered["Score"] = filtered["ID"].apply(
        lambda x: (profit_ranks[x] + calmar_ranks[x] + sharpe_ranks[x])
    )

    # Final sort by Score (descending) and Max Drawdown (ascending)
    filtered = filtered.sort_values(
        by=["Score", "Max_DD_%"], ascending=[True, True]
    ).reset_index(drop=True)

    # Display Top N
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)

    print("\n" + "=" * 95)
    print(f" VALIDATION LEADERBOARD [{regime.upper}] — TOP {top_n_show} PARAMETERS")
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
    ]
    print(
        filtered[display_cols]
        .head(top_n_show)
        .to_string(index=True, float_format=lambda x: f"{x:.2f}")
    )
    print("=" * 95)

    # Save complete sorted list to CSV
    output_csv = base_dir / f"Validation_Leaderboard_{regime}.csv"
    filtered.to_csv(output_csv, index=False)
    print(f"\nFull ranked results saved to: {output_csv}")
