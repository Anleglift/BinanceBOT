from pathlib import Path
import pandas as pd
import numpy as np

# Adjust to target a specific validation window or let it scan all windows
VALIDATIONS_DIR = Path(
    "ValidationsResults/S2026-03-04E2026-09-07"
)  # Example: "ValidationsResults/S2026-03-04_2026-09-07"
MIN_TRADES = 15  # Filter out under-traded / stagnant parameters
TOP_N_SHOW = 20  # Number of top strategies to print in the terminal


def AnalyzeValidationResults(base_dir):
    summary_files = list(base_dir.rglob("Summary.parquet"))

    if not summary_files:
        print(f"No Summary.parquet files found in {base_dir}")
        return

    records = []

    for filepath in summary_files:
        try:
            print(filepath)
            df = pd.read_parquet(filepath)
            if df.empty:
                continue

            # The final row represents the state at the end of the validation window
            final_row = df.iloc[-1]

            profit = float(final_row["Total_Profit_Percent"])
            max_dd = abs(float(final_row["Max_Drawdown_Percent"]))
            sharpe = float(final_row["Sharpe_Ratio"])
            trades = int(final_row["Total_Trade_Count"])

            # Calmar Ratio: Return per unit of Max Drawdown
            calmar = profit / max_dd if max_dd > 0 else (profit if profit > 0 else 0.0)

            records.append(
                {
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
                    "Folder": filepath.parent.name,
                }
            )
        except Exception as e:
            continue

    if not records:
        print("No valid summary data extracted.")
        return

    leaderboard = pd.DataFrame(records)

    # 1. Apply minimum activity filter
    filtered = leaderboard[leaderboard["Trades"] >= MIN_TRADES].copy()
    if filtered.empty:
        filtered = leaderboard.copy()

    # 2. Sort by Calmar Ratio (primary) and Profit (secondary)
    filtered = filtered.sort_values(
        by=["Profit_%", "Calmar", "Max_DD_%"], ascending=[False, False, True]
    ).reset_index(drop=True)

    # Display Top N
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)

    print("\n" + "=" * 95)
    print(
        f" VALIDATION LEADERBOARD — TOP {TOP_N_SHOW} PARAMETERS (Min Trades: {MIN_TRADES})"
    )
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
    ]
    print(
        filtered[display_cols]
        .head(TOP_N_SHOW)
        .to_string(index=True, float_format=lambda x: f"{x:.2f}")
    )
    print("=" * 95)

    # Save complete sorted list to CSV
    output_csv = base_dir / "Validation_Leaderboard.csv"
    filtered.to_csv(output_csv, index=False)
    print(f"\nFull ranked results saved to: {output_csv}")


if __name__ == "__main__":
    AnalyzeValidationResults(VALIDATIONS_DIR)
