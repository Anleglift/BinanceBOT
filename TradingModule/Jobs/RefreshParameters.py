from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR)) if str(ROOT_DIR) not in sys.path else None

from AnalysisModule.FullAnalysis import StartFullAnalysis, MakeDisjointSearchRegions
from UtilityModule.BestValidationParameters import AnalyzeValidationResults
from DownloadModule.DownloadHistoricalTrades import download_days
from AnalysisModule.AnalysisValidation import RunValidationSweep
from AnalysisModule.ResultsAnalysis import ResultBias
from datetime import datetime, timedelta
from dotenv import load_dotenv
import psycopg2.extras
import pandas as pd
import psycopg2
import time
import os

load_dotenv()

def InsertDefensiveBearFallback(regime="bearish_regime"):
    """Inserts ultra-selective capitulation-only parameters when no bear parameters pass validation."""
    # High SD (6.0%) and high GI (12.0%) ensures entries only trigger on extreme flash-crash wicks
    fallback_params = (6.0, 12.0, 3.0, 15, 29, 500.0, regime)
    print(f"Inserting defensive bear fallback: {fallback_params}")
    database_url = os.getenv("DATABASE_URL")
    with psycopg2.connect(
        database_url, cursor_factory=psycopg2.extras.RealDictCursor
    ) as conn:
        with conn.cursor() as con:
            con.execute(
                "INSERT INTO strategy_config (sd, gi, gd, min_mc, max_mc, starting_money, target_regime) VALUES (%s, %s, %s, %s, %s, %s, %s)",
                fallback_params,
            )

def RefreshParameters():
    start = time.perf_counter()

    print(
        f"################################## STARTED AT: {datetime.now()} ##################################\n"
    )

    # Download the last 30 days for a new parameter recalibration.
    FetchLastNDays(30)

    # Create the initial Detailed search region and get the current regime.
    Regime = FetchRegime()
    REGIONS = InitializeOriginalSearchRegion(Regime)

    try:
        # Starting the full fletched analysis.
        run_root, window_ids = StartFullAnalysis(
            windows=1,
            window_span=30,
            overlap=0,
            latest_window_end=FetchMaximumDay().strftime("%Y-%m-%d"),
            analysis_root="TradingModule/AnalysisResults",
            coarse_regions=REGIONS,
            phases_to_skip=["Coarse"],
            download_module="TradingModule",
            regime=Regime,
        )

        # After the validation is done we determine the results for the found ranges.
        RunFinalValidations(run_root, window_ids, Regime)

        # Determine the best parameter set out of all the validated parameters.
        ValidationPath = Path(f"TradingModule/ValidationsResults/{window_ids[0]}")

        AnalyzeValidationResults(ValidationPath, Regime)
        for root, dirs, files in os.walk(ValidationPath):
            for dir in dirs.copy():
                os.remove(f"{root}/{dir}/Summary.parquet")
                os.rmdir(f"{root}/{dir}")

        # Insert the best strategy into the database.
        InsertNewStrategy(
            Path(
                f"TradingModule/ValidationsResults/{window_ids[0]}/Validation_Leaderboard_{Regime}.csv"
            ),
            Regime,
        )

    except Exception as e:
        print(f"No new parameters could be determined: {e}.")

    end = time.perf_counter()

    print(
        f"############################## ENDED AT: {datetime.now()} IN {end - start:.2f}s ##############################\n"
    )


def FetchLastNDays(n):
    yesterday = datetime.date(datetime.now()) - timedelta(days=1)
    last_day = yesterday - timedelta(days=n)

    days = []
    while yesterday >= last_day:
        days.append(yesterday)
        yesterday -= timedelta(days=1)

    if os.path.exists("TradingModule/HistoricalTrades"):
        for root, dirs, files in os.walk("TradingModule/HistoricalTrades"):
            for dir in dirs.copy():
                dir_to_check = datetime.date(datetime.strptime(dir, "%Y-%m-%d"))
                if dir_to_check not in days:
                    print(f"REMOVING SUBDIRECTORY: {dir}")
                    for _, _, sub_files in os.walk(f"{root}/{dir}"):
                        for file in sub_files:
                            os.remove(f"{root}/{dir}/{file}")
                    os.rmdir(f"{root}/{dir}")

    download_days(
        n,
        module="TradingModule",
        latest_day=(datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d"),
    )


def FetchMaximumDay():
    maximum_dir = ""
    for root, dirs, files in os.walk("TradingModule/HistoricalTrades"):
        for dir in dirs:
            try:
                converted_dir = datetime.strptime(dir, "%Y-%m-%d")
                if maximum_dir == "" or converted_dir > maximum_dir:
                    maximum_dir = converted_dir
            except:
                continue
    return maximum_dir


def FetchRegime():
    regime = "bullish_regime"
    database_url = os.getenv("DATABASE_URL")
    with psycopg2.connect(
        database_url, cursor_factory=psycopg2.extras.RealDictCursor
    ) as conn:
        with conn.cursor() as con:
            con.execute("SELECT * FROM regime WHERE id = (SELECT MAX(id) FROM regime)")
            regime = con.fetchone()["current_regime"]
    return regime


def InitializeOriginalSearchRegion(regime):
    database_url = os.getenv("DATABASE_URL")
    with psycopg2.connect(
        database_url, cursor_factory=psycopg2.extras.RealDictCursor
    ) as conn:
        with conn.cursor() as con:
            con.execute(
                "SELECT * FROM strategy_config WHERE target_regime = %s ORDER BY id DESC LIMIT 1",
                (regime,),
            )
            result = con.fetchone()
            if result is None:
                con.execute(
                    "SELECT * FROM strategy_config WHERE id = (SELECT MAX(id) FROM strategy_config)"
                )
                result = con.fetchone()

            sd = float(result.get("sd"))
            gd = float(result.get("gd"))
            gi = float(result.get("gi"))
            min_mc = int(result.get("min_mc"))
            max_mc = int(result.get("max_mc"))

            margin = 0.40 if regime == "bearish_regime" else 0.25

            # Proportional scaling factors (e.g., ±25% for percentage metrics)
            min_sd = max(0.20, round(sd * (1.0 - margin), 2))
            max_sd = round(sd * (1.0 + margin), 2)

            min_gd = max(0.50, round(gd * (1.0 - margin), 2))
            max_gd = round(gd * (1.0 + margin), 2)

            min_gi = max(1.00, round(gi * (1.0 - margin), 2))
            max_gi = round(gi * (1.0 + margin), 2)

            # Absolute integer bounds for consensus counters
            min_min_mc = max(1, min_mc - 2)  # e.g., 3 -> [1, 5]
            max_min_mc = min(15, min_mc + 2)

            min_max_mc = max(min_min_mc + 2, max_mc - 3)  # Ensures max_mc > min_mc
            max_max_mc = min(29, max_mc + 3)

    print(
        f"REGIONS TO ANALYZE:\nSD: {(min_sd, max_sd)}\nGD: {(min_gd, max_gd)}\nGI: {(min_gi, max_gi)}\nMIN_MC: {(min_min_mc, max_min_mc)}\nMAX_MC: {(min_max_mc, max_max_mc)}"
    )

    REGIONS = [
        {
            "Region": 0,
            "SD_MIN": min_sd,
            "SD_MAX": max_sd,
            "GD_MIN": min_gd,
            "GD_MAX": max_gd,
            "GI_MIN": min_gi,
            "GI_MAX": max_gi,
            "MIN_MC_MIN": min_min_mc,
            "MIN_MC_MAX": max_min_mc,
            "MAX_MC_MIN": min_max_mc,
            "MAX_MC_MAX": max_max_mc,
        },
    ]

    return REGIONS


def RunFinalValidations(run_root, window_ids, Regime):
    regions = MakeDisjointSearchRegions(
        ResultBias("Fine", 10, run_root, window_ids, regime=Regime), "Fine"
    )

    if len(regions) == 0:
        raise RuntimeError(f"No searchable regions remained for phase Fine.")

    # Save searchable regions to separate file
    output = Path(run_root) / f"Final_ActualSearchRegions.parquet"
    pd.DataFrame(regions).to_parquet(
        output,
        index=False,
    )

    for window_id in window_ids:
        START_DATE = str(str(window_id).split("S")[1]).split("E")[0]
        END_DATE = str(window_id).split("E")[1]

        RunValidationSweep(
            START_DATE,
            END_DATE,
            Path(output),
            False,
            "TradingModule",
            False,
            "Fine",
            1,
            0.05,
            regime=Regime
        )


def InsertNewStrategy(CSV, regime):
    df = pd.read_csv(CSV)

    new_parameters = (
        float(df["SD"].iloc[0]),
        float(df["GI"].iloc[0]),
        float(df["GD"].iloc[0]),
        int(df["MIN_MC"].iloc[0]),
        int(df["MAX_MC"].iloc[0]),
        500.0,
        regime,
    )

    print(new_parameters)
    database_url = os.getenv("DATABASE_URL")
    with psycopg2.connect(
        database_url, cursor_factory=psycopg2.extras.RealDictCursor
    ) as conn:
        with conn.cursor() as con:
            con.execute(
                "INSERT INTO strategy_config (sd, gi, gd, min_mc, max_mc, starting_money, target_regime) VALUES (%s, %s, %s, %s, %s, %s, %s)",
                new_parameters,
            )


if __name__ == "__main__":
    RefreshParameters()
