from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR)) if str(ROOT_DIR) not in sys.path else None

from DownloadModule.DownloadHistoricalTrades import download_days
from AnalysisModule.FullAnalysis import StartFullAnalysis
from datetime import datetime, timedelta
from dotenv import load_dotenv
import psycopg2.extras
import psycopg2
import os

load_dotenv()


def FetchLastNDays(n):
    yesterday = datetime.date(datetime.now()) - timedelta(days=1)
    last_day = yesterday - timedelta(days=n)

    days = []
    while yesterday >= last_day:
        days.append(yesterday)
        yesterday -= timedelta(days=1)

    print(days)
    if os.path.exists("TradingModule/HistoricalTrades"):
        for root, dirs, files in os.walk("TradingModule/HistoricalTrades"):
            for dir in dirs:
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


def RefreshParametrs():
    FetchLastNDays(14)

    maximum_dir = ""
    for root, dirs, files in os.walk("TradingModule/HistoricalTrades"):
        for dir in dirs:
            converted_dir = datetime.strptime(dir, "%Y-%m-%d")

            if maximum_dir == "":
                maximum_dir = converted_dir
            elif converted_dir > maximum_dir:
                maximum_dir = converted_dir

    database_url = os.getenv("DATABASE_URL")
    with psycopg2.connect(
        database_url, cursor_factory=psycopg2.extras.RealDictCursor
    ) as conn:
        with conn.cursor() as con:
            con.execute(
                "SELECT * FROM strategy_config WHERE id = (SELECT MAX(id) FROM strategy_config)"
            )
            result = con.fetchone()

            sd = float(result.get("sd"))
            gd = float(result.get("gd"))
            gi = float(result.get("gi"))
            min_mc = int(result.get("min_mc"))
            max_mc = int(result.get("max_mc"))

            # Proportional scaling factors (e.g., ±25% for percentage metrics)
            min_sd = max(0.20, round(sd * 0.75, 2))  # e.g., 0.90 -> [0.68, 1.13]
            max_sd = round(sd * 1.25, 2)

            min_gd = max(0.50, round(gd * 0.75, 2))  # e.g., 4.25 -> [3.19, 5.31]
            max_gd = round(gd * 1.25, 2)

            min_gi = max(1.00, round(gi * 0.75, 2))  # e.g., 8.60 -> [6.45, 10.75]
            max_gi = round(gi * 1.25, 2)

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
            "SD_Min": min_sd,
            "SD_Max": max_sd,
            "GD_Min": min_gd,
            "GD_Max": max_gd,
            "GI_Min": min_gi,
            "GI_Max": max_gi,
            "MIN_MC_Min": min_min_mc,
            "MIN_MC_Max": max_min_mc,
            "MAX_MC_Min": min_max_mc,
            "MAX_MC_Max": max_max_mc,
        },
    ]

    StartFullAnalysis(
        windows=1,
        window_span=14,
        overlap=0,
        latest_window_end=maximum_dir.strftime("%Y-%m-%d"),
        analysis_root="TradingModule/AnalysisResults",
        coarse_regions=REGIONS,
        phases_to_skip=["Coarse"],
        download_module="TradingModule",
    )


if __name__ == "__main__":
    RefreshParametrs()
