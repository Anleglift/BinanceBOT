import os
import io
import zipfile
import requests
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta, timezone
from tqdm import tqdm

SYMBOLS = [
    # Stable
    "BTCUSDT",
    "ETHUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "LTCUSDT",
    # Moderate
    "SOLUSDT",
    "AVAXUSDT",
    "LINKUSDT",
    "ADAUSDT",
    "DOTUSDT",
    "NEARUSDT",
    "UNIUSDT",
    "AAVEUSDT",
    "SUIUSDT",
    "APTUSDT",
    # Volatile
    "DOGEUSDT",
    "SHIBUSDT",
    "PEPEUSDT",
    "WIFUSDT",
    "BONKUSDT",
    "FLOKIUSDT",
    "ORDIUSDT",
    "JUPUSDT",
    "ENAUSDT",
    "PENDLEUSDT",
    "WLDUSDT",
    "TAOUSDT",
    "RUNEUSDT",
    "INJUSDT",
]


DAYS = 1

OUTPUT_DIR = "HistoricalTrades"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def download_file(url):
    """Download a ZIP file into memory."""

    response = requests.get(url, timeout=60)

    if response.status_code == 404:
        return None

    response.raise_for_status()

    return response.content


def read_aggtrade_zip(zip_data):
    """Read Binance aggTrade ZIP into a pandas DataFrame."""

    with zipfile.ZipFile(io.BytesIO(zip_data)) as z:
        csv_files = [name for name in z.namelist() if name.endswith(".csv")]

        if not csv_files:
            raise ValueError("No CSV found inside ZIP")

        with z.open(csv_files[0]) as f:

            df = pd.read_csv(
                f,
                header=None,
                names=[
                    "agg_trade_id",
                    "price",
                    "quantity",
                    "first_trade_id",
                    "last_trade_id",
                    "timestamp",
                    "is_buyer_maker",
                    "is_best_match",
                ],
            )

    return df


def plot_raw_trades(df, symbol):

    print(f"Plotting {symbol}...")

    fig, ax = plt.subplots(figsize=(20, 10))

    # Plot EVERY aggregate trade
    ax.scatter(df["timestamp"], df["price"].astype(float), s=1, alpha=0.5)

    # Format X axis
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d %H:%M"))
    ax.set_title(f"{symbol} Raw Aggregate Trades")
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("Price")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    # Create plot directory
    plot_dir = os.path.join(OUTPUT_DIR, "Plots")
    os.makedirs(plot_dir, exist_ok=True)
    output_file = os.path.join(plot_dir, f"{symbol}_raw.png")
    plt.savefig(output_file, dpi=200)
    plt.close()

    print(f"Plot saved → {output_file}")


def download_symbol(symbol, start_date, end_date):

    print(f"\nDownloading {symbol}...")

    all_data = []

    current_date = start_date
    total_days = (end_date - start_date).days + 1

    with tqdm(total=total_days, desc=symbol) as progress:

        while current_date <= end_date:

            date_string = current_date.strftime("%Y-%m-%d")

            url = (
                "https://data.binance.vision/"
                f"data/spot/daily/aggTrades/"
                f"{symbol}/"
                f"{symbol}-aggTrades-{date_string}.zip"
            )

            try:
                zip_data = download_file(url)
                if zip_data is not None:
                    df = read_aggtrade_zip(zip_data)
                    all_data.append(df)
            except Exception as e:
                print(f"\nError downloading " f"{symbol} {date_string}: {e}")

            current_date += timedelta(days=1)
            progress.update(1)

    if not all_data:
        print(f"No data found for {symbol}")
        return

    df = pd.concat(all_data, ignore_index=True)

    # Spot data from 2025 onward uses MICROSECONDS. Older data uses milliseconds.
    if df["timestamp"].max() > 10**14:
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="us", utc=True)
    else:
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)

    # --------------------------------------------------
    # Remove anything outside requested range
    # --------------------------------------------------

    start_timestamp = pd.Timestamp(start_date, tz="UTC")
    end_timestamp = pd.Timestamp(end_date + timedelta(days=1), tz="UTC")
    df = df[(df["timestamp"] >= start_timestamp) & (df["timestamp"] < end_timestamp)]

    # --------------------------------------------------
    # Sort
    # --------------------------------------------------

    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # --------------------------------------------------
    # Save Parquet
    # --------------------------------------------------

    output_file = os.path.join(OUTPUT_DIR, f"{symbol}_aggTrades.parquet")
    df.to_parquet(output_file, engine="pyarrow", compression="zstd", index=False)

    print(f"{symbol}: " f"{len(df):,} aggregate trades")
    print(f"Saved → {output_file}")

    # Plot all raw trades
    plot_raw_trades(df, symbol)


def main():
    end_date = datetime.now(timezone.utc).date()
    start_date = end_date - timedelta(days=DAYS)
    print(f"Downloading data from " f"{start_date} → {end_date}")

    for symbol in SYMBOLS:
        download_symbol(symbol, start_date, end_date)


if __name__ == "__main__":
    main()
