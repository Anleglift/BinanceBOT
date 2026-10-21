from dotenv import load_dotenv
import urllib.parse
import requests
import hashlib
import asyncio
import hmac
import json
import time
import os

load_dotenv()

with open("TradingModule/Jobs/coins_regimes.json", "r") as f:
    COIN_CONFIGS = json.load(f)["bullish_regime"]["coins"]

ENVIRONMENT = "TEST"

API_KEY = os.getenv(f"{ENVIRONMENT}_API_KEY")
SECRET_KEY = os.getenv(f"{ENVIRONMENT}_SECRET_KEY")

order_url = (
    "https://api.binance.com/api/v3/order"
    if ENVIRONMENT == "LIVE"
    else "https://testnet.binance.vision/api/v3/order"
)


async def SyncServerTime():
    """Calculates offset between local time and Binance server time once."""
    response = await asyncio.to_thread(
        requests.get, "https://api.binance.com/api/v3/time"
    )
    server_time = response.json()["serverTime"]
    local_time = int(time.time() * 1000)
    time_offset = server_time - local_time
    print(f"Time synced with Binance. Offset: {time_offset}ms")
    return time_offset


async def CalculateTime():
    """Returns synchronized timestamp instantly without network calls."""
    time_offset = await SyncServerTime()
    return int(time.time() * 1000) + time_offset


async def MoneyRequest():
    """Queries Binance account balances and reconciles them with local state."""
    params = {"timestamp": await CalculateTime()}
    query_string = urllib.parse.urlencode(params)
    signature = hmac.new(
        SECRET_KEY.encode("utf-8"),
        query_string.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    params["signature"] = signature
    headers = {"X-MBX-APIKEY": API_KEY}
    # Run request in a thread to avoid blocking the event loop
    response = await asyncio.to_thread(
        requests.get,
        order_url.replace("/order", "/account"),
        headers=headers,
        params=params,
    )
    data = response.json()

    if "balances" in data:
        for asset_info in data["balances"]:
            asset = asset_info["asset"]
            total_qty = float(asset_info["free"]) + float(asset_info["locked"])

            if total_qty != 0 and (f"{asset}USDT" in COIN_CONFIGS or asset == "USDT"):
                print(f"FUNDS IN {asset}: {total_qty}")


if __name__ == "__main__":
    asyncio.run(MoneyRequest())
