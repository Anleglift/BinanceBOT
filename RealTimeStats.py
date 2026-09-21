from dotenv import load_dotenv
import numpy as np
import websockets
import asyncpg
import asyncio
import json
import os

load_dotenv()

SYMBOLS = {
    "BTCUSDT": 0,
    "ETHUSDT": 1,
    "BNBUSDT": 2,
    "XRPUSDT": 3,
    "LTCUSDT": 4,
    "SOLUSDT": 5,
    "AVAXUSDT": 6,
    "LINKUSDT": 7,
    "ADAUSDT": 8,
    "DOTUSDT": 9,
    "NEARUSDT": 10,
    "UNIUSDT": 11,
    "AAVEUSDT": 12,
    "SUIUSDT": 13,
    "APTUSDT": 14,
    "DOGEUSDT": 15,
    "SHIBUSDT": 16,
    "PEPEUSDT": 17,
    "WIFUSDT": 18,
    "BONKUSDT": 19,
    "FLOKIUSDT": 20,
    "ORDIUSDT": 21,
    "JUPUSDT": 22,
    "ENAUSDT": 23,
    "PENDLEUSDT": 24,
    "WLDUSDT": 25,
    "TAOUSDT": 26,
    "RUNEUSDT": 27,
    "INJUSDT": 28,
}
SYMBOL_NAMES = list(SYMBOLS.keys())

# Hardcoded best strategy output from your Out-of-Sample Validation phase
LIVE_PARAMS = {"SD": 3.5, "GD": 2.0, "GI": 1.5, "MIN_MC": 5, "MAX_MC": 12}


class BinanceBOT:
    def __init__(self):
        self.url = "wss://stream.binance.com:9443/stream?streams=" + "/".join(
            f"{s.lower()}@aggTrade" for s in SYMBOLS
        )
        self.size = len(SYMBOLS)
        self.database_url = os.getenv("DATABASE_URL")
        self.db_pool = None
        self.grace_period = 2
        self.buckets = {}

        # Strategy State Tracking
        self.phase = np.zeros(self.size, dtype=np.int8)
        self.reference = np.zeros(self.size, dtype=np.float64)
        self.lowest = np.zeros(self.size, dtype=np.float64)
        self.highest = np.zeros(self.size, dtype=np.float64)

        # Pseudo-capital allocation tracking
        self.money = np.full(self.size, 500.0, dtype=np.float64)
        self.shares = np.zeros(self.size, dtype=np.float64)

        # Async queues
        self.aggregate_queue = asyncio.Queue()
        self.update_queue = asyncio.Queue()
        self.database_queue = asyncio.Queue()

    def Start(self):
        asyncio.run(self.Streams())

    async def Streams(self):
        self.db_pool = await asyncpg.create_pool(
            self.database_url, min_size=1, max_size=4
        )
        print("DB connection ready")
        await self.InitializeDatabase()

        await asyncio.gather(
            self.BinanceStream(),
            self.AggregateStream(),
            self.UpdateStream(),
            self.DatabaseStream(),
        )

    async def InitializeDatabase(self):
        rows = [(coin_id, symbol) for symbol, coin_id in SYMBOLS.items()]
        async with self.db_pool.acquire() as connection:
            await connection.executemany(
                """
                INSERT INTO coins (id, symbol) VALUES ($1, $2)
                ON CONFLICT (id) DO UPDATE SET symbol = EXCLUDED.symbol, active = TRUE
            """,
                rows,
            )

    async def BinanceStream(self):
        # Robust WebSocket implementation with Keep-Alive Pings and Auto-Reconnects
        while True:
            try:
                print("Connecting to Binance WebSocket...")
                async with websockets.connect(
                    self.url, ping_interval=20, ping_timeout=10
                ) as ws:
                    async for message in ws:
                        await self.aggregate_queue.put(json.loads(message)["data"])
            except Exception as e:
                print(f"WebSocket Connection Lost: {e}. Reconnecting in 5 seconds...")
                await asyncio.sleep(5)

    async def AggregateStream(self):
        last_processed_second = None
        while True:
            data = await self.aggregate_queue.get()
            coin_id, price, quantity = (
                SYMBOLS[data["s"]],
                float(data["p"]),
                float(data["q"]),
            )
            trade_second = data["T"] // 1000

            if last_processed_second is None:
                last_processed_second = trade_second

            if trade_second not in self.buckets:
                self.buckets[trade_second] = {
                    "Second": trade_second,
                    "Weights": np.zeros(self.size, dtype=np.float64),
                    "Sums": np.zeros(self.size, dtype=np.float64),
                }

            self.buckets[trade_second]["Weights"][coin_id] += quantity
            self.buckets[trade_second]["Sums"][coin_id] += price * quantity

            # Sequential popping guarantees continuous strategy execution even during momentary volume drop-offs
            while last_processed_second < trade_second - self.grace_period:
                if last_processed_second in self.buckets:
                    await self.update_queue.put(self.buckets.pop(last_processed_second))
                else:
                    await self.update_queue.put(
                        {
                            "Second": last_processed_second,
                            "Weights": np.zeros(self.size, dtype=np.float64),
                            "Sums": np.zeros(self.size, dtype=np.float64),
                        }
                    )
                last_processed_second += 1

    async def UpdateStream(self):
        while True:
            data = await self.update_queue.get()
            for coin_id in range(self.size):
                if data["Weights"][coin_id] > 0:
                    vwap = data["Sums"][coin_id] / data["Weights"][coin_id]
                    await self.ProcessSignal(coin_id, vwap)

    async def ProcessSignal(self, coin, price):
        """Live Execution Logic Mirroring the Numba State Machine"""
        if self.reference[coin] == 0:
            self.reference[coin] = self.lowest[coin] = self.highest[coin] = price
            return

        if self.phase[coin] == 0:
            if price > self.reference[coin]:
                self.reference[coin] = price
            if (price - self.reference[coin]) / self.reference[
                coin
            ] * 100.0 <= -LIVE_PARAMS["SD"]:
                self.lowest[coin] = price
                self.phase[coin] = 1

        elif self.phase[coin] == 1:
            if price < self.lowest[coin]:
                self.lowest[coin] = price
            if (price - self.lowest[coin]) / self.lowest[coin] * 100.0 >= LIVE_PARAMS[
                "GI"
            ]:
                # To match backtest exactly, Market Crash counts (MC) logic must be injected here
                await self.ExecuteTrade(coin, "BUY", price)
                self.phase[coin] = 2
                self.highest[coin] = price

        elif self.phase[coin] == 2:
            if price > self.highest[coin]:
                self.highest[coin] = price
            if (price - self.highest[coin]) / self.highest[
                coin
            ] * 100.0 <= -LIVE_PARAMS["GD"]:
                await self.ExecuteTrade(coin, "SELL", price)
                self.phase[coin] = 0
                self.reference[coin] = self.lowest[coin] = self.highest[coin] = price

    async def ExecuteTrade(self, coin, side, price):
        # Insert implementation for CCXT / Binance REST API execution here.
        symbol = SYMBOL_NAMES[coin]
        print(f"[{side}] EXECUTING REST API MARKET ORDER -> {symbol} at ~{price}")

    async def DatabaseStream(self):
        while True:
            data = await self.database_queue.get()
            # Handle postgres metric dumps


if __name__ == "__main__":
    BOT = BinanceBOT()
    BOT.Start()
