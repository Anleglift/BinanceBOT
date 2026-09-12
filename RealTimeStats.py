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


class BinanceBOT:

    def __init__(self):
        # Binance url
        self.url = "wss://stream.binance.com:9443/stream?streams=" + "/".join(
            f"{symbol.lower()}@aggTrade" for symbol in SYMBOLS
        )
        self.size = len(SYMBOLS)

        # Database variables
        self.database_url = os.getenv("DATABASE_URL")
        self.db_pool = None

        # Maximum of 2 seconds for fallback
        self.grace_period = 2
        self.buckets = {}

        # Queues
        self.aggregate_queue = asyncio.Queue()
        self.update_queue = asyncio.Queue()
        self.database_queue = asyncio.Queue()

    def Start(self):
        asyncio.run(self.Streams())

    async def Streams(self):
        # Initialize the db connection
        self.db_pool = await asyncpg.create_pool(
            self.database_url,
            min_size=1,
            max_size=4,
        )

        print("DB connection ready")

        await self.InitializeDatabase()

        # Initialize all the streams running continously
        binance_stream = asyncio.create_task(self.BinanceStream())
        aggregate_stream = asyncio.create_task(self.AggregateStream())
        update_stream = asyncio.create_task(self.UpdateStream())
        database_stream = asyncio.create_task(self.DatabaseStream())

        await asyncio.gather(
            binance_stream, aggregate_stream, update_stream, database_stream
        )

    async def InitializeDatabase(self):
        rows = [(coin_id, symbol) for symbol, coin_id in SYMBOLS.items()]

        async with self.db_pool.acquire() as connection:
            await connection.executemany(
                """
            INSERT INTO coins (
                id,
                symbol
            )
            VALUES ($1, $2)

            ON CONFLICT (id)
            DO UPDATE SET
                symbol = EXCLUDED.symbol,
                active = TRUE
            """,
                rows,
            )

    async def BinanceStream(self):
        async with websockets.connect(self.url) as websocket:
            async for message in websocket:
                message = json.loads(message)["data"]
                await self.aggregate_queue.put(message)

    async def AggregateStream(self):
        while True:
            data = await self.aggregate_queue.get()

            # Data for the aggregation
            coin_id = SYMBOLS[data["s"]]
            price = float(data["p"])
            quantity = float(data["q"])

            # Unix second containing this trade
            trade_second = data["T"] // 1000

            # We've entered a new second
            if trade_second not in self.buckets:
                self.buckets[trade_second] = {
                    "Second": trade_second,
                    "Weights": np.zeros(self.size, dtype=np.float64),
                    "Sums": np.zeros(self.size, dtype=np.float64),
                }

            # Add trade to current second
            self.buckets[trade_second]["Weights"][coin_id] += quantity
            self.buckets[trade_second]["Sums"][coin_id] += price * quantity

            # Removing and sending the data associated to the oldest second over to the update Stream.
            if len(self.buckets) > self.grace_period:
                oldest_second = min(list(self.buckets.keys()))
                await self.update_queue.put(self.buckets[oldest_second])
                self.buckets.pop(oldest_second)

    async def UpdateStream(self):
        while True:
            data = await self.update_queue.get()

            print(f"\nSECOND: {data['Second']}\n")
            for coin_id in range(len(SYMBOLS)):
                if data["Weights"][coin_id] == 0:
                    continue
                price = data["Sums"][coin_id] / data["Weights"][coin_id]
                print(f"{SYMBOL_NAMES[coin_id]}: " f"{price}")

    async def DatabaseStream(self):
        while True:
            data = await self.database_queue.get()


if __name__ == "__main__":
    BOT = BinanceBOT()
    BOT.Start()
