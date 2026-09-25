from datetime import datetime, timezone
from dotenv import load_dotenv
from functools import wraps
import numpy as np
import websockets
import asyncpg
import asyncio
import json
import os

load_dotenv()

SYMBOLS = {
    "BTCUSDT": {"id": 0, "active": True, "allocated_money": 500},
    "ETHUSDT": {"id": 1, "active": True, "allocated_money": 500},
    "BNBUSDT": {"id": 2, "active": True, "allocated_money": 500},
    "XRPUSDT": {"id": 3, "active": True, "allocated_money": 500},
    "LTCUSDT": {"id": 4, "active": True, "allocated_money": 500},
    "SOLUSDT": {"id": 5, "active": False, "allocated_money": 0},
    "AVAXUSDT": {"id": 6, "active": False, "allocated_money": 0},
    "LINKUSDT": {"id": 7, "active": False, "allocated_money": 0},
    "ADAUSDT": {"id": 8, "active": False, "allocated_money": 0},
    "DOTUSDT": {"id": 9, "active": False, "allocated_money": 0},
    "NEARUSDT": {"id": 10, "active": False, "allocated_money": 0},
    "UNIUSDT": {"id": 11, "active": False, "allocated_money": 0},
    "AAVEUSDT": {"id": 12, "active": False, "allocated_money": 0},
    "SUIUSDT": {"id": 13, "active": False, "allocated_money": 0},
    "APTUSDT": {"id": 14, "active": False, "allocated_money": 0},
    "DOGEUSDT": {"id": 15, "active": False, "allocated_money": 0},
    "SHIBUSDT": {"id": 16, "active": False, "allocated_money": 0},
    "PEPEUSDT": {"id": 17, "active": False, "allocated_money": 0},
    "WIFUSDT": {"id": 18, "active": False, "allocated_money": 0},
    "BONKUSDT": {"id": 19, "active": False, "allocated_money": 0},
    "FLOKIUSDT": {"id": 20, "active": False, "allocated_money": 0},
    "ORDIUSDT": {"id": 21, "active": False, "allocated_money": 0},
    "JUPUSDT": {"id": 22, "active": False, "allocated_money": 0},
    "ENAUSDT": {"id": 23, "active": False, "allocated_money": 0},
    "PENDLEUSDT": {"id": 24, "active": False, "allocated_money": 0},
    "WLDUSDT": {"id": 25, "active": False, "allocated_money": 0},
    "TAOUSDT": {"id": 26, "active": False, "allocated_money": 0},
    "RUNEUSDT": {"id": 27, "active": False, "allocated_money": 0},
    "INJUSDT": {"id": 28, "active": False, "allocated_money": 0},
}

# Hardcoded best strategy output from your Out-of-Sample Validation phase
DEFAULT_CONFIG = {
    "id": 0,
    "sd": 0.9,
    "gd": 4.6,
    "gi": 9.3,
    "min_mc": 0,
    "max_mc": 27,
    "starting_money": 500,
}


def restart_on_error(delay=5, errors=(Exception,), loop_name="LOOP"):
    """Continuously restarts an async loop/function if an exception occurs."""

    def decorator(func):
        @wraps(func)
        async def wrapper(self, *args, **kwargs):
            while True:
                try:
                    return await func(self, *args, **kwargs)
                except errors as e:
                    print(f"ERROR WITH LOOP {loop_name}: {e}")
                    await self.database_queue.put(
                        {
                            "query": f"""INSERT INTO bot_events ( id, level, event, details) 
                                        VALUES ((SELECT COALESCE(MAX(id), 0) + 1 FROM bot_events), $1, $2, $3)""",
                            "args": [
                                "3",
                                "ERROR LOOP",
                                f"Loop: {loop_name} has run into a problem: {e}",
                            ],
                        }
                    )
                    await asyncio.sleep(delay)

        return wrapper

    return decorator


def handle_errors(fallback_value=None, errors=(Exception,), func_name="FUNC"):
    """Catches exceptions, logs them, and returns a safe fallback value."""

    def decorator(func):
        @wraps(func)
        async def wrapper(self, *args, **kwargs):
            try:
                return await func(self, *args, **kwargs)
            except errors as e:
                print(f"ERROR WITH LOOP {func_name}: {e}")

                await self.database_queue.put(
                    {
                        "query": f"""INSERT INTO bot_events ( id, level, event, details) 
                                    VALUES ((SELECT COALESCE(MAX(id), 0) + 1 FROM bot_events), $1, $2, $3)""",
                        "args": [
                            "3",
                            "ERROR FUNC",
                            f"Func: {func_name} has run into a problem: {e}",
                        ],
                    }
                )
                return fallback_value

        return wrapper

    return decorator


class BinanceBOT:
    def __init__(self):
        # Binance coins variables
        self.url = "wss://stream.binance.com:9443/stream?streams=" + "/".join(
            f"{s.lower()}@aggTrade" for s in SYMBOLS
        )
        self.size = len(SYMBOLS)

        # DB variables
        self.database_url = os.getenv("DATABASE_URL")
        self.db_pool = None

        # Aggregate trades variables
        self.grace_period = 2
        self.buckets = {}

        # Coin variables
        self.phase = np.zeros(self.size, dtype=np.int8)

        self.reference = np.zeros(self.size, dtype=np.float64)
        self.lowest = np.zeros(self.size, dtype=np.float64)
        self.highest = np.zeros(self.size, dtype=np.float64)

        self.money = np.full(self.size, 500.0, dtype=np.float64)
        self.shares = np.zeros(self.size, dtype=np.float64)

        self.active = np.zeros(self.size, dtype=np.bool_)

        # Crashing coings variables
        self.market_reference = np.zeros(self.size, dtype=np.float64)
        self.market_lowest = np.zeros(self.size, dtype=np.float64)
        self.crashing = np.zeros(self.size, dtype=np.bool_)

        # Strategy variables
        self.sd = DEFAULT_CONFIG["sd"]
        self.gd = DEFAULT_CONFIG["gd"]
        self.gi = DEFAULT_CONFIG["gi"]
        self.min_mc = DEFAULT_CONFIG["min_mc"]
        self.max_mc = DEFAULT_CONFIG["max_mc"]

        # Async queues
        self.aggregate_queue = asyncio.Queue()
        self.update_queue = asyncio.Queue()
        self.database_queue = asyncio.Queue()
        self.execution_queue = asyncio.Queue()

    def Start(self):
        asyncio.run(self.Streams())

    async def Streams(self):
        self.db_pool = await asyncpg.create_pool(
            self.database_url, min_size=1, max_size=4
        )
        print("DB connection ready")

        await self.InitializeDatabase()
        print("DB ready")

        await self.InitializeStrategy()
        print("Strategy ready")

        await self.InitializeCoins()
        print("Coins ready")

        await asyncio.gather(
            self.BinanceStream(),
            self.AggregateStream(),
            self.UpdateStream(),
            self.DatabaseStream(),
            self.ExecutionStream(),
        )

    async def InitializeDatabase(self):
        schema = ""
        with open("Database/schema.sql", "r") as file:
            schema = file.read()

        rows = [
            (coin["id"], symbol, coin["active"]) for symbol, coin in SYMBOLS.items()
        ]
        async with self.db_pool.acquire() as con:
            await con.execute(schema)

            await con.executemany(
                """
                INSERT INTO coins (id, symbol, active) VALUES ($1, $2, $3)
                ON CONFLICT (id) DO UPDATE SET symbol = EXCLUDED.symbol, active = EXCLUDED.active
            """,
                rows,
            )

    async def InitializeStrategy(self):
        async with self.db_pool.acquire() as con:
            result = await con.fetchrow(
                """
                    SELECT * FROM strategy_config WHERE id = (SELECT MAX(id) FROM strategy_config)
                """,
            )

            same = (
                DEFAULT_CONFIG["sd"] == result["sd"]
                and DEFAULT_CONFIG["gd"] == result["gd"]
                and DEFAULT_CONFIG["gi"] == result["gi"]
                and DEFAULT_CONFIG["min_mc"] == result["min_mc"]
                and DEFAULT_CONFIG["max_mc"] == result["max_mc"]
            )
            if not same:
                await con.execute(
                    """
                    INSERT INTO strategy_config (id, sd, gd, gi, min_mc, max_mc, starting_money) VALUES ($1, $2, $3, $4, $5, $6, $7)
                    ON CONFLICT (id) DO UPDATE SET 
                        sd = EXCLUDED.sd, 
                        gi = EXCLUDED.gi, 
                        gd = EXCLUDED.gd, 
                        min_mc = EXCLUDED.min_mc, 
                        max_mc = EXCLUDED.max_mc, 
                        starting_money = EXCLUDED.starting_money
                    """,
                    *DEFAULT_CONFIG.values(),
                )
            else:
                self.sd = result["sd"]
                self.gd = result["gd"]
                self.gi = result["gi"]
                self.min_mc = result["min_mc"]
                self.max_mc = result["max_mc"]

    async def InitializeCoins(self):
        coin_ids = [x["id"] for _, x in list(SYMBOLS.items())]

        async with self.db_pool.acquire() as con:
            # Fetch all records at once using PostgreSQL's ANY() operator
            results = await con.fetch(
                """
                SELECT * FROM coin_state AS cs 
                LEFT JOIN coins AS c ON cs.coin_id = c.id 
                WHERE coin_id = ANY($1)
                """,
                coin_ids,
            )

            existing_ids = {row["coin_id"] for row in results}
            missing_coin_ids = [cid for cid in coin_ids if cid not in existing_ids]

            for row in results:
                self.phase[row["coin_id"]] = row["phase"]

                self.reference[row["coin_id"]] = row["reference"]
                self.lowest[row["coin_id"]] = row["lowest"]
                self.highest[row["coin_id"]] = row["highest"]

                self.money[row["coin_id"]] = row["money"]
                self.shares[row["coin_id"]] = row["shares"]

                self.market_reference[row["coin_id"]] = row["market_reference"]
                self.market_lowest[row["coin_id"]] = row["market_lowest"]
                self.crashing[row["coin_id"]] = row["crashing"]

                self.active[row["coin_id"]] = row["active"]

            for coin_id in missing_coin_ids:
                await con.execute(
                    """
                    INSERT INTO coin_state (coin_id, strategy_config_id, reference, lowest, highest, money, market_reference, market_lowest)
                    VALUES ($1, (SELECT MAX(id) FROM strategy_config), $2, $3, $4, $5, $6, $7)
                    ON CONFLICT (coin_id) DO NOTHING
                    """,
                    *(
                        coin_id,
                        0,
                        0,
                        0,
                        list(SYMBOLS.items())[coin_id][1]["allocated_money"],
                        0,
                        0,
                    ),
                )

                for _, data in SYMBOLS.items():
                    self.money[data["id"]] = data["allocated_money"]
                    self.active[data["id"]] = data["active"]

    @restart_on_error(loop_name="BinanceStream")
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

    @restart_on_error(loop_name="AggregateStream")
    async def AggregateStream(self):
        last_processed_second = None
        while True:
            data = await self.aggregate_queue.get()
            coin_id, price, quantity, trades = (
                SYMBOLS[data["s"]]["id"],
                float(data["p"]),
                float(data["q"]),
                float(data["l"]) - float(data["f"]) + 1,
            )
            trade_second = data["T"] // 1000

            if last_processed_second is None:
                last_processed_second = trade_second

            if trade_second not in self.buckets:
                self.buckets[trade_second] = {
                    "Second": trade_second,
                    "Time": datetime.fromtimestamp(
                        int(data["T"]) / 1000, tz=timezone.utc
                    ),
                    "Weights": np.zeros(self.size, dtype=np.float64),
                    "Sums": np.zeros(self.size, dtype=np.float64),
                    "Trades": np.zeros(self.size, dtype=np.float64),
                }

            self.buckets[trade_second]["Weights"][coin_id] += quantity
            self.buckets[trade_second]["Sums"][coin_id] += price * quantity
            self.buckets[trade_second]["Trades"][coin_id] += trades

            # Sequential popping guarantees continuous strategy execution even during momentary volume drop-offs
            while last_processed_second < trade_second - self.grace_period:
                if last_processed_second in self.buckets:
                    await self.update_queue.put(self.buckets.pop(last_processed_second))
                else:
                    await self.update_queue.put(
                        {
                            "Second": last_processed_second,
                            "Time": datetime.now(),
                            "Weights": np.zeros(self.size, dtype=np.float64),
                            "Sums": np.zeros(self.size, dtype=np.float64),
                            "Trades": np.zeros(self.size, dtype=np.float64),
                        }
                    )
                last_processed_second += 1

    @restart_on_error(loop_name="UpdateStream")
    async def UpdateStream(self):
        while True:
            data = await self.update_queue.get()
            for coin_id in range(self.size):
                if data["Weights"][coin_id] > 0:
                    vwap = data["Sums"][coin_id] / data["Weights"][coin_id]

                    await self.database_queue.put(
                        {
                            "query": f"INSERT INTO market_seconds ( time, coin_id, vwap, volume, agg_trade_count) VALUES ($1, $2, $3, $4, $5)",
                            "args": [
                                data["Time"],
                                coin_id,
                                vwap,
                                data["Weights"][coin_id],
                                data["Trades"][coin_id],
                            ],
                        }
                    )

                    await self.ProcessSignal(coin_id, vwap)

    @handle_errors(func_name="ProcessSignal")
    async def ProcessSignal(self, coin, price):
        """Live Execution Logic Mirroring the Numba State Machine"""
        if self.reference[coin] == 0:
            self.reference[coin] = self.lowest[coin] = self.highest[coin] = price

            await self.UpdateValues(
                "coin_state",
                ["reference", "lowest", "highest"],
                [price, price, price],
                f"coin_id = {coin}",
            )
            return

        if not self.crashing[coin]:
            # If the coin is not crashing, we update the market high reference price
            if price > self.market_reference[coin]:
                self.market_reference[coin] = price

                await self.UpdateValues(
                    "coin_state", ["market_reference"], [price], f"coin_id = {coin}"
                )
            # If the coin goes over the sudden decrease percentage that contributes to the market crash logic.
            if (price - self.market_reference[coin]) / self.market_reference[
                coin
            ] * 100.0 <= -self.sd:
                self.crashing[coin] = True
                self.market_lowest[coin] = price

                await self.UpdateValues(
                    "coin_state",
                    ["crashing", "market_lowest"],
                    [True, price],
                    f"coin_id = {coin}",
                )
        else:
            # If the coin is crashing, we update the market low reference price
            if price < self.market_lowest[coin]:
                self.market_lowest[coin] = price

                await self.UpdateValues(
                    "coin_state", ["market_lowest"], [price], f"coin_id = {coin}"
                )
            # If the coin recovers by the gradual increase percentage we update the market crash logic.
            if (price - self.market_lowest[coin]) / self.market_lowest[
                coin
            ] * 100.0 >= self.gi:
                self.crashing[coin] = False
                self.market_reference[coin] = self.market_lowest[coin] = price

                await self.UpdateValues(
                    "coin_state",
                    ["crashing", "market_reference", "market_lowest"],
                    [False, price, price],
                    f"coin_id = {coin}",
                )

        if not self.active[coin]:
            return

        if self.phase[coin] == 0:
            if price > self.reference[coin]:
                self.reference[coin] = price

                await self.UpdateValues(
                    "coin_state", ["reference"], [price], f"coin_id = {coin}"
                )
            if (price - self.reference[coin]) / self.reference[
                coin
            ] * 100.0 <= -self.sd:
                self.lowest[coin] = price
                self.phase[coin] = 1

                await self.UpdateValues(
                    "coin_state", ["lowest", "phase"], [price, 1], f"coin_id = {coin}"
                )
        elif self.phase[coin] == 1:
            if price < self.lowest[coin]:
                self.lowest[coin] = price

                await self.UpdateValues(
                    "coin_state", ["lowest"], [price], f"coin_id = {coin}"
                )
            if (price - self.lowest[coin]) / self.lowest[coin] * 100.0 >= self.gi:
                if self.min_mc <= sum(self.crashing) <= self.max_mc:
                    # To match backtest exactly, Market Crash counts (MC) logic must be injected here
                    await self.execution_queue.put(
                        {"action": "BUY", "coin": coin, "price": price}
                    )
                    self.phase[coin] = 2
                    self.highest[coin] = price

                    await self.UpdateValues(
                        "coin_state",
                        ["phase", "highest"],
                        [2, price],
                        f"coin_id = {coin}",
                    )
                else:
                    self.reference[coin] = self.lowest[coin] = self.highest[coin] = (
                        price
                    )
                    self.phase[coin] = 0

                    await self.UpdateValues(
                        "coin_state",
                        ["reference", "lowest", "highest", "phase"],
                        [price, price, price, 0],
                        f"coin_id = {coin}",
                    )

        elif self.phase[coin] == 2:
            if price > self.highest[coin]:
                self.highest[coin] = price

                await self.UpdateValues(
                    "coin_state",
                    ["highest"],
                    [price],
                    f"coin_id = {coin}",
                )
            if (price - self.highest[coin]) / self.highest[coin] * 100.0 <= -self.gd:
                await self.execution_queue.put(
                    {"action": "SELL", "coin": coin, "price": price}
                )
                self.phase[coin] = 0
                self.reference[coin] = self.lowest[coin] = self.highest[coin] = price

                await self.UpdateValues(
                    "coin_state",
                    ["reference", "lowest", "highest", "phase"],
                    [price, price, price, 0],
                    f"coin_id = {coin}",
                )

    @restart_on_error(loop_name="ExecutionStream")
    async def ExecutionStream(self):
        while True:
            data = await self.execution_queue.get()

            action = data["action"]
            coin = data["coin"]
            price = data["price"]
            quantity = 0

            if action == "BUY":
                self.shares[coin] = self.money[coin] / price
                quantity = self.shares[coin]
                self.money[coin] = 0
            if action == "SELL":
                self.money[coin] = self.shares[coin] * price
                quantity = self.shares[coin]
                self.shares[coin] = 0

            await self.UpdateValues(
                "coin_state",
                ["shares", "money"],
                [self.shares[coin], self.money[coin]],
                f"coin_id = {coin}",
            )

            await self.database_queue.put(
                {
                    "query": f"""INSERT INTO executed_trades ( id, coin_id, strategy_config_id, time, side, price, quantity, money, commission, commission_asset, binance_order_id) 
                    VALUES ((SELECT COALESCE(MAX(id), 0) + 1 FROM executed_trades), $1, (SELECT strategy_config_id FROM coin_state WHERE coin_id = $1), $2, $3, $4, $5, $6, $7, $8, $9)""",
                    "args": [
                        coin,
                        datetime.now(),
                        action,
                        price,
                        quantity,
                        self.money[coin],
                        None,
                        None,
                        None,
                    ],
                }
            )
            symbol = list(SYMBOLS.items())[coin][0]
            print(f"[{action}] EXECUTING REST API MARKET ORDER -> {symbol}")

    @handle_errors(func_name="UpdateValues")
    async def UpdateValues(self, table, columns, values, condition):
        set_condition = str(
            ", ".join([f"{columns[i]} = ${i+1}" for i in range(len(columns))])
        )

        await self.database_queue.put(
            {
                "query": f"UPDATE {table} SET {set_condition} WHERE {condition}",
                "args": values,
            }
        )

    @restart_on_error(loop_name="DatabaseStream")
    async def DatabaseStream(self):
        while True:
            data = await self.database_queue.get()
            query = data["query"]
            args = data["args"]

            print(f"UPDATING DATABASE:\nQuery:{query}\nArgs:{args}\n")
            async with self.db_pool.acquire() as con:
                await con.execute(query, *args)


if __name__ == "__main__":
    BOT = BinanceBOT()
    BOT.Start()
