from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN
from dotenv import load_dotenv
from functools import wraps
import urllib.parse
import numpy as np
import websockets
import requests
import hashlib
import asyncpg
import asyncio
import hmac
import json
import time
import os

load_dotenv()

SYMBOLS = {
    "BTCUSDT": {"id": 0, "active": True, "money_to_invest": 500},
    "ETHUSDT": {"id": 1, "active": True, "money_to_invest": 500},
    "BNBUSDT": {"id": 2, "active": True, "money_to_invest": 500},
    "XRPUSDT": {"id": 3, "active": True, "money_to_invest": 500},
    "LTCUSDT": {"id": 4, "active": True, "money_to_invest": 500},
    "SOLUSDT": {"id": 5, "active": False, "money_to_invest": 0},
    "AVAXUSDT": {"id": 6, "active": False, "money_to_invest": 0},
    "LINKUSDT": {"id": 7, "active": False, "money_to_invest": 0},
    "ADAUSDT": {"id": 8, "active": False, "money_to_invest": 0},
    "DOTUSDT": {"id": 9, "active": False, "money_to_invest": 0},
    "NEARUSDT": {"id": 10, "active": False, "money_to_invest": 0},
    "UNIUSDT": {"id": 11, "active": False, "money_to_invest": 0},
    "AAVEUSDT": {"id": 12, "active": False, "money_to_invest": 0},
    "SUIUSDT": {"id": 13, "active": False, "money_to_invest": 0},
    "APTUSDT": {"id": 14, "active": False, "money_to_invest": 0},
    "DOGEUSDT": {"id": 15, "active": False, "money_to_invest": 0},
    "SHIBUSDT": {"id": 16, "active": False, "money_to_invest": 0},
    "PEPEUSDT": {"id": 17, "active": False, "money_to_invest": 0},
    "WIFUSDT": {"id": 18, "active": False, "money_to_invest": 0},
    "BONKUSDT": {"id": 19, "active": False, "money_to_invest": 0},
    "FLOKIUSDT": {"id": 20, "active": False, "money_to_invest": 0},
    "ORDIUSDT": {"id": 21, "active": False, "money_to_invest": 0},
    "JUPUSDT": {"id": 22, "active": False, "money_to_invest": 0},
    "ENAUSDT": {"id": 23, "active": False, "money_to_invest": 0},
    "PENDLEUSDT": {"id": 24, "active": False, "money_to_invest": 0},
    "WLDUSDT": {"id": 25, "active": False, "money_to_invest": 0},
    "TAOUSDT": {"id": 26, "active": False, "money_to_invest": 0},
    "RUNEUSDT": {"id": 27, "active": False, "money_to_invest": 0},
    "INJUSDT": {"id": 28, "active": False, "money_to_invest": 0},
}

# Hardcoded best strategy output from your Out-of-Sample Validation phase
DEFAULT_CONFIG = {
    "id": 0,
    "sd": 0.90,
    "gd": 4.25,
    "gi": 8.60,
    "min_mc": 3,
    "max_mc": 24,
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
                            "query": f"INSERT INTO bot_events ( level, event, details) VALUES ($1, $2, $3)",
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
                print(f"ERROR WITH FUNC {func_name}: {e}")

                await self.database_queue.put(
                    {
                        "query": f"""INSERT INTO bot_events ( level, event, details) VALUES ($1, $2, $3)""",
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
        # self.order_url = "https://api.binance.com/api/v3/order"  # Live url
        self.order_url = "https://testnet.binance.vision/api/v3/order"  # Test url
        self.size = len(SYMBOLS)

        # Binance keys
        self.api_key = os.getenv("API_KEY")
        self.secret_key = os.getenv("SECRET_KEY")

        # Binance optimization variables
        self.time_offset = 0
        self.free_funds = 0
        self.step_sizes = {}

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

        self.money_to_invest = np.full(self.size, 500.0, dtype=np.float64)
        self.invested_money = np.zeros(self.size, dtype=np.float64)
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
        self.market_seconds_queue = asyncio.Queue()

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

        await self.InitializeStepSizes()
        print("Step Sizes ready")

        await self.SyncServerTime()
        print("ServerTime synced")

        await asyncio.gather(
            self.BinanceStream(),
            self.AggregateStream(),
            self.UpdateStream(),
            self.DatabaseStream(),
            self.ExecutionStream(),
            self.BulkUpdates(),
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

            query = """
            INSERT INTO strategy_config (id, sd, gd, gi, min_mc, max_mc, starting_money) VALUES ($1, $2, $3, $4, $5, $6, $7)
            ON CONFLICT (id) DO UPDATE SET 
                sd = EXCLUDED.sd, 
                gi = EXCLUDED.gi, 
                gd = EXCLUDED.gd, 
                min_mc = EXCLUDED.min_mc, 
                max_mc = EXCLUDED.max_mc, 
                starting_money = EXCLUDED.starting_money
            """

            if not result:
                await con.execute(query, *DEFAULT_CONFIG.values())
                return

            same = (
                DEFAULT_CONFIG["sd"] == result["sd"]
                and DEFAULT_CONFIG["gd"] == result["gd"]
                and DEFAULT_CONFIG["gi"] == result["gi"]
                and DEFAULT_CONFIG["min_mc"] == result["min_mc"]
                and DEFAULT_CONFIG["max_mc"] == result["max_mc"]
            )
            if not same:
                await con.execute(query, *DEFAULT_CONFIG.values())
                return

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

                self.money_to_invest[row["coin_id"]] = row["money_to_invest"]
                self.invested_money[row["coin_id"]] = row["invested_money"]
                self.shares[row["coin_id"]] = row["shares"]

                self.market_reference[row["coin_id"]] = row["market_reference"]
                self.market_lowest[row["coin_id"]] = row["market_lowest"]
                self.crashing[row["coin_id"]] = row["crashing"]

                self.active[row["coin_id"]] = row["active"]

            for coin_id in missing_coin_ids:
                await con.execute(
                    """
                    INSERT INTO coin_state (coin_id, strategy_config_id, reference, lowest, highest, money_to_invest, market_reference, market_lowest)
                    VALUES ($1, (SELECT MAX(id) FROM strategy_config), $2, $3, $4, $5, $6, $7)
                    ON CONFLICT (coin_id) DO NOTHING
                    """,
                    *(
                        coin_id,
                        0,
                        0,
                        0,
                        list(SYMBOLS.items())[coin_id][1]["money_to_invest"],
                        0,
                        0,
                    ),
                )

                for _, data in SYMBOLS.items():
                    self.money_to_invest[data["id"]] = data["money_to_invest"]
                    self.active[data["id"]] = data["active"]

            await self.MoneyRequest()

    async def InitializeStepSizes(self):
        url = (
            "https://testnet.binance.vision/api/v3/exchangeInfo"
            if "testnet" in self.order_url
            else "https://api.binance.com/api/v3/exchangeInfo"
        )

        # Run synchronous request in a thread so it doesn't block the event loop
        response = await asyncio.to_thread(requests.get, url)
        data = response.json()

        for symbol_info in data.get("symbols", []):
            sym = symbol_info["symbol"]
            if sym not in SYMBOLS:
                continue

            for f in symbol_info["filters"]:
                if f["filterType"] == "LOT_SIZE":
                    self.step_sizes[sym] = float(f["stepSize"])

    @handle_errors(func_name="SyncServerTime")
    async def SyncServerTime(self):
        """Calculates offset between local time and Binance server time once."""
        response = await asyncio.to_thread(
            requests.get, "https://api.binance.com/api/v3/time"
        )
        server_time = response.json()["serverTime"]
        local_time = int(time.time() * 1000)
        self.time_offset = server_time - local_time
        print(f"Time synced with Binance. Offset: {self.time_offset}ms")

    @handle_errors(func_name="CalculateTime")
    async def CalculateTime(self):
        """Returns synchronized timestamp instantly without network calls."""
        return int(time.time() * 1000) + self.time_offset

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
                            "Time": datetime.now(timezone.utc),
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

                    await self.market_seconds_queue.put(
                        (
                            data["Time"],
                            coin_id,
                            vwap,
                            data["Weights"][coin_id],
                            data["Trades"][coin_id],
                        )
                    )

                    await self.ProcessSignal(coin_id, vwap)

    @handle_errors(func_name="ProcessSignal")
    async def ProcessSignal(self, coin, price):
        """Live Execution Logic Mirroring the Numba State Machine"""
        if self.reference[coin] == 0:
            self.reference[coin] = self.lowest[coin] = self.highest[coin] = price
            return

        if not self.crashing[coin]:
            # If the coin is not crashing, we update the market high reference price
            if price > self.market_reference[coin]:
                self.market_reference[coin] = price
            # If the coin goes over the sudden decrease percentage that contributes to the market crash logic.
            if (price - self.market_reference[coin]) / self.market_reference[
                coin
            ] * 100.0 <= -self.sd:
                self.crashing[coin] = True
                self.market_lowest[coin] = price
        else:
            # If the coin is crashing, we update the market low reference price
            if price < self.market_lowest[coin]:
                self.market_lowest[coin] = price
            # If the coin recovers by the gradual increase percentage we update the market crash logic.
            if (price - self.market_lowest[coin]) / self.market_lowest[
                coin
            ] * 100.0 >= self.gi:
                self.crashing[coin] = False
                self.market_reference[coin] = self.market_lowest[coin] = price

        if not self.active[coin]:
            return

        if self.phase[coin] == 0:
            if price > self.reference[coin]:
                self.reference[coin] = price
            if (price - self.reference[coin]) / self.reference[
                coin
            ] * 100.0 <= -self.sd:
                self.lowest[coin] = price
                self.phase[coin] = 1

        elif self.phase[coin] == 1:
            if price < self.lowest[coin]:
                self.lowest[coin] = price
            if (price - self.lowest[coin]) / self.lowest[coin] * 100.0 >= self.gi:
                if self.min_mc <= sum(self.crashing) <= self.max_mc:
                    # To match backtest exactly, Market Crash counts (MC) logic must be injected here
                    if self.free_funds >= self.money_to_invest[coin]:
                        await self.execution_queue.put(
                            {"action": "BUY", "coin": coin, "price": price}
                        )
                        self.phase[coin] = 2
                        self.highest[coin] = price
                    else:
                        self.phase[coin] = 0
                else:
                    self.reference[coin] = self.lowest[coin] = self.highest[coin] = (
                        price
                    )
                    self.phase[coin] = 0

        elif self.phase[coin] == 2:
            if price > self.highest[coin]:
                self.highest[coin] = price
            if (price - self.highest[coin]) / self.highest[coin] * 100.0 <= -self.gd:
                if self.shares[coin]:
                    await self.execution_queue.put(
                        {"action": "SELL", "coin": coin, "price": price}
                    )
                self.phase[coin] = 0
                self.reference[coin] = self.lowest[coin] = self.highest[coin] = price

    @handle_errors(func_name="AdjustPrecision")
    async def AdjustPrecision(self, quantity: float, symbol: str) -> str:
        # Get step sizes from initialized mega_dictionary.
        step_size = self.step_sizes.get(symbol.upper(), 0.001)

        q = Decimal(str(quantity))
        step = Decimal(str(step_size))

        adjusted = (q // step) * step
        return f"{adjusted:f}".rstrip("0").rstrip(".")

    @handle_errors(func_name="TradeRequest")
    async def TradeRequest(self, symbol, action, quantity, quote_qty=None):
        # Base parameters required for all spot orders
        params = {
            "symbol": symbol.upper(),
            "side": action.upper(),
            "type": "MARKET",
            "timestamp": await self.CalculateTime(),
        }

        if action == "BUY" and quote_qty:
            params["quoteOrderQty"] = f"{quote_qty:.4f}"
        else:
            params["quantity"] = await self.AdjustPrecision(quantity, symbol)

        query_string = urllib.parse.urlencode(params)
        signature = hmac.new(
            self.secret_key.encode("utf-8"),
            query_string.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

        params["signature"] = signature
        headers = {"X-MBX-APIKEY": self.api_key}

        response = await asyncio.to_thread(
            requests.post, self.order_url, headers=headers, params=params
        )
        res_json = response.json()

        if "code" in res_json and res_json["code"] < 0:
            print(f"[ERROR] Order rejected by Binance: {res_json}")
            await self.database_queue.put(
                {
                    "query": f"""INSERT INTO bot_events (level, event, details) VALUES ($1, $2, $3)""",
                    "args": [
                        "3",
                        "ORDER_FAILED",
                        f"Binance rejected {symbol} {action}: {res_json.get('msg')}",
                    ],
                }
            )

            return None
        return res_json

    @restart_on_error(loop_name="ExecutionStream")
    async def ExecutionStream(self):
        while True:
            data = await self.execution_queue.get()

            action = data["action"]
            coin = data["coin"]
            price = data["price"]
            symbol = list(SYMBOLS.items())[coin][0]

            # Let Binance handle the math for BUYs
            if action == "BUY":
                quote_qty = self.money_to_invest[coin]
                response = await self.TradeRequest(
                    symbol, action, quantity=0, quote_qty=quote_qty
                )
            else:
                quantity = self.shares[coin]
                response = await self.TradeRequest(symbol, action, quantity=quantity)

            if response == None:
                print(f"[EXECUTION SKIPPED] Order failed for {symbol}")
                continue

            # 1. Extract TOTAL executed amounts from Binance (ignores partial fill fragmenting)
            executed_qty = float(response["executedQty"])
            spent_usdt = float(response["cummulativeQuoteQty"])

            # 2. Extract commissions paid from all partial fills combined
            total_commission = sum(
                float(fill["commission"]) for fill in response.get("fills", [])
            )
            commission_asset = (
                response["fills"][0]["commissionAsset"]
                if "fills" in response
                else "BNB"
            )

            if action == "BUY":
                self.free_funds -= spent_usdt

                if commission_asset == symbol.replace("USDT", ""):
                    self.shares[coin] = executed_qty - total_commission
                else:
                    self.shares[coin] = executed_qty

                self.invested_money[coin] = spent_usdt

            elif action == "SELL":
                self.money_to_invest[coin] = spent_usdt
                self.free_funds += spent_usdt
                self.invested_money[coin] = 0
                self.shares[coin] = 0

            # 4. Push exact execution data to TimescaleDB
            await self.database_queue.put(
                {
                    "query": """INSERT INTO executed_trades (coin_id, strategy_config_id, time, side, price, quantity, money, response, commission, commission_asset, binance_order_id) 
                    VALUES ($1, (SELECT strategy_config_id FROM coin_state WHERE coin_id = $1), $2, $3, $4, $5, $6, $7, $8, $9, $10)""",
                    "args": [
                        coin,
                        datetime.now(timezone.utc),  # Fixed: Aware Datetime
                        action,
                        spent_usdt / executed_qty if executed_qty > 0 else price,
                        executed_qty,
                        spent_usdt,
                        json.dumps(response),
                        total_commission,
                        commission_asset,
                        response["orderId"],
                    ],
                }
            )

    @restart_on_error(loop_name="BulkUpdates")
    async def BulkUpdates(self):
        while True:
            await asyncio.sleep(60)

            await self.MoneyRequest()

            update_time = datetime.now(timezone.utc)

            coin_data = [
                (
                    i,
                    self.phase[i],
                    self.reference[i],
                    self.lowest[i],
                    self.highest[i],
                    self.money_to_invest[i],
                    self.invested_money[i],
                    self.shares[i],
                    self.market_reference[i],
                    self.market_lowest[i],
                    True if self.crashing[i] else False,
                    update_time,
                )
                for i in range(len(list(SYMBOLS.keys())))
            ]

            await self.database_queue.put(
                {
                    "query": f"""UPDATE coin_state SET phase = $2, reference = $3, lowest = $4, highest = $5, money_to_invest = $6, 
                    invested_money = $7, shares = $8, market_reference = $9, market_lowest = $10, crashing = $11, updated_at = $12
                    WHERE coin_id = $1""",
                    "args": coin_data,
                }
            )

            updates = []
            while not self.market_seconds_queue.empty():
                try:
                    updates.append(self.market_seconds_queue.get_nowait())
                except asyncio.QueueEmpty:
                    break

            if updates:
                await self.database_queue.put(
                    {
                        "query": f"INSERT INTO market_seconds (time, coin_id, vwap, volume, agg_trade_count) VALUES ($1, $2, $3, $4, $5)",
                        "args": updates,
                    }
                )

    @handle_errors(func_name="MoneyRequest")
    async def MoneyRequest(self):
        """Queries Binance account balances and reconciles them with local state."""
        params = {"timestamp": await self.CalculateTime()}
        query_string = urllib.parse.urlencode(params)
        signature = hmac.new(
            self.secret_key.encode("utf-8"),
            query_string.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        params["signature"] = signature

        headers = {"X-MBX-APIKEY": self.api_key}

        # Run request in a thread to avoid blocking the event loop
        response = await asyncio.to_thread(
            requests.get,
            self.order_url.replace("/order", "/account"),
            headers=headers,
            params=params,
        )
        data = response.json()

        if "balances" in data:
            for asset_info in data["balances"]:
                asset = asset_info["asset"]
                total_qty = float(asset_info["free"]) + float(asset_info["locked"])

                if asset == "USDT":
                    self.free_funds = total_qty
                elif f"{asset}USDT" in SYMBOLS:
                    coin_id = SYMBOLS[f"{asset}USDT"]["id"]
                    self.shares[coin_id] = total_qty
                    # Multiply shares by reference price to store approximate USDT invested value
                    if self.reference[coin_id] > 0:
                        self.invested_money[coin_id] = (
                            total_qty * self.reference[coin_id]
                        )

    @restart_on_error(loop_name="DatabaseStream")
    async def DatabaseStream(self):
        while True:
            data = await self.database_queue.get()
            query = data["query"]
            args = data["args"]

            async with self.db_pool.acquire() as con:
                if False in [type(x) == tuple or type(x) == list for x in args]:
                    print(f"UPDATING DATABASE:\nQuery:{query}\nArgs:{args}\n")
                    await con.execute(query, *args)
                else:
                    print(f"UPDATING {len(args)} ROWS FROM DATABASE:\nQuery:{query}\n")
                    await con.executemany(query, args)


if __name__ == "__main__":
    BOT = BinanceBOT()
    BOT.Start()
