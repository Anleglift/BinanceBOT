from datetime import datetime, timezone
from dotenv import load_dotenv
from functools import wraps
from decimal import Decimal
import urllib.parse
import numpy as np
import websockets
import requests
import builtins
import hashlib
import asyncpg
import asyncio
import hmac
import json
import time
import os

# Override the default print to include the datetime for each print.
_original_print = builtins.print


def print(*args, **kwargs):
    now = datetime.now(timezone.utc).strftime("[%Y-%m-%d %H:%M:%S UTC]")
    _original_print(f"{now}", *args, **kwargs)


builtins.print = print

load_dotenv()

DEFAULT_CONFIG = {
    "id": 0,
    "sd": 0.95,
    "gd": 5.00,
    "gi": 9.80,
    "min_mc": 2,
    "max_mc": 25,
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
        # Current regime of the market
        self.regime = "stagnant_regime"

        with open("TradingModule/Jobs/coins_regimes.json", "r") as f:
            full_config = json.load(f)
            self.CONFIGS = full_config
            self.COIN_CONFIGS = self.CONFIGS[self.regime]["coins"]

        if not self.COIN_CONFIGS:
            raise Exception("COIN CONFIG IS EMPTY, SOMETHING WENT WRONG.")

        ENVIRONMENT = "LIVE"

        # Binance coins variables
        active_streams = "/".join(f"{s.lower()}@aggTrade" for s in self.COIN_CONFIGS)
        self.url = (
            f"wss://stream.binance.com:9443/stream?streams={active_streams}"
            if ENVIRONMENT == "LIVE"
            else f"wss://stream.testnet.binance.vision/stream?streams={active_streams}"
        )
        self.order_url = (
            "https://api.binance.com/api/v3/order"
            if ENVIRONMENT == "LIVE"
            else "https://testnet.binance.vision/api/v3/order"
        )
        self.size = len(self.COIN_CONFIGS)

        # ID to Symbol Map
        self.id_to_symbol = {
            data["id"]: symbol for symbol, data in self.COIN_CONFIGS.items()
        }

        # Binance keys
        self.api_key = os.getenv(f"{ENVIRONMENT}_API_KEY")
        self.secret_key = os.getenv(f"{ENVIRONMENT}_SECRET_KEY")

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

        # Purely statistics oriented variable.
        self.current_price = np.zeros(self.size, dtype=np.float64)

        # Coin variables
        self.phase = np.zeros(self.size, dtype=np.int8)

        self.reference = np.zeros(self.size, dtype=np.float64)
        self.lowest = np.zeros(self.size, dtype=np.float64)
        self.highest = np.zeros(self.size, dtype=np.float64)

        self.money_to_invest = np.full(self.size, 0.0, dtype=np.float64)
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

    def Start(self):
        asyncio.run(self.Streams())

    async def Streams(self):
        self.db_pool = await asyncpg.create_pool(
            self.database_url, min_size=1, max_size=4
        )
        print("DB connection ready")

        await self.Initializations()
        print("All initialziations done")

        await asyncio.gather(
            self.BinanceStream(),
            self.AggregateStream(),
            self.UpdateStream(),
            self.DatabaseStream(),
            self.ExecutionStream(),
            self.SyncStream(),
        )

    async def Initializations(self):
        schema = ""
        with open("TradingModule/Database/schema.sql", "r") as file:
            schema = file.read()

        async with self.db_pool.acquire() as con:
            await con.execute(schema)
            print("DB ready")

            await self.InitializeCrons(con)
            await self.InitializeCoins(con)
            await self.InitializeTradeParameters()

    async def InitializeCrons(self, con):
        # Seed initial regime row if database is empty
        regime_count = await con.fetchval("SELECT COUNT(*) FROM regime")
        if regime_count == 0:
            await con.execute(
                "INSERT INTO regime (current_regime, pro_bullish_percent, pro_bearish_percent, average_above_ema, average_adx) VALUES ($1, $2, $3, $4, $5)",
                "stagnant_regime",
                0.0,
                0.0,
                0.0,
                0.0,
            )

        result = await con.fetchrow(
            "SELECT * FROM regime WHERE id = (SELECT MAX(id) FROM regime)",
        )
        if result:
            self.regime = result["current_regime"]
            self.COIN_CONFIGS = self.CONFIGS[self.regime]["coins"]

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

        result = await con.fetchrow(
            "SELECT * FROM strategy_config WHERE target_regime = $1 ORDER BY id DESC LIMIT 1",
            *(self.regime,),
        )
        if not result:
            result = await con.fetchrow(
                "SELECT * FROM strategy_config WHERE id = (SELECT MAX(id) FROM strategy_config)",
            )
            if not result:
                await con.execute(query, *DEFAULT_CONFIG.values())
                return

        self.sd = result["sd"]
        self.gd = result["gd"]
        self.gi = result["gi"]
        self.min_mc = result["min_mc"]
        self.max_mc = result["max_mc"]

        print("Strategy and Regime ready")

    async def InitializeCoins(self, con):
        coin_ids = [self.COIN_CONFIGS[symbol]["id"] for symbol in self.COIN_CONFIGS]

        rows = [
            (
                self.COIN_CONFIGS[symbol]["id"],
                symbol,
                self.COIN_CONFIGS[symbol]["active"],
            )
            for symbol in self.COIN_CONFIGS
        ]

        await con.executemany(
            """
            INSERT INTO coins (id, regime_id, strategy_config_id, symbol, active) 
            VALUES ($1, (SELECT MAX(id) FROM regime), (SELECT MAX(id) FROM strategy_config), $2, $3)
            ON CONFLICT (id) DO UPDATE SET symbol = EXCLUDED.symbol, active = EXCLUDED.active
        """,
            rows,
        )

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

        await self.MoneyRequest()

        for coin_id in missing_coin_ids:
            await con.execute(
                """
                INSERT INTO coin_state (coin_id, reference, lowest, highest, money_to_invest, market_reference, market_lowest)
                VALUES ($1, $2, $3, $4, $5, $6, $7)
                ON CONFLICT (coin_id) DO NOTHING
                """,
                *(
                    coin_id,
                    0,
                    0,
                    0,
                    self.money_to_invest[coin_id],
                    0,
                    0,
                ),
            )

        if missing_coin_ids:
            for symbol in self.COIN_CONFIGS:
                self.active[self.COIN_CONFIGS[symbol]["id"]] = self.COIN_CONFIGS[
                    symbol
                ]["active"]

        print("Coins ready")

    async def InitializeTradeParameters(self):
        """Calculates offset between local time and Binance server time once and step_sizes for quantitiy trade aproximation."""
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
            if sym not in self.COIN_CONFIGS:
                continue

            for f in symbol_info["filters"]:
                if f["filterType"] == "LOT_SIZE":
                    self.step_sizes[sym] = float(f["stepSize"])

        print("Step Sizes ready")

        response = await asyncio.to_thread(
            requests.get, "https://api.binance.com/api/v3/time"
        )
        server_time = response.json()["serverTime"]
        local_time = int(time.time() * 1000)
        self.time_offset = server_time - local_time

        print(f"ServerTime synced. Offset: {self.time_offset}ms")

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
                self.COIN_CONFIGS[data["s"]]["id"],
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

                    await self.ProcessSignal(coin_id, vwap)

    @handle_errors(func_name="ProcessSignal")
    async def ProcessSignal(self, coin, price):
        """Live Execution Logic Mirroring the Numba State Machine"""
        self.current_price[coin] = price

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

        if not self.active[coin] and self.phase[coin] < 2:
            self.phase[coin] = 0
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

    @handle_errors(func_name="CalculateTime")
    async def CalculateTime(self):
        """Returns synchronized timestamp instantly without network calls."""
        return int(time.time() * 1000) + self.time_offset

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
            symbol = self.id_to_symbol.get(coin, list(self.COIN_CONFIGS.keys())[coin])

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
            spent_USDC = float(response["cummulativeQuoteQty"])

            # 2. Extract commissions paid from all partial fills combined
            fills = response.get("fills", [])
            total_commission = sum(float(fill["commission"]) for fill in fills)
            commission_asset = fills[0]["commissionAsset"] if len(fills) > 0 else "BNB"

            # Immediate local memory updates prior to HTTP balance query
            if action == "BUY":
                self.free_funds -= spent_USDC
                if commission_asset == symbol.replace("USDC", ""):
                    self.shares[coin] = executed_qty - total_commission
                else:
                    self.shares[coin] = executed_qty
                self.invested_money[coin] = spent_USDC
            elif action == "SELL":
                self.money_to_invest[coin] = spent_USDC
                self.free_funds += spent_USDC
                self.invested_money[coin] = 0.0
                self.shares[coin] = 0.0

            await self.MoneyRequest()

            # 4. Push exact execution data to TimescaleDB
            await self.database_queue.put(
                {
                    "query": """INSERT INTO executed_trades (coin_id, strategy_config_id, time, side, price, quantity, money, response, commission, commission_asset, binance_order_id) 
                    VALUES ($1, (SELECT strategy_config_id FROM coins WHERE id = $1), $2, $3, $4, $5, $6, $7, $8, $9, $10)""",
                    "args": [
                        coin,
                        datetime.now(timezone.utc),
                        action,
                        spent_USDC / executed_qty if executed_qty > 0 else price,
                        executed_qty,
                        spent_USDC,
                        json.dumps(response),
                        total_commission,
                        commission_asset,
                        response["orderId"],
                    ],
                }
            )

    @restart_on_error(loop_name="BulkUpdates")
    async def SyncStream(self):
        while True:
            await asyncio.sleep(60 * 10)

            async with self.db_pool.acquire() as con:
                await self.InitializeCrons(con)

            for symbol, data in self.COIN_CONFIGS.items():
                self.active[data["id"]] = data["active"]

            await self.MoneyRequest()

            update_time = datetime.now(timezone.utc)

            coin_data = [
                (
                    data["id"],
                    bool(self.active[data["id"]]),
                )
                for _, data in self.COIN_CONFIGS.items()
            ]

            await self.database_queue.put(
                {
                    "query": f"""UPDATE coins SET regime_id = (SELECT MAX(id) FROM regime), 
                    strategy_config_id = (SELECT MAX(id) FROM strategy_config), 
                    active = $2
                    WHERE id = $1""",
                    "args": coin_data,
                }
            )

            coin_state_data = [
                (
                    data["id"],
                    self.phase[data["id"]],
                    self.reference[data["id"]],
                    self.lowest[data["id"]],
                    self.highest[data["id"]],
                    self.money_to_invest[data["id"]],
                    self.invested_money[data["id"]],
                    self.shares[data["id"]],
                    self.market_reference[data["id"]],
                    self.market_lowest[data["id"]],
                    bool(self.crashing[data["id"]]),
                    update_time,
                    self.current_price[data["id"]],
                )
                for _, data in self.COIN_CONFIGS.items()
            ]

            await self.database_queue.put(
                {
                    "query": f"""UPDATE coin_state SET phase = $2, reference = $3, lowest = $4, highest = $5, money_to_invest = $6, 
                    invested_money = $7, shares = $8, market_reference = $9, market_lowest = $10, crashing = $11, updated_at = $12,
                    current_price = $13
                    WHERE coin_id = $1""",
                    "args": coin_state_data,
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

        Active_Coins_IDs = []
        Bought_Active_Coins = 0
        for symbol in self.COIN_CONFIGS:
            if self.COIN_CONFIGS[symbol]["active"] == True:
                Active_Coins_IDs.append(self.COIN_CONFIGS[symbol]["id"])
                if self.phase[self.COIN_CONFIGS[symbol]["id"]] == 2:
                    Bought_Active_Coins += 1

        self.free_funds = 0
        if "balances" in data:
            for asset_info in data["balances"]:
                asset = asset_info["asset"]
                total_qty = float(asset_info["free"]) + float(asset_info["locked"])

                if asset == "USDC" or asset == "USDT":
                    self.free_funds += total_qty * (
                        float(
                            self.CONFIGS[self.regime][
                                "active_allocation_percentage_of_free_capital"
                            ]
                        )
                        / 100
                    )
                elif f"{asset}USDC" in self.COIN_CONFIGS:
                    coin_id = self.COIN_CONFIGS[f"{asset}USDC"]["id"]
                    self.shares[coin_id] = total_qty

                    # Multiply shares by reference price to store approximate USDC invested value
                    if self.reference[coin_id] > 0:
                        self.invested_money[coin_id] = (
                            total_qty * self.reference[coin_id]
                        )

            remaining_coins = len(Active_Coins_IDs) - Bought_Active_Coins
            if remaining_coins > 0:
                money_to_invest = self.free_funds / remaining_coins
                for coin_id in Active_Coins_IDs:
                    if self.phase[coin_id] != 2:
                        self.money_to_invest[coin_id] = money_to_invest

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
