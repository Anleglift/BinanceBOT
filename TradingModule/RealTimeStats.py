from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN
from dotenv import load_dotenv
from functools import wraps
from uuid import uuid4
from math import lcm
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

        mapping = {symbol: config["id"] for symbol, config in self.COIN_CONFIGS.items()}
        if not mapping or sorted(mapping.values()) != list(range(len(mapping))):
            raise ValueError("Coin IDs must be unique and contiguous")
        for name, regime in self.CONFIGS.items():
            if {symbol: c["id"] for symbol, c in regime["coins"].items()} != mapping:
                raise ValueError(f"Inconsistent coin mapping: {name}")
            if not 0 <= regime["active_allocation_percentage_of_free_capital"] <= 100:
                raise ValueError(f"Invalid allocation: {name}")
        if not all(symbol.endswith("USDC") for symbol in mapping):
            raise ValueError("Expected USDC symbols")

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
        self.lot_step_sizes = {}
        self.symbol_info = {}
        self.account_refresh_interval = 30
        self.config_refresh_interval = 600

        # DB variables
        self.database_url = os.getenv("DATABASE_URL")
        self.db_pool = None

        # Aggregate trades variables
        self.grace_period = 2
        self.buckets = {}

        # Purely statistics oriented variable.
        self.current_price = np.zeros(self.size, dtype=np.float64)
        self.last_price_second = np.zeros(
            self.size,
            dtype=np.int64,
        )

        # Coin variables
        self.phase = np.zeros(self.size, dtype=np.int8)

        self.reference = np.zeros(self.size, dtype=np.float64)
        self.lowest = np.zeros(self.size, dtype=np.float64)
        self.highest = np.zeros(self.size, dtype=np.float64)

        self.money_to_invest = np.full(self.size, 0.0, dtype=np.float64)
        self.invested_money = np.zeros(self.size, dtype=np.float64)
        self.shares = np.zeros(self.size, dtype=np.float64)

        self.active = np.zeros(self.size, dtype=np.bool_)

        # Binance account variables
        self.account_shares = np.zeros(
            self.size, dtype=np.float64
        )
        self.account_free_shares = np.zeros(
            self.size, dtype=np.float64
        )
        self.reconciliation_required = np.zeros(
            self.size, dtype=np.bool_
        )

        # Atomic flags for async operations to prevent race conditions
        self.pending_action = np.zeros(
            self.size, dtype=np.int8
        )
        self.account_sync_ok = False
        self.account_synced_at = None
        self.regime_id = None
        self.account_lock = asyncio.Lock()
        self.execution_halted = False
        self.orders_enabled = (
            os.getenv("BOT_ENABLE_ORDERS", "0") == "1"
        )
        
        self.auto_recover = os.getenv("BOT_AUTO_RECOVER", "0") == "1"
        print(f"[EXECUTION MODE] orders={self.orders_enabled}, recovery={self.auto_recover}")

        # Crashing coings variables
        self.market_reference = np.zeros(self.size, dtype=np.float64)
        self.market_lowest = np.zeros(self.size, dtype=np.float64)
        self.crashing = np.zeros(self.size, dtype=np.bool_)

        # Strategy variables
        self.strategy_config_id = DEFAULT_CONFIG["id"]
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
            self.HealthMonitor(),
        )

    async def Initializations(self):
        schema = ""
        with open("TradingModule/Database/schema.sql", "r") as file:
            schema = file.read()

        async with self.db_pool.acquire() as con:
            await con.execute(schema)
            print("DB ready")

            await self.InitializeCrons(con)
            await self.InitializeTradeParameters()
            await self.InitializeCoins(con)
            # Recover from the durable pre-order state BEFORE comparing balances.
            if self.auto_recover:
                await self.RecoverPendingOrders(con)
            if not await self.MoneyRequest():
                raise RuntimeError("Initial Binance balance synchronization failed")
            await self.CheckUnresolvedOrders(con)

    async def InitializeCrons(self, con):
        # Seed initial regime row if database is empty
        regime_count = await con.fetchval("SELECT COUNT(*) FROM regime")
        if regime_count == 0:
            await con.execute(
                """
                INSERT INTO regime (
                    current_regime,
                    raw_regime,
                    pro_bullish_percent,
                    pro_bearish_percent,
                    average_above_ema,
                    average_adx
                )
                VALUES ($1, $2, $3, $4, $5, $6)
                """,
                "stagnant_regime",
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
            self.regime_id = result["id"]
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
                await con.execute(
                    query,
                    DEFAULT_CONFIG["id"],
                    DEFAULT_CONFIG["sd"],
                    DEFAULT_CONFIG["gd"],
                    DEFAULT_CONFIG["gi"],
                    DEFAULT_CONFIG["min_mc"],
                    DEFAULT_CONFIG["max_mc"],
                    Decimal(str(DEFAULT_CONFIG["starting_money"])),
                )

                result = DEFAULT_CONFIG

        self.strategy_config_id = result["id"]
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
                config["id"],
                self.regime_id,
                self.strategy_config_id,
                symbol,
                config["active"],
            )
            for symbol, config in self.COIN_CONFIGS.items()
        ]

        await con.executemany(
            """
            INSERT INTO coins (
                id,
                regime_id,
                strategy_config_id,
                symbol,
                active
            )
            VALUES ($1, $2, $3, $4, $5)

            ON CONFLICT (id) DO UPDATE SET
                symbol = EXCLUDED.symbol,
                active = EXCLUDED.active,
                regime_id = EXCLUDED.regime_id,
                strategy_config_id = EXCLUDED.strategy_config_id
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
            coin = row["coin_id"]

            self.phase[coin] = row["phase"]

            self.reference[coin] = row["reference"] or 0.0
            self.lowest[coin] = row["lowest"] or 0.0
            self.highest[coin] = row["highest"] or 0.0

            self.market_reference[coin] = (
                row["market_reference"] or 0.0
            )
            self.market_lowest[coin] = (
                row["market_lowest"] or 0.0
            )

            self.money_to_invest[coin] = row["money_to_invest"]
            self.invested_money[coin] = row["invested_money"]
            self.shares[coin] = row["shares"]
            
            self.crashing[coin] = row["crashing"]
            self.active[coin] = row["active"]
            
            self.current_price[coin] = (
                row["current_price"] or 0.0
            )
            self.pending_action[coin] = row["pending_action"]
            self.reconciliation_required[coin] = (
                row["reconciliation_required"]
            )
            self.account_shares[coin] = (
                row["account_shares"]
            )
            self.account_free_shares[coin] = (
                row["account_free_shares"]
            )
            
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
                    Decimal("0"),
                    0,
                    0,
                ),
            )

        for symbol, config in self.COIN_CONFIGS.items():
            self.active[config["id"]] = config["active"]

        print("Coins ready")

    async def InitializeTradeParameters(self):
        base = self.order_url.rsplit("/", 1)[0]
        response = await asyncio.to_thread(requests.get, base + "/exchangeInfo", timeout=15)
        response.raise_for_status()
        data = response.json()
        info = {r["symbol"]: r for r in data["symbols"] if r["symbol"] in self.COIN_CONFIGS}
        steps = {}
        for symbol, row in info.items():
            filters = {f["filterType"]: f for f in row["filters"]}
            # Both quantity grids must be satisfied; zero market step is ignored.
            increments = [Decimal(filters[name]["stepSize"]) for name in ("LOT_SIZE", "MARKET_LOT_SIZE") if name in filters]
            increments = [v for v in increments if v > 0]
            if not increments or "LOT_SIZE" not in filters:
                continue
            scale = 10 ** max(0, *[-v.as_tuple().exponent for v in increments])
            steps[symbol] = Decimal(lcm(*(int(v * scale) for v in increments))) / scale
        self.symbol_info = info
        self.step_sizes = steps
        self.lot_step_sizes = {symbol: Decimal(f["stepSize"]) for symbol, row in info.items()
                               for f in row["filters"] if f["filterType"] == "LOT_SIZE" and Decimal(f["stepSize"]) > 0}
        missing = set(self.COIN_CONFIGS) - set(steps)
        if missing:
            print(f"[SYMBOLS UNAVAILABLE FOR ORDERS] {sorted(missing)}")
        await self.SyncServerTime()

    async def SyncServerTime(self):
        before = time.time() * 1000
        response = await asyncio.to_thread(requests.get, self.order_url.rsplit("/", 1)[0] + "/time", timeout=10)
        after = time.time() * 1000
        response.raise_for_status()
        self.time_offset = int(response.json()["serverTime"] - (before + after) / 2)
        print(f"ServerTime synced. Offset: {self.time_offset}ms")

    @restart_on_error(loop_name="BinanceStream")
    async def BinanceStream(self):

        required_fields = {
            "s", "p", "q", "f", "l", "T"
        }

        while True:
            try:
                print("Connecting to Binance WebSocket...")

                async with websockets.connect(
                    self.url,
                    ping_interval=20,
                    ping_timeout=10
                ) as ws:

                    print("[WEBSOCKET CONNECTED]")

                    async for message in ws:

                        payload = json.loads(message)

                        data = payload.get("data", payload)

                        if not isinstance(data, dict):
                            print(
                                f"[INVALID WEBSOCKET DATA] {data}"
                            )
                            continue

                        event = data.get("e")

                        # Handle scheduled Binance shutdowns.
                        if event == "serverShutdown":
                            print(
                                "[SERVER SHUTDOWN] "
                                "Reconnecting to Binance..."
                            )
                            break

                        # Only aggregate trade events are allowed.
                        if event != "aggTrade":
                            print(
                                f"[IGNORED WEBSOCKET EVENT] "
                                f"{payload}"
                            )
                            continue

                        # Validate required fields.
                        if not required_fields.issubset(data):
                            print(
                                f"[INVALID AGG TRADE] {data}"
                            )
                            continue

                        if data["s"] not in self.COIN_CONFIGS:
                            print(
                                f"[UNKNOWN SYMBOL] {data['s']}"
                            )
                            continue

                        await self.aggregate_queue.put(data)

            except Exception as e:
                print(
                    f"[WEBSOCKET DISCONNECTED] "
                    f"{type(e).__name__}: {e}"
                )

            await asyncio.sleep(5)

    async def HealthMonitor(self):

        while True:

            await asyncio.sleep(30)

            now = time.time() + self.time_offset / 1000.0

            ages = now - self.last_price_second

            fresh = (ages >= 0) & (ages <= 30)

            stale_active = np.flatnonzero(self.active & ~fresh)

            for coin_id in stale_active:
                print(
                    f"[STALE ACTIVE] "
                    f"{self.id_to_symbol[coin_id]}: "
                    f"price={self.current_price[coin_id]:.8f}, "
                    f"age={ages[coin_id]:.2f}s"
                )

            active = self.active
            opened = self.phase == 2

            print(
                f"[PRICE HEALTH] "
                f"all={np.sum(fresh)}/{self.size}, "
                f"active={np.sum(fresh & active)}/{np.sum(active)}, "
                f"positions={np.sum(fresh & opened)}/{np.sum(opened)}"
            )

            print(
                f"[HEALTH] "
                f"aggregate_queue={self.aggregate_queue.qsize()}, "
                f"update_queue={self.update_queue.qsize()}, "
                f"execution_queue={self.execution_queue.qsize()}, "
                f"database_queue={self.database_queue.qsize()}, "
                f"fresh_coins={np.sum((ages >= 0) & (ages <= 30))}"
                f"/{self.size}"
            )
            
    @restart_on_error(loop_name="AggregateStream")
    async def AggregateStream(self):
        last_processed_second = None
        while True:
            data = await self.aggregate_queue.get()

            if (
                not isinstance(data, dict)
                or data.get("e") != "aggTrade"
                or not {"s", "p", "q", "f", "l", "T"}.issubset(data)
                or data["s"] not in self.COIN_CONFIGS
            ):
                print(f"[INVALID AGGREGATION DATA] {data}")
                continue

            coin_id, price, quantity, trades = (
                self.COIN_CONFIGS[data["s"]]["id"],
                float(data["p"]),
                float(data["q"]),
                float(data["l"]) - float(data["f"]) + 1,
            )
            trade_second = data["T"] // 1000

            if last_processed_second is None:
                last_processed_second = trade_second

            if trade_second < last_processed_second:
                continue
            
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
                    vwap = (
                        data["Sums"][coin_id]
                        / data["Weights"][coin_id]
                    )

                    if np.isfinite(vwap) and vwap > 0:
                        self.last_price_second[coin_id] = data["Second"]
                        await self.ProcessSignal(coin_id, vwap)

    @handle_errors(func_name="ProcessSignal")
    async def ProcessSignal(self, coin, price):
        """Live Execution Logic Mirroring the Numba State Machine"""
        if not np.isfinite(price) or price <= 0:
            return
        self.current_price[coin] = price

        if self.market_reference[coin] <= 0:

            self.market_reference[coin] = price
            self.market_lowest[coin] = price

        if self.reference[coin] <= 0:

            self.reference[coin] = price
            self.lowest[coin] = price
            self.highest[coin] = price

            return

        market_crash_count = int(np.sum(self.crashing))

        if not self.crashing[coin]:
            if price > self.market_reference[coin]:
                self.market_reference[coin] = price
            if (
                (price - self.market_reference[coin])
                / self.market_reference[coin] * 100.0
                <= -self.sd
            ):
                self.crashing[coin] = True
                self.market_lowest[coin] = price
            market_crash_count = int(
                np.sum(self.crashing)
            )
        else:
            if price < self.market_lowest[coin]:
                self.market_lowest[coin] = price
            market_crash_count = int(
                np.sum(self.crashing)
            )
            if (
                (price - self.market_lowest[coin])
                / self.market_lowest[coin] * 100.0
                >= self.gi
            ):
                self.crashing[coin] = False
                self.market_reference[coin] = price
                self.market_lowest[coin] = price

        if self.execution_halted or not self.orders_enabled:
            return

        if self.reconciliation_required[coin]:
            return

        if self.pending_action[coin] != 0:
            return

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
                if not (
                    self.min_mc
                    <= market_crash_count
                    <= self.max_mc
                ):
                    self.phase[coin] = 0

                    self.reference[coin] = price
                    self.lowest[coin] = price
                    self.highest[coin] = price

                    return

                budget = float(self.money_to_invest[coin])

                if (
                    self.account_sync_ok
                    and budget > 0
                    and self.free_funds >= budget
                    and not np.any(self.pending_action == 1)
                    and not np.any(self.reconciliation_required)
                ):

                    self.pending_action[coin] = 1

                    self.execution_queue.put_nowait({
                        "action": "BUY",
                        "coin": coin,
                        "price": price,
                        "quote_qty": budget,
                        "strategy_config_id":
                            self.strategy_config_id,
                        "signal_second": int(
                            self.last_price_second[coin]
                        ),
                    })


        elif self.phase[coin] == 2:

            if price > self.highest[coin]:
                self.highest[coin] = price

            if (price - self.highest[coin]) / self.highest[coin] * 100.0 <= -self.gd:
                if self.shares[coin] <= 0:
                    self.reconciliation_required[coin] = True
                    return

                self.pending_action[coin] = 2

                self.execution_queue.put_nowait({
                    "action": "SELL",
                    "coin": coin,
                    "price": price,
                    "quantity": float(self.shares[coin]),
                    "strategy_config_id":
                        self.strategy_config_id,
                    "signal_second": int(
                        self.last_price_second[coin]
                    ),
                })

    def IsSignalFresh(self, data):
        now = (
            time.time()
            + self.time_offset / 1000.0
        )
        signal_age = now - data["signal_second"]
        price_age = now - self.last_price_second[data["coin"]]
        return 0 <= signal_age <= 30 and 0 <= price_age <= 30

    @handle_errors(func_name="AdjustPrecision")
    async def AdjustPrecision(
        self,
        quantity: float,
        symbol: str
    ) -> str:

        step_size = self.step_sizes[symbol.upper()]

        q = Decimal(str(quantity))
        step = Decimal(str(step_size))

        if not q.is_finite() or q <= 0:
            raise ValueError("Invalid quantity")

        if not step.is_finite() or step <= 0:
            raise ValueError("Invalid step size")

        adjusted = (q // step) * step

        result = format(adjusted, "f")

        if "." in result:
            result = result.rstrip("0").rstrip(".")

        return result

    async def CalculateTime(self):
        """Returns synchronized timestamp instantly without network calls."""
        return int(time.time() * 1000) + self.time_offset

    async def CheckUnresolvedOrders(self, con):
        unresolved = await con.fetch(
            """
            SELECT
                client_order_id,
                coin_id,
                symbol,
                side,
                status
            FROM order_journal
            WHERE status IN (
                'PENDING',
                'RECONCILE'
            )
            ORDER BY created_at
            """
        )

        print("\n========== STARTUP DIAGNOSTICS ==========")

        print(f"Unresolved orders: {len(unresolved)}")

        for coin in range(self.size):

            if (
                self.pending_action[coin] != 0
                or self.reconciliation_required[coin]
            ):

                print(
                    f"\nSymbol: {self.id_to_symbol[coin]}\n"
                    f"Phase: {self.phase[coin]}\n"
                    f"Pending action: {self.pending_action[coin]}\n"
                    f"Reconciliation required: "
                    f"{self.reconciliation_required[coin]}\n"
                    f"Bot shares: {self.shares[coin]:.12f}\n"
                    f"Binance shares: "
                    f"{self.account_shares[coin]:.12f}\n"
                    f"Binance free shares: "
                    f"{self.account_free_shares[coin]:.12f}\n"
                    f"Invested money: {self.invested_money[coin]}\n"
                    f"Highest price: {self.highest[coin]}\n"
                    f"Current price: {self.current_price[coin]}"
                )

        print("========================================\n")

        if (
            unresolved
            or np.any(self.pending_action != 0)
            or np.any(self.reconciliation_required)
        ):

            self.execution_halted = True
            self.account_sync_ok = False

            for order in unresolved:

                client_id = order["client_order_id"]
                symbol = order["symbol"]

                self.reconciliation_required[
                    order["coin_id"]
                ] = True

                try:

                    response = await self.QueryOrder(
                        symbol,
                        client_id,
                    )

                    print(
                        "[UNRESOLVED ORDER]",
                        client_id,
                        response,
                    )

                except Exception as e:

                    print(
                        "[ORDER QUERY FAILED]",
                        client_id,
                        type(e).__name__,
                    )

            raise RuntimeError(
                "Unresolved financial state. "
                "Manual reconciliation required."
            )
        
    async def QueryOrder(
        self,
        symbol,
        client_order_id,
    ):

        params = {
            "symbol": symbol,
            "origClientOrderId": client_order_id,
            "timestamp": await self.CalculateTime(),
        }

        query_string = urllib.parse.urlencode(params)

        params["signature"] = hmac.new(
            self.secret_key.encode("utf-8"),
            query_string.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

        response = await asyncio.to_thread(
            requests.get,
            self.order_url,
            headers={
                "X-MBX-APIKEY": self.api_key
            },
            params=params,
            timeout=15,
        )

        response.raise_for_status()

        return response.json()

    async def QueryOrderTrades(self, symbol, order_id):
        """Fetch one order's fills, with a bounded page count; never guess missing fills."""
        result = []
        from_id = None
        for _ in range(20):
            params = {"symbol": symbol, "orderId": int(order_id), "limit": 1000,
                      "timestamp": await self.CalculateTime()}
            if from_id is not None:
                params["fromId"] = from_id
            query = urllib.parse.urlencode(params)
            params["signature"] = hmac.new(self.secret_key.encode(), query.encode(), hashlib.sha256).hexdigest()
            response = await asyncio.to_thread(requests.get, self.order_url.rsplit("/", 1)[0] + "/myTrades",
                headers={"X-MBX-APIKEY": self.api_key}, params=params, timeout=15)
            response.raise_for_status()
            rows = response.json()
            if not isinstance(rows, list) or any(row["symbol"] != symbol or int(row["orderId"]) != int(order_id) for row in rows):
                raise RuntimeError("Unexpected trade history response")
            result.extend(rows)
            if len(rows) < 1000:
                return result
            next_id = max(int(row["id"]) for row in rows) + 1
            if from_id is not None and next_id <= from_id:
                raise RuntimeError("Trade history pagination did not advance")
            from_id = next_id
        raise RuntimeError("Too many fill pages; manual recovery required")

    @staticmethod
    def TerminalStatus(status):
        return status in {"FILLED", "CANCELED", "EXPIRED", "EXPIRED_IN_MATCH", "REJECTED"}

    @staticmethod
    def DefinitiveRejection(response):
        # Only known pre-matching-engine rejection codes. Never classify 5xx,
        # timeouts, duplicate IDs, or arbitrary -2010 errors as definitive.
        error = response.get("error")
        return (response.get("http_status") == 400 and isinstance(error, dict)
                and error.get("code") in {-1013, -1021, -1022, -1100, -1101, -1102, -1103, -1111, -1121})

    @staticmethod
    def ValidateOrderIdentity(order, response):
        if (response.get("symbol") != order["symbol"] or response.get("side") != order["side"]
                or response.get("clientOrderId") != order["client_order_id"] or response.get("type") != "MARKET"):
            raise RuntimeError("Order identity mismatch")
        if not isinstance(response.get("orderId"), int) or response["orderId"] < 0:
            raise RuntimeError("Missing exchange order ID")
        if order["binance_order_id"] is not None and order["binance_order_id"] != response["orderId"]:
            raise RuntimeError("Exchange order ID mismatch")

    def ValidateCheckpoint(self, order, state):
        raw = order["pre_state"]
        if raw is None:
            raise RuntimeError("Legacy journal entry has no verified checkpoint")
        before = json.loads(raw, parse_float=Decimal) if isinstance(raw, str) else raw
        expected_pending = 1 if order["side"] == "BUY" else 2
        if int(state["pending_action"]) != expected_pending:
            raise RuntimeError("Pending action does not match journal")
        for name in ("phase", "shares", "invested_money", "reference", "lowest", "highest"):
            if Decimal(str(before[name] or 0)) != Decimal(str(state[name] or 0)):
                raise RuntimeError(f"Pre-execution checkpoint changed: {name}")
        return before

    async def RecoverPendingOrders(self, con):
        """Startup-only, opt-in. Recover terminal orders without resubmitting any order."""
        rows = await con.fetch("SELECT * FROM order_journal WHERE status IN ('PENDING','RECONCILE') ORDER BY created_at")
        for order in rows:
            cid = order["client_order_id"]
            try:
                if order["pre_state"] is None:
                    raise RuntimeError("Legacy journal entry requires manual verification")
                response = await self.QueryOrder(order["symbol"], cid)
                self.ValidateOrderIdentity(order, response)
                if not self.TerminalStatus(response.get("status")):
                    raise RuntimeError("Order is not terminal; no automatic recovery")
                qty = Decimal(str(response["executedQty"]))
                quote = Decimal(str(response["cummulativeQuoteQty"]))
                if qty == 0 and quote == 0 and response["status"] != "FILLED":
                    await self.FinalizeNoExecution(con, cid, "Confirmed terminal zero-fill order", response)
                else:
                    fills = await self.QueryOrderTrades(order["symbol"], response["orderId"])
                    if any(row["isBuyer"] != (order["side"] == "BUY") for row in fills):
                        raise RuntimeError("Trade history side mismatch")
                    if len({row["id"] for row in fills}) != len(fills):
                        raise RuntimeError("Duplicate trade history IDs")
                    if sum((Decimal(row["quoteQty"]) for row in fills), Decimal(0)) != quote:
                        raise RuntimeError("Incomplete quote amounts in trade history")
                    response = dict(response, fills=fills, transactTime=max(int(f["time"]) for f in fills))
                    await self.ApplyExecution(con, cid, response)
                print(f"[RECOVERED] {cid}")
            except Exception as exc:
                # Preserve the existing journal and state. No order-not-found inference.
                print(f"[RECOVERY BLOCKED] {cid}: {type(exc).__name__}: {exc}")
                self.reconciliation_required[order["coin_id"]] = True
        # CheckUnresolvedOrders will block startup if any item remains unresolved.

    async def TradeRequest(self, symbol, action, quantity, quote_qty=None, client_order_id=None):
        if not self.orders_enabled:
            raise RuntimeError("Order submission is disabled")

        # Base parameters required for all spot orders
        params = {
            "symbol": symbol.upper(),
            "side": action.upper(),
            "type": "MARKET",
            "timestamp": await self.CalculateTime(),
            "newOrderRespType": "FULL",
        }

        if action == "BUY":
            params["quoteOrderQty"] = format(
                quote_qty, "f"
            )
        elif action == "SELL":
            params["quantity"] = format(
                quantity, "f"
            )
        else:
            raise ValueError(f"Unknown action: {action}")
        
        if client_order_id is None:
            raise ValueError("Missing client order ID")
        params["newClientOrderId"] = client_order_id

        query_string = urllib.parse.urlencode(params)
        signature = hmac.new(
            self.secret_key.encode("utf-8"),
            query_string.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

        params["signature"] = signature
        headers = {"X-MBX-APIKEY": self.api_key}

        response = await asyncio.to_thread(
            requests.post, self.order_url, headers=headers, params=params, timeout=10, allow_redirects=False,
        )
        res_json = response.json()

        if not response.ok:
            return {
                "http_status": response.status_code,
                "error": res_json,
            }

        return res_json

    async def CreateOrderIntent(
        self,
        data,
        symbol,
        client_order_id,
    ):

        coin = int(data["coin"])

        requested_quantity = None
        requested_quote_qty = None

        if data["action"] == "BUY":
            requested_quote_qty = data["quote_qty"]
        else:
            requested_quantity = data["quantity"]

        

        async with self.db_pool.acquire() as con:
            async with con.transaction():
                await self.PersistCoinState(con, coin)
                state = await con.fetchrow("SELECT phase, shares, invested_money, pending_action, reconciliation_required FROM coin_state WHERE coin_id=$1 FOR UPDATE", coin)
                if not state or state["pending_action"] != 0 or state["reconciliation_required"]:
                    raise RuntimeError("Persisted coin is not eligible for an order")
                if data["action"] == "BUY":
                    if state["phase"] != 1 or state["shares"] != 0 or state["invested_money"] != 0:
                        raise RuntimeError("Persisted pre-BUY position is inconsistent")
                elif state["phase"] != 2 or state["invested_money"] <= 0 or requested_quantity > state["shares"]:
                    raise RuntimeError("Persisted pre-SELL position is inconsistent")
                await con.execute(
                    """
                    INSERT INTO order_journal (
                        client_order_id,
                        coin_id,
                        symbol,
                        strategy_config_id,
                        side,
                        requested_quantity,
                        requested_quote_qty,
                        signal_price, pre_state
                    )
                    VALUES (
                        $1, $2, $3, $4,
                        $5, $6, $7, $8,
                        (SELECT jsonb_build_object('phase', phase, 'shares', shares,
                            'invested_money', invested_money, 'reference', reference,
                            'lowest', lowest, 'highest', highest)
                         FROM coin_state WHERE coin_id = $2)
                    )
                    """,
                    client_order_id,
                    coin,
                    symbol,
                    int(data["strategy_config_id"]),
                    data["action"],
                    requested_quantity,
                    requested_quote_qty,
                    float(data["price"]),
                )

                result = await con.execute(
                    """
                    UPDATE coin_state
                    SET pending_action = $2
                    WHERE coin_id = $1 AND pending_action = 0 AND NOT reconciliation_required
                    """,
                    coin,
                    int(self.pending_action[coin]),
                )

                if result != "UPDATE 1":
                    raise RuntimeError(
                        "Missing coin_state record"
                    )

    async def SaveOrderResponse(
        self,
        client_order_id,
        response,
    ):

        order_id = response.get("orderId")
        exchange_status = response.get("status")

        async with self.db_pool.acquire() as con:

            result = await con.execute(
                """
                UPDATE order_journal
                SET
                    response = $2::jsonb,
                    binance_order_id = $3,
                    exchange_status = $4,
                    updated_at = NOW()
                WHERE client_order_id = $1
                AND status = 'PENDING'
                """,
                client_order_id,
                json.dumps(response),
                order_id,
                exchange_status,
            )

            if result != "UPDATE 1":
                raise RuntimeError(
                    "Missing pending order journal record"
                )
        
    async def MarkOrderForReconciliation(
        self,
        coin,
        client_order_id,
        reason,
        response=None,
    ):

        self.reconciliation_required[coin] = True
        self.account_sync_ok = False
        self.execution_halted = True

        async with self.db_pool.acquire() as con:

            async with con.transaction():

                await con.execute(
                    """
                    UPDATE order_journal
                    SET
                        status = 'RECONCILE',
                        last_error = $2,
                        response = COALESCE(
                            $3::jsonb,
                            response
                        ),
                        updated_at = NOW()
                    WHERE client_order_id = $1
                    AND status IN (
                        'PENDING',
                        'RECONCILE'
                    )
                    """,
                    client_order_id,
                    str(reason),
                    (
                        json.dumps(response)
                        if response is not None
                        else None
                    ),
                )

                await con.execute(
                    """
                    UPDATE coin_state
                    SET reconciliation_required = TRUE
                    WHERE coin_id = $1
                    """,
                    int(coin),
                )
                            
    def CalculateExecution(self, order, state, response):
        """Pure Decimal accounting from a locked, durable pre-order state."""
        self.ValidateOrderIdentity(order, response)
        if not self.TerminalStatus(response.get("status")):
            raise RuntimeError("Cannot apply a nonterminal execution")
        qty = Decimal(str(response["executedQty"]))
        quote = Decimal(str(response["cummulativeQuoteQty"]))
        if not all(v.is_finite() and v > 0 for v in (qty, quote)):
            raise ValueError("Invalid executed amounts")
        fees = {}
        total_qty = Decimal(0)
        for fill in response["fills"]:
            amount, fee = Decimal(str(fill["qty"])), Decimal(str(fill["commission"]))
            asset = fill["commissionAsset"]
            if not isinstance(asset, str) or not asset or not amount.is_finite() or amount <= 0 or not fee.is_finite() or fee < 0:
                raise ValueError("Invalid fill")
            total_qty += amount
            fees[asset] = fees.get(asset, Decimal(0)) + fee
        if total_qty != qty:
            raise RuntimeError("Incomplete or duplicate fills")
        # FULL responses normally lack quoteQty per fill; recovered responses include it.
        if all("quoteQty" in fill for fill in response["fills"]):
            if sum((Decimal(str(f["quoteQty"])) for f in response["fills"]), Decimal(0)) != quote:
                raise RuntimeError("Fill quote totals do not match")
        old_qty = Decimal(str(state["shares"]))
        old_cost = Decimal(str(state["invested_money"]))
        if not all(v.is_finite() and v >= 0 for v in (old_qty, old_cost)):
            raise RuntimeError("Invalid pre-execution holdings")
        base_fee = fees.get(order["symbol"].removesuffix("USDC"), Decimal(0))
        quote_fee = fees.get("USDC", Decimal(0))
        price = quote / qty
        refs = {k: float(state[k] or 0) for k in ("reference", "lowest", "highest")}
        if not all(np.isfinite(v) for v in refs.values()):
            raise RuntimeError("Invalid pre-execution reference")
        reconcile = False
        released_cost = None
        realized = None
        dust = Decimal(0)
        if order["side"] == "BUY":
            if state["phase"] != 1 or old_qty != 0 or old_cost != 0 or quote > order["requested_quote_qty"]:
                raise RuntimeError("Invalid pre-BUY state or budget")
            shares, cost, phase = qty - base_fee, quote + quote_fee, 2
            if shares <= 0:
                raise RuntimeError("Nonpositive acquired shares")
            refs["highest"] = float(price)
        elif order["side"] == "SELL":
            if state["phase"] != 2 or old_qty <= 0 or old_cost <= 0 or qty > order["requested_quantity"]:
                raise RuntimeError("Invalid pre-SELL state or quantity")
            if response["status"] == "FILLED" and qty != order["requested_quantity"]:
                raise RuntimeError("Full SELL does not match requested quantity")
            remaining = old_qty - qty - base_fee
            if remaining < 0:
                raise RuntimeError("SELL exceeds bot holdings")
            # Retain version 8 policy: sub-step residual is written off as dust.
            step = Decimal(str(self.lot_step_sizes[order["symbol"]]))
            if step <= 0:
                raise RuntimeError("Invalid quantity grid")
            if remaining < step:
                dust = remaining
                shares, cost, phase = Decimal(0), Decimal(0), 0
                refs = {k: float(price) for k in refs}
            else:
                shares, cost, phase = remaining, old_cost * remaining / old_qty, 2
                # The remaining position is accounted for, but requires review before further orders.
                reconcile = True
            released_cost = old_cost - cost
            realized = quote - quote_fee - released_cost
        else:
            raise RuntimeError("Unknown side")
        if len(fees) == 1:
            fee_asset, fee_total = next(iter(fees.items()))
        else:
            fee_asset, fee_total = ("MULTI", None) if fees else (None, Decimal(0))
        return dict(refs, phase=phase, shares=shares, invested_money=cost,
                    reconciliation_required=reconcile, execution_price=price, executed_qty=qty,
                    quote_qty=quote, commission=fee_total, commission_asset=fee_asset,
                    released_cost=released_cost, realized_pnl=realized, dust_quantity=dust,
                    third_asset_fee=any(a not in (order["symbol"].removesuffix("USDC"), "USDC") and v > 0 for a,v in fees.items()))

    async def ApplyExecution(self, con, client_order_id, response):
        """Exactly-once application within PostgreSQL. Publish only after commit."""
        async with con.transaction():
            order = await con.fetchrow("SELECT * FROM order_journal WHERE client_order_id=$1 FOR UPDATE", client_order_id)
            if not order:
                raise RuntimeError("Order intent missing")
            self.ValidateOrderIdentity(order, response)
            if order["status"] == "APPLIED":
                return False
            if order["status"] not in ("PENDING", "RECONCILE"):
                raise RuntimeError("Cannot apply this journal status")
            coin = int(order["coin_id"])
            if self.id_to_symbol[coin] != order["symbol"]:
                raise RuntimeError("Coin mapping changed")
            state = await con.fetchrow("SELECT * FROM coin_state WHERE coin_id=$1 FOR UPDATE", coin)
            if not state:
                raise RuntimeError("Missing coin state")
            self.ValidateCheckpoint(order, state)
            new = self.CalculateExecution(order, state, response)
            # Match the existing NUMERIC(30,12) scale before publishing to memory.
            quantum = Decimal("0.000000000001")
            for k in ("shares", "invested_money"):
                new[k] = new[k].quantize(quantum)
            if new["phase"] == 2 and (new["shares"] <= 0 or new["invested_money"] <= 0):
                raise RuntimeError("Position cannot be represented in database precision")
            execution_time = datetime.fromtimestamp(int(response["transactTime"]) / 1000, tz=timezone.utc)
            await con.execute("""INSERT INTO executed_trades
                (coin_id,strategy_config_id,time,side,price,quantity,money,response,commission,
                 commission_asset,binance_order_id,client_order_id,cost_basis_released,
                 realized_pnl_before_third_asset_fees,dust_quantity,third_asset_fee)
                VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16)""",
                coin, int(order["strategy_config_id"]), execution_time, order["side"],
                new["execution_price"], new["executed_qty"], new["quote_qty"], json.dumps(response),
                new["commission"], new["commission_asset"], int(response["orderId"]), client_order_id,
                new["released_cost"], new["realized_pnl"], new["dust_quantity"], new["third_asset_fee"])
            updated = await con.execute("""UPDATE coin_state SET phase=$2, shares=$3, invested_money=$4,
                reference=$5, lowest=$6, highest=$7, reconciliation_required=$8, pending_action=0,
                money_to_invest=0, updated_at=NOW() WHERE coin_id=$1""",
                coin, new["phase"], new["shares"], new["invested_money"], new["reference"], new["lowest"],
                new["highest"], new["reconciliation_required"])
            if updated != "UPDATE 1":
                raise RuntimeError("Missing coin state")
            updated = await con.execute("""UPDATE order_journal SET status='APPLIED', exchange_status=$2,
                binance_order_id=$3, response=$4::jsonb, last_error=NULL, updated_at=NOW()
                WHERE client_order_id=$1 AND status IN ('PENDING','RECONCILE')""",
                client_order_id, response["status"], int(response["orderId"]), json.dumps(response))
            if updated != "UPDATE 1":
                raise RuntimeError("Journal update failed")
        for field in ("phase", "shares", "invested_money", "reference", "lowest", "highest", "reconciliation_required"):
            getattr(self, field)[coin] = new[field]
        self.money_to_invest[coin] = 0
        self.pending_action[coin] = 0
        if new["reconciliation_required"]:
            self.execution_halted = True
        return True

    async def FinalizeNoExecution(self, con, client_order_id, reason, response=None):
        """Only call for an unsubmitted intent or an explicitly proven zero execution."""
        async with con.transaction():
            order = await con.fetchrow("SELECT * FROM order_journal WHERE client_order_id=$1 FOR UPDATE", client_order_id)
            if not order or order["status"] not in ("PENDING", "RECONCILE"):
                raise RuntimeError("No pending intent to release")
            coin = int(order["coin_id"])
            state = await con.fetchrow("SELECT * FROM coin_state WHERE coin_id=$1 FOR UPDATE", coin)
            self.ValidateCheckpoint(order, state)
            if response is None:
                if order["response"] is not None or order["status"] != "PENDING":
                    raise RuntimeError("Cannot cancel previously submitted order")
            elif not self.DefinitiveRejection(response):
                self.ValidateOrderIdentity(order, response)
                if (not self.TerminalStatus(response.get("status")) or response["status"] == "FILLED"
                        or Decimal(str(response["executedQty"])) != 0 or Decimal(str(response["cummulativeQuoteQty"])) != 0):
                    raise RuntimeError("Order is not confirmed zero-fill")
            result = await con.execute("""UPDATE order_journal SET status='REJECTED', last_error=$2,
                response=COALESCE($3::jsonb,response), exchange_status=COALESCE($4,exchange_status),
                binance_order_id=COALESCE($5,binance_order_id), updated_at=NOW() WHERE client_order_id=$1""",
                client_order_id, reason, json.dumps(response) if response is not None else None,
                response.get("status") if response else None, response.get("orderId") if response else None)
            if result != "UPDATE 1":
                raise RuntimeError("Journal release failed")
            result = await con.execute("UPDATE coin_state SET pending_action=0, reconciliation_required=FALSE WHERE coin_id=$1", coin)
            if result != "UPDATE 1":
                raise RuntimeError("Coin release failed")
        self.pending_action[coin] = 0
        self.reconciliation_required[coin] = False

    def PreflightOrder(self, symbol, action, amount, price):
        """Local checks only; Binance remains authoritative for market-price based filters."""
        info = self.symbol_info.get(symbol)
        if not info or info.get("status") != "TRADING" or not info.get("isSpotTradingAllowed") or "MARKET" not in info.get("orderTypes", []):
            raise ValueError("Symbol is not available for spot MARKET orders")
        if not amount.is_finite() or amount <= 0 or not price.is_finite() or price <= 0:
            raise ValueError("Invalid order amount or price")
        if action == "BUY" and not info.get("quoteOrderQtyMarketAllowed"):
            raise ValueError("Quote-budget MARKET BUY unavailable")
        filters = {f["filterType"]: f for f in info["filters"]}
        notional = amount if action == "BUY" else amount * price
        estimated_qty = amount / price if action == "BUY" else amount
        for key in ("LOT_SIZE", "MARKET_LOT_SIZE"):
            f = filters.get(key)
            if not f:
                continue
            lo, hi, step = (Decimal(f[k]) for k in ("minQty", "maxQty", "stepSize"))
            if (lo > 0 and estimated_qty < lo) or (hi > 0 and estimated_qty > hi):
                raise ValueError(f"Estimated quantity outside {key} bounds")
            if action == "SELL" and step > 0 and amount % step != 0:
                raise ValueError(f"Quantity does not match {key}")
        f = filters.get("MIN_NOTIONAL", {})
        if f.get("applyToMarket") and notional < Decimal(f["minNotional"]):
            raise ValueError("Estimated notional below MIN_NOTIONAL")
        f = filters.get("NOTIONAL", {})
        if f.get("applyMinToMarket") and notional < Decimal(f["minNotional"]):
            raise ValueError("Estimated notional below NOTIONAL minimum")
        if f.get("applyMaxToMarket") and notional > Decimal(f["maxNotional"]):
            raise ValueError("Estimated notional above NOTIONAL maximum")

    async def FlagLocalIssue(self, coin, reason):
        self.execution_halted = True
        self.account_sync_ok = False
        self.reconciliation_required[coin] = True
        self.pending_action[coin] = 0
        async with self.db_pool.acquire() as con:
            result = await con.execute("UPDATE coin_state SET reconciliation_required=TRUE WHERE coin_id=$1 AND pending_action=0", int(coin))
            if result != "UPDATE 1":
                raise RuntimeError("Unable to persist pre-submission safety flag")
        print(f"[LOCAL EXECUTION HALT] {self.id_to_symbol[coin]}: {reason}")

    async def ExecuteOrder(self, data):
        action, coin = data["action"], int(data["coin"])
        symbol = self.id_to_symbol[coin]
        if self.execution_halted or not self.orders_enabled:
            self.pending_action[coin] = 0
            return
        if self.reconciliation_required[coin]:
            self.execution_halted = True
            return
        if not self.IsSignalFresh(data) or not await self.MoneyRequest():
            self.pending_action[coin] = 0
            return
        if self.reconciliation_required[coin]:
            self.execution_halted = True
            return
        if action == "BUY":
            raw = Decimal(str(data["quote_qty"]))
            info = self.symbol_info.get(symbol, {})
            precision = min(4, int(info.get("quoteAssetPrecision", 4)))
            amount = raw.quantize(Decimal(1).scaleb(-precision), rounding=ROUND_DOWN) if raw.is_finite() else raw
            if (self.phase[coin] != 1 or not self.active[coin] or not amount.is_finite() or amount <= 0
                    or amount > Decimal(str(self.free_funds)) or data["strategy_config_id"] != self.strategy_config_id
                    or np.any(self.reconciliation_required)):
                self.pending_action[coin] = 0
                await self.MoneyRequest()
                return
            data["quote_qty"] = amount
        elif action == "SELL":
            if self.phase[coin] != 2:
                self.pending_action[coin] = 0
                return
            adjusted = await self.AdjustPrecision(data["quantity"], symbol)
            if adjusted is None:
                await self.FlagLocalIssue(coin, "Cannot normalize SELL quantity")
                return
            amount = Decimal(adjusted)
            available = Decimal(str(self.account_free_shares[coin]))
            if not amount.is_finite() or not available.is_finite() or amount <= 0 or amount > available:
                await self.FlagLocalIssue(
                    coin,
                    f"SELL quantity unavailable: "
                    f"requested={amount}, "
                    f"available={available}, "
                    f"bot_shares={self.shares[coin]}, "
                    f"account_shares={self.account_shares[coin]}"
                )
                return
            data["quantity"] = amount
        else:
            raise ValueError("Unknown action")
        if not self.IsSignalFresh(data):
            self.pending_action[coin] = 0
            return
        try:
            self.PreflightOrder(symbol, action, amount, Decimal(str(self.current_price[coin])))
        except ValueError as exc:
            print(f"[LOCAL FILTER] {symbol} {action}: {exc}")
            # A blocked exit needs attention; do not generate endless order attempts.
            if action == "SELL":
                await self.FlagLocalIssue(coin, str(exc))
            self.pending_action[coin] = 0
            return
        client_id = uuid4().hex
        self.account_sync_ok = False
        await self.CreateOrderIntent(data, symbol, client_id)
        if not self.IsSignalFresh(data):
            async with self.db_pool.acquire() as con:
                await self.FinalizeNoExecution(con, client_id, "Signal expired before submission")
            await self.MoneyRequest()
            return
        try:
            response = await self.TradeRequest(symbol, action, quantity=data.get("quantity", 0),
                quote_qty=data.get("quote_qty"), client_order_id=client_id)
        except Exception as exc:
            await self.MarkOrderForReconciliation(coin, client_id, f"Order request failed: {type(exc).__name__}")
            return
        if not isinstance(response, dict):
            await self.MarkOrderForReconciliation(coin, client_id, "Invalid response", response)
            return
        await self.SaveOrderResponse(client_id, response)
        try:
            async with self.db_pool.acquire() as con:
                if self.DefinitiveRejection(response):
                    await self.FinalizeNoExecution(con, client_id, "Definitive API rejection", response)
                elif self.TerminalStatus(response.get("status")):
                    qty = Decimal(str(response["executedQty"]))
                    quote = Decimal(str(response["cummulativeQuoteQty"]))
                    if qty == 0 and quote == 0 and response["status"] != "FILLED":
                        await self.FinalizeNoExecution(con, client_id, "Terminal zero execution", response)
                    else:
                        await self.ApplyExecution(con, client_id, response)
                else:
                    # No financial transaction was attempted; retain the raw reply in journal.
                    raise RuntimeError("Order outcome not confirmed terminal")
        except Exception as exc:
            # Do not overwrite a possibly committed APPLIED record. Journal is authoritative on restart.
            self.execution_halted = True
            self.account_sync_ok = False
            self.reconciliation_required[coin] = True
            print(f"[EXECUTION HALTED] {symbol} {client_id}: {type(exc).__name__}: {exc}")
            raise
        if not await self.MoneyRequest():
            print(f"[POST-TRADE SYNC FAILED] {symbol}")
        else:
            # Post-fill account balances have their own freshness timestamp.
            async with self.db_pool.acquire() as con:
                await self.PersistCoinState(con, coin)

    @restart_on_error(loop_name="ExecutionStream")
    async def ExecutionStream(self):
        while True:
            data = await self.execution_queue.get()

            if self.execution_halted:
                continue

            async with self.account_lock:
                if self.execution_halted:
                    continue

                try:
                    await self.ExecuteOrder(data)

                except Exception:
                    coin = data["coin"]

                    self.reconciliation_required[coin] = True
                    self.account_sync_ok = False
                    self.execution_halted = True

                    raise

    async def PersistCoinState(self, con, coin):
        """Persist strategy and monitoring state, not the durable financial ledger."""
        result = await con.execute(
            """UPDATE coin_state SET phase=$2, reference=$3, lowest=$4, highest=$5,
            money_to_invest=$6, market_reference=$7, market_lowest=$8, crashing=$9,
            current_price=$10, updated_at=$11, reconciliation_required=$12,
            account_shares=$13, account_free_shares=$14, account_synced_at=$15
            WHERE coin_id=$1""",
            int(coin), int(self.phase[coin]), float(self.reference[coin]),
            float(self.lowest[coin]), float(self.highest[coin]),
            Decimal(str(self.money_to_invest[coin])), float(self.market_reference[coin]),
            float(self.market_lowest[coin]), bool(self.crashing[coin]),
            float(self.current_price[coin]), datetime.now(timezone.utc),
            bool(self.reconciliation_required[coin]), Decimal(str(self.account_shares[coin])),
            Decimal(str(self.account_free_shares[coin])), self.account_synced_at,
        )
        if result != "UPDATE 1":
            raise RuntimeError(f"Could not persist coin_state for coin {coin}")

    @restart_on_error(loop_name="BulkUpdates")
    async def SyncStream(self):
        last_config_refresh = time.monotonic()
        while True:
            await asyncio.sleep(
                self.account_refresh_interval
            )
            async with self.account_lock:
                if self.execution_halted:
                    # No financial-state writes while a commit/order might be uncertain.
                    print("[SYNC SKIPPED] Execution halted")
                    continue

                async with self.db_pool.acquire() as con:
                    now = time.monotonic()

                    if (
                        now - last_config_refresh
                        >= self.config_refresh_interval
                    ):
                        
                        await self.InitializeTradeParameters()
                        await self.InitializeCrons(con)
                        for config in self.COIN_CONFIGS.values():
                            coin = config["id"]
                            self.active[coin] = config["active"]
                        last_config_refresh = now

                    if not await self.MoneyRequest():
                        print(
                            "[SYNC SKIPPED] "
                            "Binance balances unavailable"
                        )
                        continue

                    coin_data = [
                        (
                            int(config["id"]),
                            bool(self.active[config["id"]]),
                            int(self.strategy_config_id),
                            int(self.regime_id),
                        )
                        for config in self.COIN_CONFIGS.values()
                    ]

                    async with con.transaction():
                        await con.executemany(
                            """
                            UPDATE coins
                            SET
                                active = $2,
                                strategy_config_id = $3,
                                regime_id = $4
                            WHERE id = $1
                            """,
                            coin_data,
                        )
                        for config in self.COIN_CONFIGS.values():
                            await self.PersistCoinState(
                                con,
                                config["id"],
                            )

    async def GetValuationPrices(self, symbols):
        if not symbols:
            return {}

        url = self.order_url.replace(
            "/order", "/ticker/bookTicker"
        )

        try:
            started = time.monotonic()

            response = await asyncio.to_thread(
                requests.get,
                url,
                params={
                    "symbols": json.dumps(symbols)
                },
                timeout=5
            )

            response.raise_for_status()

            if time.monotonic() - started > 5:
                raise RuntimeError("Slow valuation response")

            data = response.json()

            prices = {}

            for item in data:
                price = float(item["bidPrice"])
                quantity = float(item["bidQty"])

                if (
                    np.isfinite(price)
                    and price > 0
                    and np.isfinite(quantity)
                    and quantity > 0
                ):
                    prices[item["symbol"]] = price

            return prices

        except Exception as exc:
            print(
                f"[VALUATION REQUEST FAILED] "
                f"{type(exc).__name__}: {exc}"
            )

            return {}
    
    @handle_errors(fallback_value=False,func_name="MoneyRequest")
    async def MoneyRequest(self):
        """Queries Binance account balances and reconciles them with local state."""
        self.account_sync_ok = False

        params = {"timestamp": await self.CalculateTime()}
        query_string = urllib.parse.urlencode(params)
        signature = hmac.new(
            self.secret_key.encode("utf-8"),
            query_string.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        params["signature"] = signature

        headers = {"X-MBX-APIKEY": self.api_key}

        response = await asyncio.to_thread(
            requests.get,
            self.order_url.replace("/order", "/account"),
            headers=headers,
            params=params,
            timeout=10,
        )

        response.raise_for_status()
        data = response.json()

        if "balances" not in data:
            raise RuntimeError(
                f"Invalid Binance account response: {data}"
            )

        balances = {
            item["asset"]: {
                "free": float(item["free"]),
                "locked": float(item["locked"]),
            }
            for item in data["balances"]
        }

        allocation = float(
            self.CONFIGS[self.regime][
                "active_allocation_percentage_of_free_capital"
            ]
        ) / 100.0

        # Only USDC can fund USDC market orders.
        usdc = balances.get(
            "USDC", {"free": 0.0, "locked": 0.0}
        )

        free_usdc = usdc["free"]
        locked_usdc = usdc["locked"]

        open_positions = self.phase == 2
        open_ids = np.flatnonzero(open_positions)

        now = time.time() + self.time_offset / 1000.0

        price_ages = now - self.last_price_second[open_ids]

        # Independent copy: never modify strategy prices.
        open_prices = self.current_price[open_ids].copy()

        valid_mask = (
            np.isfinite(open_prices)
            & (open_prices > 0)
            & (price_ages >= 0)
            & (price_ages <= 30)
        )

        # Identify open positions without recent VWAP prices.
        stale_indices = np.flatnonzero(~valid_mask)

        if len(stale_indices) > 0:

            stale_symbols = [
                self.id_to_symbol[open_ids[i]]
                for i in stale_indices
            ]

            fallback_prices = await self.GetValuationPrices(
                stale_symbols
            )

            for i in stale_indices:

                symbol = self.id_to_symbol[open_ids[i]]

                fallback_price = fallback_prices.get(symbol)

                if fallback_price is not None:

                    open_prices[i] = fallback_price
                    valid_mask[i] = True

                    print(
                        f"[VALUATION FALLBACK] {symbol}: "
                        f"bid={fallback_price}, "
                        f"VWAP age={price_ages[i]:.2f}s"
                    )

        # Block allocation only if both price sources fail.
        if not np.all(valid_mask):

            self.free_funds = 0.0

            unavailable = [
                self.id_to_symbol[open_ids[i]]
                for i in np.flatnonzero(~valid_mask)
            ]

            print(
                f"[ALLOCATION BLOCKED] "
                f"No valid valuation for {unavailable}"
            )

        else:

            position_value = float(
                np.sum(
                    self.shares[open_ids] * open_prices
                )
            )

            portfolio_equity = (
                free_usdc
                + locked_usdc
                + position_value
            )

            maximum_exposure = (
                portfolio_equity * allocation
            )

            remaining_exposure = max(
                0.0,
                maximum_exposure - position_value
            )

            self.free_funds = min(
                free_usdc,
                remaining_exposure
            )

        eligible_coins = []

        for symbol, config in self.COIN_CONFIGS.items():
            coin_id = config["id"]
            asset = symbol.removesuffix("USDC")

            balance = balances.get(
                asset, {"free": 0.0, "locked": 0.0}
            )

            actual_shares = (
                balance["free"] + balance["locked"]
            )

            self.account_shares[coin_id] = actual_shares
            self.account_free_shares[coin_id] = balance["free"]

            # Do not silently overwrite bot-owned shares or cost basis.
            tolerance = float(self.lot_step_sizes.get(symbol, Decimal("0.00000001")))

            shares = self.shares[coin_id]
            cost = self.invested_money[coin_id]
            phase = self.phase[coin_id]

            if (
                not np.isfinite(shares)
                or not np.isfinite(cost)
                or shares < 0
                or cost < 0
            ):

                self.reconciliation_required[coin_id] = True

            elif phase == 2:

                if (
                    shares <= 0
                    or cost <= 0
                    or not np.isfinite(self.highest[coin_id])
                    or self.highest[coin_id] <= 0
                ):

                    self.reconciliation_required[coin_id] = True

            elif self.pending_action[coin_id] == 0:

                if shares > 0 or cost > 0:

                    self.reconciliation_required[coin_id] = True
                    
            if self.phase[coin_id] == 2:
                if abs(
                    actual_shares - self.shares[coin_id]
                ) > tolerance:
                    print(
                        f"[BALANCE MISMATCH] {symbol}: "
                        f"bot={self.shares[coin_id]}, "
                        f"exchange={actual_shares}"
                    )
                    self.reconciliation_required[coin_id] = True

            if (
                config["active"]
                and self.phase[coin_id] != 2
                and self.pending_action[coin_id] == 0
                and not self.reconciliation_required[coin_id]
            ):
                eligible_coins.append(coin_id)

        if np.any(self.reconciliation_required):
            self.free_funds = 0.0
        self.money_to_invest.fill(0.0)
        if eligible_coins:
            allocation_per_coin = (
                self.free_funds / len(eligible_coins)
            )

            for coin_id in eligible_coins:
                self.money_to_invest[coin_id] = (
                    allocation_per_coin
                )

        self.account_synced_at = datetime.now(timezone.utc)
        self.account_sync_ok = True
        return True
    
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
