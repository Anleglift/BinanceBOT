-- Table with all of the actively tracked coins
CREATE TABLE IF NOT EXISTS coins (
    id SMALLINT PRIMARY KEY,
    symbol VARCHAR(20) NOT NULL UNIQUE,
    active BOOLEAN NOT NULL DEFAULT TRUE
);

-- Statistics for aggregate trades
CREATE TABLE IF NOT EXISTS market_seconds (
    time TIMESTAMPTZ NOT NULL,
    coin_id SMALLINT NOT NULL REFERENCES coins(id),

    vwap DOUBLE PRECISION NOT NULL,
    volume DOUBLE PRECISION NOT NULL,
    agg_trade_count INTEGER NOT NULL,

    CHECK (volume > 0),
    CHECK (agg_trade_count > 0),

    PRIMARY KEY (time, coin_id)
);

-- Transform it into a Timescale hypertable
SELECT create_hypertable(
    'market_seconds',
    'time',
    chunk_time_interval => INTERVAL '1 day',
    if_not_exists => TRUE
);

-- current strategy configuration
CREATE TABLE IF NOT EXISTS strategy_config (
    id BIGSERIAL PRIMARY KEY,

    sd DOUBLE PRECISION NOT NULL,
    gi DOUBLE PRECISION NOT NULL,
    gd DOUBLE PRECISION NOT NULL,

    min_mc SMALLINT NOT NULL,
    max_mc SMALLINT NOT NULL,

    starting_money NUMERIC(30, 12) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CHECK (min_mc >= 0),
    CHECK (max_mc >= min_mc),
    CHECK (starting_money > 0)
);

-- Last know state of each coin
CREATE TABLE IF NOT EXISTS coin_state (
    coin_id SMALLINT NOT NULL REFERENCES coins(id),
    strategy_config_id BIGINT REFERENCES strategy_config(id),

    phase SMALLINT NOT NULL DEFAULT 0,

    reference DOUBLE PRECISION,
    lowest DOUBLE PRECISION,
    highest DOUBLE PRECISION,

    money_to_invest NUMERIC(30, 12) NOT NULL,
    invested_money NUMERIC(30, 12) NOT NULL DEFAULT 0,
    shares NUMERIC(30, 12) NOT NULL DEFAULT 0,

    market_reference DOUBLE PRECISION,
    market_lowest DOUBLE PRECISION,
    crashing BOOLEAN NOT NULL DEFAULT FALSE,

    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CHECK (phase BETWEEN 0 AND 2),
    CHECK (money_to_invest >= 0),
    CHECK (invested_money >= 0),

    PRIMARY KEY (coin_id)
);

-- Each transaction recorded with it's associated statistics.
CREATE TABLE IF NOT EXISTS executed_trades (
    id BIGSERIAL PRIMARY KEY,
    coin_id SMALLINT NOT NULL REFERENCES coins(id),
    strategy_config_id BIGINT REFERENCES strategy_config(id),

    time TIMESTAMPTZ NOT NULL,
    side VARCHAR(4) NOT NULL CHECK (side IN ('BUY', 'SELL')),

    price NUMERIC(30, 12) NOT NULL,
    quantity NUMERIC(30, 12) NOT NULL,
    money NUMERIC(30, 12),

    response TEXT,

    commission NUMERIC(30, 12),
    commission_asset VARCHAR(20),
    binance_order_id BIGINT
);

-- Important events/errors
CREATE TABLE IF NOT EXISTS bot_events (
    id BIGSERIAL PRIMARY KEY,
    time TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    level VARCHAR(20) NOT NULL,
    event VARCHAR(100) NOT NULL,
    details TEXT
);