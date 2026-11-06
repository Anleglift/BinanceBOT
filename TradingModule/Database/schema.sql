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
    
    target_regime VARCHAR(100),
    
    CHECK (min_mc >= 0),
    CHECK (max_mc >= min_mc),
    CHECK (starting_money > 0)
);

-- Current regime the market is in.
CREATE TABLE IF NOT EXISTS regime (
    id BIGSERIAL PRIMARY KEY,

    current_regime VARCHAR(100) NOT NULL,
    raw_regime VARCHAR(100) NOT NULL,
    
    pro_bullish_percent DOUBLE PRECISION NOT NULL,
    pro_bearish_percent DOUBLE PRECISION NOT NULL,

    average_above_ema DOUBLE PRECISION NOT NULL,
    
    average_adx DOUBLE PRECISION NOT NULL,
    average_adx_threshold DOUBLE PRECISION, 

    inserted_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Table with all of the actively tracked coins
CREATE TABLE IF NOT EXISTS coins (
    id SMALLINT PRIMARY KEY,
    regime_id BIGINT NOT NULL REFERENCES regime(id),
    strategy_config_id BIGINT NOT NULL REFERENCES strategy_config(id),
    
    symbol VARCHAR(20) NOT NULL UNIQUE,
    active BOOLEAN NOT NULL DEFAULT TRUE
);

-- Last know state of each coin
CREATE TABLE IF NOT EXISTS coin_state (
    coin_id SMALLINT NOT NULL REFERENCES coins(id),
    
    phase SMALLINT NOT NULL DEFAULT 0,

    current_price DOUBLE PRECISION,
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