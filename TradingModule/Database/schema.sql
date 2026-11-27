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

ALTER TABLE coin_state
    ADD COLUMN IF NOT EXISTS pending_action
        SMALLINT NOT NULL DEFAULT 0
        CHECK (pending_action BETWEEN 0 AND 2),

    ADD COLUMN IF NOT EXISTS reconciliation_required
        BOOLEAN NOT NULL DEFAULT FALSE,

    ADD COLUMN IF NOT EXISTS account_shares
        NUMERIC(30, 12) NOT NULL DEFAULT 0,

    ADD COLUMN IF NOT EXISTS account_free_shares
        NUMERIC(30, 12) NOT NULL DEFAULT 0,

    ADD COLUMN IF NOT EXISTS account_synced_at
        TIMESTAMPTZ;

ALTER TABLE executed_trades
    ADD COLUMN IF NOT EXISTS client_order_id
        VARCHAR(36);

CREATE UNIQUE INDEX IF NOT EXISTS
    executed_trades_unique_order
ON executed_trades (coin_id, binance_order_id);

CREATE UNIQUE INDEX IF NOT EXISTS
    executed_trades_unique_client_order
ON executed_trades (client_order_id);

CREATE TABLE IF NOT EXISTS order_journal (

    client_order_id VARCHAR(36) PRIMARY KEY,

    coin_id SMALLINT NOT NULL
        REFERENCES coins(id),

    symbol VARCHAR(20) NOT NULL,

    strategy_config_id BIGINT NOT NULL
        REFERENCES strategy_config(id),

    side VARCHAR(4) NOT NULL
        CHECK (side IN ('BUY', 'SELL')),

    requested_quantity NUMERIC(30, 12),

    requested_quote_qty NUMERIC(30, 12),

    signal_price DOUBLE PRECISION NOT NULL,

    status VARCHAR(30) NOT NULL DEFAULT 'PENDING',

    exchange_status VARCHAR(30),

    binance_order_id BIGINT,

    response JSONB,

    last_error TEXT,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CHECK (
        status IN (
            'PENDING',
            'RECONCILE',
            'APPLIED',
            'REJECTED'
        )
    ),

    CHECK (
        (
            side = 'BUY'
            AND requested_quote_qty IS NOT NULL
            AND requested_quote_qty > 0
            AND requested_quantity IS NULL
        )
        OR
        (
            side = 'SELL'
            AND requested_quantity IS NOT NULL
            AND requested_quantity > 0
            AND requested_quote_qty IS NULL
        )
    )
);

CREATE UNIQUE INDEX IF NOT EXISTS
    order_journal_one_pending_per_coin
ON order_journal (coin_id)
WHERE status IN ('PENDING', 'RECONCILE');

ALTER TABLE order_journal ADD COLUMN IF NOT EXISTS pre_state JSONB;

ALTER TABLE executed_trades
    ADD COLUMN IF NOT EXISTS cost_basis_released NUMERIC(30,12),
    ADD COLUMN IF NOT EXISTS realized_pnl_before_third_asset_fees NUMERIC(30,12),
    ADD COLUMN IF NOT EXISTS dust_quantity NUMERIC(30,12),
    ADD COLUMN IF NOT EXISTS third_asset_fee BOOLEAN;
