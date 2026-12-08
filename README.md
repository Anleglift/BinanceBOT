# BinanceBOT

Regime-adaptive quantitative research and automated Binance Spot execution.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![Numba](https://img.shields.io/badge/Numba-JIT-087E8B?style=flat-square) ![PostgreSQL](https://img.shields.io/badge/PostgreSQL-316192?style=flat-square&logo=postgresql&logoColor=white) ![Grafana](https://img.shields.io/badge/Grafana-Observability-F46800?style=flat-square&logo=grafana&logoColor=white)

BinanceBOT is a research-to-execution system for testing a cross-asset mean-reversion strategy, selecting parameters under different market regimes, and operating the resulting strategy on Binance Spot. The project is organized around a historical research pipeline and a separate asynchronous trading process, connected through a PostgreSQL database.

| Market universe | Signal resolution | Research dimensions | Trading venue |
| :--- | :--- | :--- | :--- |
| 29 observed assets | 1-second trade VWAP | 5 parameters | Binance Spot, USDC pairs |

**Project status:** experimental live system. The implementation includes financial reconciliation and durable order tracking; neither profitability nor sustained production reliability has been established. The latest runtime evidence is documented in [Operational measurements](#operational-measurements).

> [!IMPORTANT]
> Live orders are disabled by default. This is experimental software, not an audited trading platform or a guarantee of returns. Review the [configuration](#configuration-reference), [known limitations](#limitations--roadmap), and safety checks before connecting a funded account.

## Contents

- [Overview](#overview)
- [System architecture](#system-architecture)
- [Repository structure](#repository-structure)
- [Trading strategy](#trading-strategy)
- [Market regime engine](#market-regime-engine)
- [Quantitative research](#quantitative-research)
- [Live execution engine](#live-execution-engine)
- [Financial integrity](#financial-integrity)
- [Database](#database)
- [Grafana observability](#grafana-observability)
- [Operational measurements](#operational-measurements)
- [Quick start](#quick-start)
- [Configuration reference](#configuration-reference)
- [Operations & troubleshooting](#operations--troubleshooting)
- [Testing and validation checklist](#testing-and-validation-checklist)
- [Limitations & roadmap](#limitations--roadmap)
- [References](#references)
- [Documentation scope](#documentation-scope)

## Overview

The strategy identifies price declines followed by a recovery, then manages a position with a trailing drawdown exit. The cross-asset crash count gates entries. A regime classifier determines which assets may trade and how much capital can be exposed. A configuration that performs well in one market condition is not assumed to transfer to another.

The system separates research from trading: the offline engine can evaluate many parameter combinations, while the live process focuses on execution, state recovery, and account consistency.

| Capability | Description |
| --- | --- |
| Data acquisition | Binance daily aggregate-trade archives, normalized and compressed into per-second Parquet files |
| Research | Numba-compiled simulation, shared-memory multiprocessing and multi-resolution parameter search |
| Market context | Volume-weighted EMA/ADX regime classification and cross-asset crash consensus |
| Execution | Async WebSocket pipeline, USDC spot market orders and regime-aware capital allocation |
| Safety | Persistent order intents, balance reconciliation, exchange filters, signal freshness and opt-in recovery |
| Observability | PostgreSQL financial state, Grafana dashboards and queue/freshness health logs |

The main architectural decision is to keep strategy state separate from account state and exchange order state. A BUY signal is not a purchase, an HTTP response is not a committed database transaction, and an exchange holding is not necessarily a strategy-owned position. These distinctions are important when a network error, fee deduction or process restart interrupts an order.

## System architecture

```mermaid
flowchart TB
    subgraph R["01 · Offline quantitative research"]
        A[Binance historical aggTrades · USDT] --> B[Daily 1s VWAP Parquet]
        B --> C[Numba backtest engine]
        C --> D[Coarse → Detailed → Fine search]
        D --> E[5D density regions]
        E --> F[Chronological validation]
        F --> G[Risk-aware leaderboard]
    end
    subgraph M["02 · Market context & parameter refresh"]
        H[Binance 6h klines] --> I[EMA / ADX / directional indicators]
        I --> J[Volume-weighted regime detector]
        J --> K[Regime history]
        K --> L[RefreshParameters]
        L --> C
    end
    subgraph T["03 · Live trading"]
        W[Binance Spot WebSocket · USDC] --> X[Validate / aggregate trades]
        X --> Y[1s VWAP strategy engine]
        Y --> Z[Execution queue & safety checks]
        Z --> O[Durable order intent]
        O --> P[Binance signed REST order]
        P --> Q[Validate fills & apply execution]
        N[Binance account API] --> V[Balance sync & allocation]
        V --> Z
    end
    G --> DB[(PostgreSQL)]
    K --> DB
    DB --> Y
    DB --> V
    O --> DB
    Q --> DB
    DB --> GF[Grafana dashboards]
    classDef research fill:#EDE9FE,stroke:#7C3AED,color:#24134F
    classDef live fill:#CCFBF1,stroke:#0D9488,color:#134E4A
    classDef store fill:#DBEAFE,stroke:#2563EB,color:#172554
    class A,B,C,D,E,F,G research
    class W,X,Y,Z,O,P,Q,N,V live
    class DB,GF store
```

The live engine consumes aggregate trades continuously. Separate research jobs read historical data and publish strategy candidates through PostgreSQL; the running bot periodically refreshes the selected configuration. The Grafana dashboards read the same database to expose financial state and operational health.

## Repository structure

The layout below reflects module imports and paths in the reviewed source. The precise location of the live entry point and dashboard exports may differ in the checkout; adjust those two paths as needed. Generated directories appear after running the corresponding jobs.

```text
BinanceBOT/
├── AnalysisModule/
│   ├── FullAnalysis.py                # Multi-phase search orchestration
│   ├── HistoricalAnalysis.py          # Numba simulator & parallel search
│   ├── ResultsAnalysis.py             # Scoring & 5D density regions
│   ├── AnalysisValidation.py          # Chronological candidate replay
│   ├── AnalysisResults/               # Generated search manifests & batches
│   └── TempFiles/                     # Generated promising-region files
├── DownloadModule/
│   ├── DownloadHistoricalTrades.py     # Download, normalize, aggregate
│   └── HistoricalTrades/              # Generated daily Parquet partitions
├── UtilityModule/
│   └── BestValidationParameters.py    # Risk filters & weighted ranking
├── TradingModule/
│   ├── RealTimeStats.py               # Live engine (entry-point location to verify)
│   ├── Jobs/
│   │   ├── RegimeDetector.py          # Volume-weighted market regime
│   │   ├── RefreshParameters.py        # Rolling parameter recalibration
│   │   └── coins_regimes.json          # Asset universe & regime policies
│   ├── Database/
│   │   └── schema.sql                 # Tables, constraints & migrations
│   ├── HistoricalTrades/              # Generated rolling research data
│   ├── AnalysisResults/               # Generated refresh search outputs
│   └── ValidationsResults/            # Generated validation results / CSV
├── Binance_Stats_Auto_Zoom.json         # Grafana export (location to verify)
├── Binance_Stats_Last_N_Days.json      # Grafana export (location to verify)
├── .env                              # Local only; never commit secrets
└── README.md
```

## Trading strategy

### 1. Price input: volume-weighted average price

Both the historical data pipeline and live aggregation produce a VWAP for each second that contains trades:

```math
\operatorname{VWAP}_t = \frac{\sum_{i \in t} p_i q_i}{\sum_{i \in t} q_i}
```

For example, trades of 2 units at 100 and 3 units at 101 produce a VWAP of **100.60**. Seconds without trades are not treated as fresh price observations. The live aggregator uses a two-second grace period to accept late arrivals before processing a bucket.

### 2. Five-dimensional strategy configuration

| Parameter | Meaning | Trigger |
| --- | --- | --- |
| `SD` | Sudden Decrease (%) | Price falls from the tracked reference high by at least SD |
| `GI` | Gradual Increase (%) | Price rebounds from the post-drop low by at least GI |
| `GD` | Gradual Decrease (%) | Price drops from the post-entry high by at least GD |
| `MIN_MC` | Minimum market crash count | Lower bound on market-wide crash consensus at entry |
| `MAX_MC` | Maximum market crash count | Upper bound on market-wide crash consensus at entry |

These are percentages, not decimal fractions: `SD=3.0` means 3%, not 300%.

For a price observation $P_t$, let $R_t$ be the tracked reference high, $L_t$ the lowest observation after the drop and $H_t$ the highest observation since entry. The three percentage triggers are:

```math
100\frac{R_t-P_t}{R_t}\geq SD,\qquad
100\frac{P_t-L_t}{L_t}\geq GI,\qquad
100\frac{H_t-P_t}{H_t}\geq GD.
```

The reference, low and high are stateful, not fixed lookback indicators. In particular, GD is a trailing decline from the highest tracked post-entry observation rather than a fixed stop from the purchase price. A quiet market can leave those extrema unchanged for some time.

### 3. Per-coin state machine

```mermaid
stateDiagram-v2
    [*] --> Idle
    state "Phase 0 · Track reference high" as Idle
    state "Phase 1 · Track low / wait for rebound" as Rebound
    state "Phase 2 · Track position high" as Position
    Idle --> Rebound: Drawdown >= SD
    Rebound --> Idle: Rebound but crash gate fails
    Rebound --> Position: Rebound >= GI + gate + confirmed BUY
    Position --> Position: Update high / partial residual retained
    Position --> Idle: GD trigger + confirmed full exit
```

- **Phase 0 — Idle:** track the highest observed reference until the sudden-decrease threshold is crossed.
- **Phase 1 — Rebound:** track the lowest observed price. A sufficient recovery can generate a BUY signal if the market crash bounds and execution conditions are satisfied.
- **Phase 2 — Position:** track the post-entry high. A drop of at least GD generates a SELL signal; the position is reset only after confirmed execution accounting. Material partial residuals require review.

The live engine also tracks `pending_action` separately: `0` = none, `1` = BUY, `2` = SELL. A queued signal is not a confirmed position.

### 4. Worked example (illustrative, not measured performance)

Assume `SD=5`, `GI=3`, `GD=2`, `MIN_MC=2`, `MAX_MC=15`, and a crash count of 7 at entry. Ignore fees and slippage for the signal illustration.

![Illustrative strategy signal sequence](assets/strategy-sequence.png)

| Event | Price | Calculation | Result |
| --- | ---: | --- | --- |
| Reference high | 105.00 | — | Phase 0 |
| Sudden drop | 99.75 | `(105 - 99.75) / 105 = 5%` | Phase 1 |
| New low | 96.00 | — | Update low |
| Rebound | 98.88 | `(98.88 - 96) / 96 = 3%` | BUY signal if gate passes |
| Position high | 106.00 | — | Update trailing high |
| Pullback | 103.88 | `(106 - 103.88) / 106 = 2%` | SELL signal |

If fills happened exactly at the example signal prices, the gross return would be approximately 5.06%. Actual executions are affected by latency, spread, slippage and commissions. The historical simulator executes on the next observation for that coin; the live bot submits a market order asynchronously.

### 5. Cross-asset crash consensus

Each tracked asset maintains a separate market reference, market low and crash flag. A drop beyond SD activates the flag; recovery by GI clears it. The strategy counts flagged assets and tests:

```math
\mathrm{MIN\_MC} \leq \sum_{i=1}^{29} \mathbf{1}_{\{\mathrm{crashing}_i\}} \leq \mathrm{MAX\_MC}
```

Even inactive assets are observed for market context. The count is a strategy-defined proxy, not a standardized market-crash indicator. It can be influenced by stale observations and asynchronous arrival order.

## Market regime engine

`RegimeDetector.py` evaluates the configured universe using up to 1,000 six-hour Binance candles per asset. It computes EMA(50), ADX(14), +DI and −DI. The ADX threshold uses the rolling 80th percentile over 112 observations (minimum 35), defaults to 25 where unavailable, and is floored at 15 during classification.

A coin contributes its quote volume to bullish consensus when price is above the EMA, ADX meets the threshold and +DI exceeds −DI. The mirrored conditions identify bearish consensus. Consensus percentages are weighted by quote volume rather than treating every asset equally.

| Raw regime | Classification priority |
| --- | --- |
| `overheated_regime` | Bullish volume ≥ 95% |
| `bullish_regime` | Bullish volume ≥ 60% |
| `bearish_regime` | Bearish volume ≥ 60% |
| `stagnant_regime` | Otherwise |

The detector uses the previous four recorded raw regimes and the new observation to reconstruct a smoothed state: three consecutive matching trending classifications confirm a trend, while two stagnant classifications confirm stagnation. The result is a short-history heuristic, not a guarantee of persistence. A scheduled job should run on a consistent cadence; six-hour candle resolution is not itself a scheduler.

### Regime-specific trading universe

All 29 assets are monitored. The updated policy disables BNB as a traded asset in every regime and keeps it available as a fee reserve and market observer.

![Regime-specific active assets and exposure targets](assets/regime-universe.png)

| Regime | Exposure target | Active pairs (USDC suffix omitted) |
| --- | ---: | --- |
| Bearish | 20% | BTC, ETH |
| Stagnant | 60% | BTC, ETH, XRP, LTC, SOL, AVAX, LINK, ADA |
| Bullish | 90% | SOL, AVAX, NEAR, SUI, APT, DOGE, PEPE, WIF, FLOKI, INJ |
| Overheated | 50% | BTC, ETH, XRP, SOL, AVAX |

The research filters and ranking weights also vary by regime. These are configuration values from the reviewed source, not measured risk or return:

| Regime | Min / max trades per day | Base drawdown limit | Annual Sharpe bounds | Rank weights: return / Calmar / Sharpe |
| --- | ---: | ---: | ---: | ---: |
| Bearish | 0 / 0.2 | 1.5% | 0–4.0 | 5% / 60% / 35% |
| Stagnant | 0 / 0.8 | 2.0% | 0.5–3.0 | 15% / 50% / 35% |
| Bullish | 1.2 / 999 | 4.5% | 1.0–3.5 | 50% / 25% / 25% |
| Overheated | 0.8 / 2.5 | 2.5% | 1.5–3.5 | 20% / 40% / 40% |

The upper trade-frequency value of 999 in the bullish configuration is effectively a sentinel for an unconstrained ceiling in the region scoring logic. The validation leaderboard expands its base drawdown limit according to the test duration. The preliminary region filter compares the raw simulator Sharpe-like ratio against `min_annual_sharpe`, while the leaderboard compares an annualized version; these two filters are not statistically equivalent.

> The December 6 configuration replaced BNB with ADA in stagnation and XRP in overheated conditions. These changes are operational policy, not independently validated claims of superior returns. Existing positions may still be managed for exits after a coin becomes inactive; the target allocation does not force liquidation on a regime change.

<details>
<summary><b>Full observer universe (29 assets)</b></summary>

`BTC` · `ETH` · `BNB` · `XRP` · `LTC` · `SOL` · `AVAX` · `LINK` · `ADA` · `DOT` · `NEAR` · `UNI` · `AAVE` · `SUI` · `APT` · `DOGE` · `SHIB` · `PEPE` · `WIF` · `BONK` · `FLOKI` · `ORDI` · `JUP` · `ENA` · `PENDLE` · `WLD` · `TAO` · `RUNE` · `INJ`

Stable integer IDs connect research arrays, live arrays and database rows. Do not reorder or reuse IDs in an existing database without a controlled migration.

</details>

## Quantitative research

### Historical data acquisition

`DownloadModule/DownloadHistoricalTrades.py` fetches daily Binance Spot aggregate trade ZIP files from `data.binance.vision`, parses trade timestamps (millisecond or microsecond), aggregates weighted prices per second, excludes zero-quantity seconds and writes Zstandard-compressed Parquet.

```text
DownloadModule/HistoricalTrades/
└── 2026-10-04/
    ├── BTCUSDT_aggTrades.parquet
    ├── ETHUSDT_aggTrades.parquet
    └── ...
```

| Parquet field | Meaning |
| --- | --- |
| `timestamp` | UTC second |
| `price` | Volume-weighted price |
| `quantity` | Total base-asset quantity in that second |

> [!NOTE]
> **Research uses USDT pairs; live execution uses USDC pairs.** The active mask translates USDC symbols to corresponding USDT symbols. Differences in liquidity, spread, price gaps and volume mean backtest/live parity is limited even when the signal rules match. The database schema in this snapshot stores current state and financial records, not the complete live market-second feed.

### Simulation and execution model

`HistoricalAnalysis.py` uses Numba JIT compilation and contiguous NumPy state arrays, with independent starting cash allocations of 500 per active coin. Large historical arrays are shared across worker processes. Worker count is constrained by CPU, memory, task count and an eight-worker maximum.

| Assumption | Reviewed simulation assumption |
| --- | ---: |
| Starting capital per active coin | 500 quote units |
| Simulated fee per side | 0.15% |
| BTC / ETH slippage per side | 0.05% |
| Selected meme-asset slippage per side | 0.30% |
| Other default slippage per side | 0.15% |

Signals become pending actions, executed on the next price observation for the relevant coin. BUY fills include adverse slippage and fees; SELL fills similarly reduce proceeds. Open positions are marked to estimated net liquidation value. Drawdown is updated during the high-frequency simulation, not merely at daily snapshots. Simulated costs are assumptions, not Binance's actual fee schedule.

### Adaptive five-dimensional grid search

```mermaid
flowchart LR
    A["Coarse · 0.50%"] --> B["Score + density"] --> C["Detailed · 0.10%"] --> D["Score + density"] --> E["Fine · 0.05%"] --> F["Final candidate regions"] --> G["Validation + ranking"]
    classDef c fill:#EDE9FE,stroke:#7C3AED,color:#24134F
    class A,C,E c
```

| Phase | SD / GD / GI step | Crash-bound step | Max regions selected | Local density radius | Max region distance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coarse | 0.50 | 5 | 15 | 1 | 4 |
| Detailed | 0.10 | 3 | 10 | 1 | 5 |
| Fine | 0.05 | 1 | 10 | 1 | 6 |

The twelve supplied initial boxes span SD and GD from 0 to 10%, GI from 0 to 15%, MIN_MC from 0 to 29 and MAX_MC from 5 to 29. At the coarse step, their union covers the full regular grid inside those bounds; not every integer crash count is on the step-5 grid. `MakeDisjointSearchRegions()` subtracts overlapping grid boxes before evaluation to avoid redundant parameter combinations. `FullAnalysis.py` constructs rolling historical windows, persists a run manifest and stores results in isolated run directories. Existing batch files are skipped on reruns.

For a window length `W` and overlap `O`, successive windows shift by `W - O` calendar days. With `W=14` and `O=7`:

```text
Days       01 02 03 04 05 06 07 08 09 10 11 12 13 14 15 16 17 18 19 20 21
Window A   ██ ██ ██ ██ ██ ██ ██ ██ ██ ██ ██ ██ ██ ██
Window B                        ██ ██ ██ ██ ██ ██ ██ ██ ██ ██ ██ ██ ██ ██
                                └──── overlap ────┘
```

Overlapping windows offer different initial conditions but are not independent samples. They must not be interpreted as a leakage-free out-of-sample test. The supplied `TOP_N` cap is extremely high; restrict it deliberately if memory or disk space is limited. The current simulator returns all successful candidate evaluations; later filtering selects eligible results.

### Search-space size

A complete grid grows as the product of the number of grid values on each of the five axes, subject to `MIN_MC <= MAX_MC`. In the initial coarse grid there are 21 values each for SD and GD, 31 for GI, and 20 admissible crash-bound pairs (the step-5 grid stops at 25). This gives **273,420 candidate parameter sets per window** before evaluating any strategy.

For comparison, a hypothetical uniform fine grid over the same continuous bounds has 201 SD values, 201 GD values, 301 GI values and 450 admissible integer crash-bound pairs: **5,472,315,450 candidates per window**. This is a combinatorial calculation, not an observed run size. The implemented pipeline restricts later phases to promising regions instead of evaluating this full grid.

```mermaid
flowchart LR
    A["Coarse grid<br/>273,420 candidates"] --> B["Filter and score<br/>per-window metrics"]
    B --> C["5D neighborhoods<br/>retain promising regions"]
    C --> D["Detailed and fine<br/>search inside region bounds"]
    E["Hypothetical full fine grid<br/>5,472,315,450 candidates"] -. "avoided by regional refinement" .-> D
    classDef actual fill:#e6f0f5,stroke:#37647b,color:#183745
    classDef hypothetical fill:#f4ede2,stroke:#a27842,color:#523a20
    class A,B,C,D actual
    class E hypothetical
```

![Theoretical grid size comparison](assets/search-space.png)

### Region scoring and density

`ResultsAnalysis.py` filters candidates by regime-specific minimum return, drawdown, Sharpe and at least two closed trades. It groups identical parameter sets across windows and computes evidence based on the fraction of tested windows in which each candidate survived.

```math
\mathrm{Score}=\max(0,\overline{S})\,\max(0,\overline{C})\,\sqrt{\mathrm{WinnerRate}}\,\mathrm{FrequencyMultiplier}
```

Here `S` is the simulation's trade-return Sharpe-like ratio and `C` is its return/drawdown ratio. Frequency penalties depend on the regime's trading-rate bounds. Positive-scoring candidates are classified by empirical score quantiles:

| Strength | Score threshold | Role |
| --- | --- | --- |
| CORE | ≥ 98th percentile | Density peaks and region seeds |
| STRONG | ≥ 95th percentile | Attach promising nearby candidates |
| SUPPORT | ≥ 90th percentile | Broaden region evidence |
| WEAK | Below 90th percentile | Not used as strong region support |

![Illustrative two-dimensional slice of the five-dimensional score space](assets/density-slice.png)

Each strategy is mapped to a five-dimensional integer grid cell $g$. Density is computed only for CORE cells by summing the scores of neighboring CORE cells within a Chebyshev radius $r$:

```math
D(g)=\sum_{h\in C,\;\lVert g-h\rVert_\infty\leq r}\frac{S(h)}{1+\lVert g-h\rVert_\infty}
```

At radius one the neighborhood contains up to $3^5=243$ cells including the center. For example, a CORE cell with score 4 and two adjacent CORE cells with scores 3 and 2 has density 6.5; its isolated score alone is not the density. Peaks are selected in descending density order, suppressing candidates at Manhattan distance less than three from existing peaks. Other CORE, STRONG and SUPPORT points are assigned within the phase-specific Manhattan-distance limits, and the next grid is padded around the resulting regions.

```mermaid
flowchart LR
    A["Candidate results"] --> B["Group by all five parameters"]
    B --> C["Compute score and strength"]
    C --> D["CORE neighborhood density"]
    D --> E["Suppress nearby peaks"]
    E --> F["Assign CORE / STRONG / SUPPORT"]
    F --> G["Padded next-phase regions"]
```

The algorithm uses grid coordinates, local density, non-maximum suppression, distance-based assignment and padded region bounds to refine the next search phase. This favors neighborhoods of candidates rather than blindly selecting a single maximum. Ties can make the quantile groups larger than their nominal percentages.

### Chronological validation

`AnalysisValidation.py` replays each candidate using the shared simulation engine and keeps state across daily chunks. It can optionally verify parity with the search engine (money, phases, initialization, drawdown, counts and Sharpe), and saves:

- `Summary.parquet` — daily portfolio and trading metrics.
- `Coins.parquet` — optional per-coin daily histories.
- `FinalCoins.parquet` — optional final per-coin snapshot.

The validation leaderboard includes return, drawdown, trade count, win rate, expectancy, profit factor, losing streak and risk-adjusted ratios. `BestValidationParameters.py` annualizes the trade-return Sharpe-like statistic using the observed trade frequency, applies regime-specific constraints, deduplicates functionally similar results and combines weighted profit/Calmar/Sharpe ranks (lower score is better). These are project-defined estimates, not necessarily textbook daily-return Sharpe or annualized Calmar.

### Rolling parameter refresh

`TradingModule/Jobs/RefreshParameters.py` downloads recent completed archive dates, prunes older files, reads the latest regime and configuration, and recalibrates around the previous candidate. Its percentage search margins are ±25% normally and ±40% for bearish conditions (subject to configured bounds); it skips the coarse phase and searches the detailed/fine regions. The current refresh uses a 30-day search window and validates on those same dates before attempting to insert the highest-ranked candidate into `strategy_config`. The code also defines a defensive bearish fallback; verify the conditions under which it is invoked before treating it as an automatic operational safeguard.

> [!WARNING]
> Replaying the same data confirms consistency and provides detailed statistics; it is **not independent out-of-sample validation**. The leaderboard may relax Sharpe and drawdown filters when no candidate passes, and eventually fall back to broader candidates. Review the result before live use. Run independent forward/holdout tests and use distinct run IDs when changing the regime, policy or input data: the default manifest does not capture every input dependency.

## Live execution engine

### Async workers

| Worker | Responsibility |
| --- | --- |
| `BinanceStream()` | Receive combined aggregate-trade messages; validate event type and reconnect |
| `AggregateStream()` | Accumulate per-coin weighted prices and trade counts in second buckets |
| `UpdateStream()` | Compute valid VWAPs, update freshness and invoke signal processing |
| `ExecutionStream()` | Serialize order execution using an account lock |
| `SyncStream()` | Refresh balances and persist state; periodically refresh regime and parameters |
| `DatabaseStream()` | Consume queued database writes and event logs |
| `HealthMonitor()` | Report queue lengths and freshness across all, active and open-position assets |

The health monitor and event-validation changes reflect the December 8 operational updates; they are not in the older December 4 file snapshot.

### Capital allocation

The live bot uses shared USDC capital, rather than the independent fixed cash allocations of the simulator. With `a` as the regime's target exposure fraction and `V` as the estimated value of strategy-owned open positions:

```math
E=\mathrm{USDC}_{free}+\mathrm{USDC}_{locked}+V
```

```math
F=\min\left(\mathrm{USDC}_{free},\max(0,aE-V)\right)
```

`F` is then divided among eligible active coins without open positions or pending/reconciliation flags. The default valuation excludes non-strategy assets, including the dedicated BNB reserve.

**Example:** if 2,400 USDC is free, no USDC is locked, strategy positions are valued at 600 USDC, and the regime target is 60%, then portfolio equity is 3,000, target exposure is 1,800, and remaining allocatable capital is 1,200 USDC. If six coins are eligible, each receives a provisional budget of 200 USDC.

If an open-position VWAP is invalid or older than 30 seconds, the reviewed version blocks new allocation. This is separate from the per-order freshness check and does not by itself prohibit a fresh SELL signal.

### Market order lifecycle

```mermaid
sequenceDiagram
    participant S as Signal engine
    participant X as Execution worker
    participant D as PostgreSQL
    participant B as Binance Spot
    S->>X: BUY / SELL signal + timestamp
    X->>B: Fresh account balances
    X->>X: Freshness, funds and exchange filter checks
    X->>D: Persist intent + pre-order state (PENDING)
    X->>B: Signed MARKET request + clientOrderId
    alt Confirmed terminal execution
        B-->>X: Order + fills
        X->>D: Atomic trade + state + APPLIED
        X->>B: Resync balances
    else Confirmed zero-fill / definitive rejection
        X->>D: REJECTED / clear pending state
    else Unknown or inconsistent outcome
        X->>D: Preserve unresolved intent for reconciliation
        X->>X: Halt execution where required
    end
```

BUY market orders use a quote budget (`quoteOrderQty`); SELL market orders use an adjusted base quantity. Binance exchange information is used to validate tradability, quantity increments and applicable notional/lot-size filters. A client-generated unique order ID is persisted before submission. Uncertain responses are not a reason to submit the same order again.

## Financial integrity

### Durable order journal

| Journal state | Meaning |
| --- | --- |
| `PENDING` | Durable intent exists; outcome not fully applied |
| `RECONCILE` | Requires exchange verification / financial review |
| `APPLIED` | Confirmed execution applied to local financial records |
| `REJECTED` | Definitive no-execution outcome finalized |

The engine checks exchange order identity, terminal status, fill totals and the durable pre-order checkpoint. `ApplyExecution()` locks rows and updates the journal, executed trade and coin state in one PostgreSQL transaction; in-memory financial state is published after commit. Unique indexes help prevent applying an order twice. This is exactly-once **local accounting** under the implemented database transaction, not a guarantee of exactly-once network delivery.

`BOT_AUTO_RECOVER=1` enables startup-only recovery of verifiable terminal orders using their original client order IDs and exchange fills. It does not resubmit orders or infer that an unrecognized order never existed. Unresolved state still blocks startup.

### Cost basis and commissions

The execution calculator aggregates actual fill commissions by asset using `Decimal` arithmetic. Persisted monetary amounts use `NUMERIC(30,12)`; strategy state and some balance calculations still use floating-point arrays.

For a BUY, base-asset commission reduces received strategy shares and quote-asset commission increases cost basis. For a SELL, base-asset commission reduces remaining shares, and quote-asset commission reduces realized proceeds. Partial residual positions retain a proportional cost basis and are flagged for review; a residual below the lot step is treated as dust.

```math
\mathrm{RealizedPnL}_{\text{before third-asset fees}}=\mathrm{QuoteReceived}-\mathrm{QuoteFee}-\mathrm{ReleasedCostBasis}
```

A fee paid in BNB is not automatically converted to USDC in the reviewed implementation. For accurate net P&L, each third-asset commission must be valued at the time of its corresponding execution, without double counting base/quote fees already handled.

### BNB fee reserve policy

BNB is observed but not traded by the strategy in any regime. It can be held separately to cover Binance fees when the account's BNB fee-payment setting is enabled and sufficient BNB is available. Applicable discounts and fee rates depend on account and exchange conditions.

This policy prevents fees charged for other symbols from unexpectedly consuming BNB shares assigned to an open BNB strategy position. If migrating an existing BNB position into a reserve, stop execution and reconcile ownership, cost basis and actual balance first. Record the reclassification separately; do not fabricate a SELL trade or delete trade history.

The account reconciliation code intentionally distinguishes exchange holdings from bot-owned holdings. It compares balances for open positions within a lot-step tolerance, but excess balances outside phase 2 are not automatically treated as mismatches. That supports reserves/dust, but also leaves a detection gap for accidentally untracked assets.

### Reconciliation case study: fee reserve and exchange state

During live debugging on December 6, the bot's recorded BNB balance exceeded the exchange balance by 0.00084280 BNB. Inspection of the actual fill commission records explained the entire difference:

| Source of BNB consumption | Commission (BNB) |
| --- | ---: |
| BTCUSDC execution | 0.00042726 |
| XRPUSDC execution | 0.00041554 |
| Total | 0.00084280 |
| Unexplained difference | 0.00000000 |

The issue was not a lost order: the BNB balance was being used both as a strategy position and as an account-wide fee source. The remaining asset was reclassified as a reserve; trade history was retained and no fictitious sell was created. Disabling BNB in all regime masks avoids repeating that ownership conflict.

A second incident involved a cached exchange UI displaying XRP after the bot had closed the position. The order response reported `FILLED`, the journal recorded `APPLIED`, and a later account synchronization reported zero XRP. The historical entry and exit prices were 0.782400 and 0.766731 USDC, respectively, implying a realized return of approximately -2.00% before third-asset commissions. This is one actual trade, not an estimate of strategy performance. Position sizes, account balances and order identifiers are intentionally omitted.

The useful lesson is that the order journal, fill response and fresh account API can be cross-checked before modifying financial state. UI snapshots alone are insufficient evidence of an accounting error.

## Database

The supplied `TradingModule/Database/schema.sql` creates the following PostgreSQL tables and additive migrations. It does not require TimescaleDB-specific SQL in this version. Back up existing data before schema changes.

```mermaid
erDiagram
    REGIME ||--o{ COINS : current_regime
    STRATEGY_CONFIG ||--o{ COINS : current_strategy
    COINS ||--o| COIN_STATE : tracks
    COINS ||--o{ EXECUTED_TRADES : executes
    STRATEGY_CONFIG ||--o{ EXECUTED_TRADES : strategy_at_execution
    COINS ||--o{ ORDER_JOURNAL : intents
    STRATEGY_CONFIG ||--o{ ORDER_JOURNAL : strategy_at_signal
    REGIME {
        bigint id PK
        varchar current_regime
        varchar raw_regime
        float average_adx
        timestamp inserted_at
    }
    STRATEGY_CONFIG {
        bigint id PK
        float sd
        float gi
        float gd
        smallint min_mc
        smallint max_mc
        varchar target_regime
    }
    COINS {
        smallint id PK
        varchar symbol UK
        boolean active
        bigint regime_id FK
        bigint strategy_config_id FK
    }
    COIN_STATE {
        smallint coin_id PK, FK
        smallint phase
        numeric shares
        numeric invested_money
        numeric account_shares
        boolean reconciliation_required
        smallint pending_action
    }
    EXECUTED_TRADES {
        bigint id PK
        smallint coin_id FK
        varchar side
        numeric quantity
        numeric price
        varchar client_order_id UK
        numeric realized_pnl_before_third_asset_fees
    }
    ORDER_JOURNAL {
        varchar client_order_id PK
        smallint coin_id FK
        varchar status
        jsonb pre_state
        jsonb response
        timestamp updated_at
    }
    BOT_EVENTS {
        bigint id PK
        timestamp time
        varchar level
        varchar event
        text details
    }
```

The diagram shows selected fields, not every column. `executed_trades.client_order_id` is unique and logically corresponds to the journal ID; the schema does not declare a foreign key between them.

### Useful read-only SQL

<details>
<summary><b>Inspect open positions and reconciliation flags</b></summary>

```sql
SELECT c.symbol, c.active, s.phase, s.shares AS bot_shares,
       s.account_shares AS exchange_shares,
       s.account_shares - s.shares AS difference,
       s.invested_money, s.current_price,
       s.pending_action, s.reconciliation_required, s.account_synced_at
FROM coin_state s
JOIN coins c ON c.id = s.coin_id
WHERE s.phase = 2 OR s.pending_action <> 0
   OR s.reconciliation_required OR s.account_shares <> 0
ORDER BY s.reconciliation_required DESC, c.id;
```

</details>

<details>
<summary><b>Inspect unresolved orders</b></summary>

```sql
SELECT client_order_id, symbol, side, status, exchange_status,
       created_at, updated_at, last_error
FROM order_journal
WHERE status IN ('PENDING', 'RECONCILE')
ORDER BY created_at;
```

</details>

<details>
<summary><b>Inspect cumulative realized P&L in Grafana</b></summary>

This version sums the actual released-cost-basis P&L stored by the execution engine, rather than assuming every SELL has an immediately preceding BUY. Older rows with `NULL` P&L are excluded and may require a separately verified historical backfill. BNB fees are not deducted here.

```sql
WITH profits AS (
    SELECT time, realized_pnl_before_third_asset_fees AS delta
    FROM executed_trades
    WHERE side = 'SELL'
      AND realized_pnl_before_third_asset_fees IS NOT NULL
      AND time <= $__timeTo()
), events AS (
    SELECT time, delta
    FROM profits
    WHERE $__timeFilter(time)
    UNION ALL
    SELECT $__timeFrom()::timestamptz, COALESCE(SUM(delta), 0)
    FROM profits
    WHERE time < $__timeFrom()
    UNION ALL
    SELECT $__timeTo()::timestamptz, 0::numeric
)
SELECT time,
       SUM(SUM(delta)) OVER (ORDER BY time)::double precision
           AS "Realized P&L before third-asset fees"
FROM events
GROUP BY time
ORDER BY time;
```

</details>

## Grafana observability

The project includes two dashboard exports: `Binance_Stats_Auto_Zoom.json` and `Binance_Stats_Last_N_Days.json`. They provide views for the selected time range and a configurable recent-day window. Import the JSON into a compatible Grafana instance, map the PostgreSQL data source and configure a read-only database role for dashboards.

| Monitoring area | Example panels |
| --- | --- |
| Portfolio | Portfolio Overview, Open Positions & Capital Exposure, Portfolio by Coin |
| Execution | Execution Health, Executed Orders & Commissions, Unresolved Orders |
| Safety | Account Balance Reconciliation, Database Integrity & Freshness, Account Sync Age |
| Regime | Current Market Regime Status, raw / smoothed regime, ADX and EMA evolution |
| Strategy | Current Configuration, Generated Strategy Parameters, Market Crash Consensus |
| Performance | Realized P&L, cumulative profit across coins, historical strategy evolution |
| Operations | Recent Bot Events, coin progress and market prices |

## Operational measurements

### Market-data health after the December 8 patch

The following data come from 30 consecutive health samples recorded between 14:40:21 and 14:54:51 UTC on December 8, 2026. Samples are spaced 30 seconds apart. A price is considered fresh when its last valid one-second VWAP observation is no more than 30 seconds old and is not in the future. This is an observed post-fix sample, not a synthetic benchmark.

| Metric | Observed value | Interpretation |
| --- | ---: | --- |
| Observation span | 14m 30s | 30 snapshots, not continuous measurement |
| Active asset freshness | **97.08%** (233/240) | Active coin observations with fresh prices |
| Whole-universe freshness | 77.36% (673/870) | All observed coin snapshots |
| All active prices fresh | 23/30 samples (76.67%) | Remaining 7 samples had 7/8 fresh |
| Minimum active freshness | 7/8 | No sample below 87.5% |
| Whole-universe freshness range | 17–29 of 29 | Average 22.43 fresh assets per sample |
| Maximum sampled queue size | 0 | All four queues at all 30 snapshots |
| Observed error messages | 0 | Within the supplied excerpt only |
| Open positions | 0 in all samples | Held-position valuation and exits not exercised |
| Server time offset | 31 ms | One reported sync during this window |

![Observed active and total price freshness](assets/observed-price-freshness.png)

[Download the underlying health observations (CSV)](assets/health-snapshots-2026-12-08.csv).

The upper series represents the eight active assets and the lower series represents the full 29-asset universe. The two series can overlap when both groups are fully fresh. Aggregate, update, execution and database queues were all empty at every recorded snapshot. That rules out a persistent visible backlog at the sampling times but does not prove that no intra-sample delay, dropped trade or brief outage occurred.

The inactive observer group had 440 fresh observations out of 630, or 69.84%. The difference between active and inactive pairs is consistent with differences in trading activity, but per-symbol trade timestamps and message-latency diagnostics are needed to distinguish illiquidity from transport or processing delay. Stale observers can still affect the market crash count even when they cannot open positions.

<details>
<summary>Raw freshness observations (UTC)</summary>

| Timestamp | All fresh / 29 | Active fresh / 8 | Open positions | Queue sizes (aggregate / update / execution / database) |
| --- | ---: | ---: | ---: | --- |
| 14:40:21 | 29 | 8 | 0 | 0 / 0 / 0 / 0 |
| 14:40:51 | 25 | 8 | 0 | 0 / 0 / 0 / 0 |
| 14:41:21 | 26 | 8 | 0 | 0 / 0 / 0 / 0 |
| 14:41:51 | 21 | 8 | 0 | 0 / 0 / 0 / 0 |
| 14:42:21 | 20 | 8 | 0 | 0 / 0 / 0 / 0 |
| 14:42:51 | 22 | 7 | 0 | 0 / 0 / 0 / 0 |
| 14:43:21 | 21 | 8 | 0 | 0 / 0 / 0 / 0 |
| 14:43:51 | 19 | 7 | 0 | 0 / 0 / 0 / 0 |
| 14:44:21 | 19 | 8 | 0 | 0 / 0 / 0 / 0 |
| 14:44:51 | 22 | 7 | 0 | 0 / 0 / 0 / 0 |
| 14:45:21 | 27 | 8 | 0 | 0 / 0 / 0 / 0 |
| 14:45:51 | 22 | 8 | 0 | 0 / 0 / 0 / 0 |
| 14:46:21 | 25 | 8 | 0 | 0 / 0 / 0 / 0 |
| 14:46:51 | 26 | 8 | 0 | 0 / 0 / 0 / 0 |
| 14:47:21 | 26 | 8 | 0 | 0 / 0 / 0 / 0 |
| 14:47:51 | 27 | 8 | 0 | 0 / 0 / 0 / 0 |
| 14:48:21 | 20 | 7 | 0 | 0 / 0 / 0 / 0 |
| 14:48:51 | 24 | 8 | 0 | 0 / 0 / 0 / 0 |
| 14:49:21 | 23 | 8 | 0 | 0 / 0 / 0 / 0 |
| 14:49:51 | 22 | 7 | 0 | 0 / 0 / 0 / 0 |
| 14:50:21 | 21 | 8 | 0 | 0 / 0 / 0 / 0 |
| 14:50:51 | 20 | 8 | 0 | 0 / 0 / 0 / 0 |
| 14:51:21 | 23 | 8 | 0 | 0 / 0 / 0 / 0 |
| 14:51:51 | 22 | 8 | 0 | 0 / 0 / 0 / 0 |
| 14:52:21 | 18 | 7 | 0 | 0 / 0 / 0 / 0 |
| 14:52:51 | 22 | 8 | 0 | 0 / 0 / 0 / 0 |
| 14:53:21 | 22 | 8 | 0 | 0 / 0 / 0 / 0 |
| 14:53:51 | 20 | 8 | 0 | 0 / 0 / 0 / 0 |
| 14:54:21 | 22 | 8 | 0 | 0 / 0 / 0 / 0 |
| 14:54:51 | 17 | 7 | 0 | 0 / 0 / 0 / 0 |

</details>

### What this sample establishes

The aggregation failure seen before the patch (`KeyError: 's'`) is absent from this excerpt. Active prices remained mostly fresh while the overall universe varied. The process also completed a scheduled server-time and strategy refresh at 14:50 UTC. The data support a limited claim of short-term operational recovery, not a claim about sustained uptime, exchange shutdown recovery, fill reliability, or profitability.

The original incident involved repeated `AggregateStream` exceptions at roughly ten-second intervals, including a recurring sequence after 13:33 UTC. An unexpected WebSocket payload was the suspected cause; the exact original payload was not logged. Event-type filtering and shutdown-event handling were added, along with queue and freshness monitoring. A separate valuation fallback remains an outstanding proposal.

### Monitoring the next stage

The important operational distinction is whether a stale coin is an inactive observer, an active entry candidate or a held position. `positions=0/0` means no positions exist; it should not be reported as 100% held-position freshness. Grafana's `updated_at` and account synchronization timestamps are also not the last-trade timestamp. Persisting per-symbol price ages would make the Grafana monitoring more informative than a current-state timestamp alone.

For a longer test, collect raw trade arrival age, queue residence time, per-symbol last-trade age, reconnect events and order outcomes. Assess the maximum as well as the average delay, particularly during an open position. No independent return series or multi-day uptime dataset was supplied for this document.

## Quick start

### Prerequisites

- Python 3.10+ as a practical baseline (use a version compatible with the selected NumPy/Numba packages).
- PostgreSQL with an initialized database and a dedicated role authorized to apply the supplied schema.
- Network access to Binance public and authenticated Spot endpoints, and historical archives.
- A Binance Spot API key for account synchronization, with trading disabled at the exchange where possible during tests. Never grant withdrawal permissions; restrict IP access where supported.
- Optional Grafana for monitoring; sufficient RAM and disk for historical search.

### 1. Prepare the environment

Run commands from the repository root. Clone or copy your own repository first; no public repository URL is assumed.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas numba pyarrow psutil requests websockets \
  asyncpg psycopg2-binary python-dotenv aiohttp tqdm matplotlib
```

On Windows PowerShell, activate using:

```powershell
.\.venv\Scripts\Activate.ps1
```

The package list is derived from source imports, not a verified lockfile. Pin and test compatible versions for reproducible deployment.

### 2. Configure secrets

Create a local `.env` file:

```dotenv
DATABASE_URL=postgresql://bot_user:CHANGE_ME@127.0.0.1:5432/binancebot
LIVE_API_KEY=YOUR_API_KEY
LIVE_SECRET_KEY=YOUR_API_SECRET
BOT_ENABLE_ORDERS=0
BOT_AUTO_RECOVER=0
```

> [!CAUTION]
> The reviewed `RealTimeStats.py` hardcodes `ENVIRONMENT = "LIVE"`. An order-disabled run still connects to the live account and database; it is **not** a paper-trading simulator or Spot Testnet session. Never enable orders simply to test connectivity. For Testnet, explicitly change and verify the environment, endpoints, credentials and database isolation in code.

Suggested `.gitignore` entries (adjust to keep any deliberately versioned research artifacts):

```gitignore
.env
.venv/
__pycache__/
*.py[cod]
**/HistoricalTrades/
**/AnalysisResults/
**/ValidationsResults/
**/TempFiles/
```

### 3. Initialize the database

Create the database/role through your PostgreSQL administration method and apply the schema. For example, with a connection URI in an environment variable:

```bash
psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -f TradingModule/Database/schema.sql
```

The live startup also applies the schema and seeds required initial rows where absent. Use a fresh database for tests; an order-disabled instance must not run concurrently against the same production state as another live bot.

### 4. Verify BNB is inactive

```bash
python - <<'PY'
import json
from pathlib import Path

cfg = json.loads(Path('TradingModule/Jobs/coins_regimes.json').read_text())
for name, data in cfg.items():
    assert data['coins']['BNBUSDC']['active'] is False, name
    print(name, 'BNB inactive', sum(c['active'] for c in data['coins'].values()))
PY
```

Expected counts: bearish 2, stagnant 8, bullish 10, overheated 5. Also compare IDs and active symbols to the table above. The configuration is loaded at process construction; restart to pick up JSON changes.

### 5. Launch in order-disabled verification mode

```bash
# Locate the actual live entry point if the checkout differs from the example:
find . -name RealTimeStats.py

# Use the actual path returned above:
BOT_ENABLE_ORDERS=0 BOT_AUTO_RECOVER=0 python TradingModule/RealTimeStats.py
```

Expected diagnostic output (timestamps omitted):

```text
[EXECUTION MODE] orders=False, recovery=False
DB connection ready
DB ready
Strategy and Regime ready
========== STARTUP DIAGNOSTICS ==========
Unresolved orders: 0
========================================
All initialziations done
Connecting to Binance WebSocket...
[WEBSOCKET CONNECTED]
[PRICE HEALTH] all=25/29, active=8/8, positions=0/0
[HEALTH] aggregate_queue=0, update_queue=0, execution_queue=0, database_queue=0
```

The default strategy state machine returns early when orders are disabled, so this is a connectivity and operational verification mode, not a complete simulation of live signals/fills. After checking configuration, balances, state, freshness and safety tests, enabling `BOT_ENABLE_ORDERS=1` is an explicit operator decision that permits real orders. Keep `BOT_AUTO_RECOVER=0` unless deliberately recovering a verified unresolved journal entry.

### 6. Run a small historical research example

Historical downloads and search do not need trading credentials. Choose completed dates with available archive data. The example uses a historical date explicitly so that it does not depend on today's archive availability. Start with a restricted region to avoid millions of combinations.

```python
# Save as a temporary script in the repository root; the main guard is
# important for multiprocessing, especially on Windows.
from DownloadModule.DownloadHistoricalTrades import download_days
from AnalysisModule.FullAnalysis import StartFullAnalysis

if __name__ == '__main__':
    # The current downloader includes both endpoints: 6 days for argument 5.
    download_days(5, latest_day='2026-10-04')

    small_region = [{
        'Region': 0,
        'SD_MIN': 2.0, 'SD_MAX': 3.0,
        'GD_MIN': 1.0, 'GD_MAX': 2.0,
        'GI_MIN': 1.0, 'GI_MAX': 2.0,
        'MIN_MC_MIN': 0, 'MIN_MC_MAX': 5,
        'MAX_MC_MIN': 10, 'MAX_MC_MAX': 15,
    }]

    StartFullAnalysis(
        windows=2,
        window_span=3,
        overlap=0,
        latest_window_end='2026-10-04',
        coarse_regions=small_region,
        regime='stagnant_regime',
        run_id='example_stagnant_small_v8',
    )
```

This is a usage example, not a profitable parameter set. Very short windows may produce no qualifying regions; in that case the pipeline stops rather than manufacturing a result. The fine phase can still be computationally expensive.

For an independent holdout replay, download a later nonoverlapping interval to the same module directory, then call `RunValidationSweep()` with that interval and the fine-region artifact, using the matching `STEP=0.05`, `MC_STEP=1`, `MODULE='DownloadModule'`, and regime. Select a holdout before looking at its results; do not use it to tune thresholds repeatedly.

### 7. Run scheduled jobs deliberately

```bash
python TradingModule/Jobs/RegimeDetector.py
python TradingModule/Jobs/RefreshParameters.py
```

The first writes a new regime observation; the second downloads recent data, searches/validates and can write a new strategy into the same database. Run these manually on a test database before scheduling them. In production, use a scheduler of your choice and avoid overlapping resource-intensive refresh jobs. The repository snapshot does not establish an installed scheduler, container configuration, or job cadence.

> `RefreshParameters.py` removes older data directories and intermediate validation summaries. Ensure its paths are isolated and preserve research evidence you need before running it.

## Configuration reference

| Setting | Default / reviewed value | Location |
| --- | --- | --- |
| `BOT_ENABLE_ORDERS` | `0` | Environment |
| `BOT_AUTO_RECOVER` | `0` | Environment |
| `DATABASE_URL` | Required | Environment |
| `LIVE_API_KEY` / `LIVE_SECRET_KEY` | Required for live account API | Environment |
| `ENVIRONMENT` | `LIVE` | `RealTimeStats.py` |
| `account_refresh_interval` | 30 seconds | `RealTimeStats.py` |
| `config_refresh_interval` | 600 seconds | `RealTimeStats.py` |
| `grace_period` | 2 seconds | `RealTimeStats.py` |
| Signal / open-position VWAP max age | 30 seconds | `IsSignalFresh()` / `MoneyRequest()` |
| `INITIAL_MONEY` | 500 per active asset | `HistoricalAnalysis.py` |
| `TRADING_FEE` | 0.00150 per side | `HistoricalAnalysis.py` |
| Regime allocations, active coins, ranking weights | Regime-specific | `coins_regimes.json` |

The fallback strategy in the reviewed live code is `SD=0.95`, `GD=5.00`, `GI=9.80`, `MIN_MC=2`, `MAX_MC=25`, `starting_money=500`. The bot prefers a stored configuration for the current regime, otherwise the most recent stored configuration, and uses the seed fallback if none exists. These defaults are code values, not recommended parameters or evidence of suitability.

## Operations & troubleshooting

### Health interpretation

| Log / symptom | Likely meaning | Operator action |
| --- | --- | --- |
| `[WEBSOCKET CONNECTED]` | A socket connection was established | Check actual price freshness; connection alone is insufficient |
| `[SERVER SHUTDOWN]` | Binance announces connection shutdown | Verify the inner receive loop exits and reconnect succeeds |
| `ERROR WITH LOOP AggregateStream: 's'` | A payload may lack the expected symbol key | Inspect payload type; validate `aggTrade` fields before queuing |
| `[ALLOCATION BLOCKED]` | An open-position price is unavailable or stale | Identify coin, trade age and queue backlog; keep safety guard |
| `[BALANCE MISMATCH]` | Exchange and tracked strategy balances differ | Inspect exchange Spot account, journal, fills and commissions |
| `[LOCAL EXECUTION HALT]` | Local preflight/quantity error | Stop order execution and reconstruct the discrepancy |
| `[SYNC SKIPPED] Execution halted` | Sync avoids writing possibly uncertain state | Investigate financial state before restarting |
| `Unresolved orders: > 0` | Startup integrity check found unresolved intents | Query original client order IDs; do not resubmit blindly |
| Growing queue lengths | Consumer slower than producer or loop failure | Disable execution; diagnose lag and missed data |

### December 8 WebSocket robustness update

The receive loop now distinguishes `aggTrade` events from non-trade events, handles a shutdown event by breaking the inner loop and reconnecting, and validates expected fields (`s`, `p`, `q`, `f`, `l`, `T`) and known symbols. The aggregation layer also checks input before indexing the symbol. This addresses the repeated missing-key errors observed in operation; the actual original offending payload was not captured.

The health monitor prints queue sizes and the count of prices no older than 30 seconds. Distinguish all monitored assets, currently active assets and open positions:

```python
now = time.time() + self.time_offset / 1000.0
ages = now - self.last_price_second
fresh = (ages >= 0) & (ages <= 30)
opened = self.phase == 2
print(
    f'[PRICE HEALTH] all={fresh.sum()}/{self.size}, '
    f'active={(fresh & self.active).sum()}/{self.active.sum()}, '
    f'positions={(fresh & opened).sum()}/{opened.sum()}'
)
```

Queue lengths of zero are encouraging snapshots, not proof of zero event loss or bounded latency. After a disconnect, review missed market moves before resuming execution; reconnecting does not reconstruct missing trade history automatically.

### Reconciliation runbook

1. Disable trading and stop concurrent bot instances. Back up relevant database rows.
2. Inspect `coin_state`, `order_journal` and `executed_trades`; compare with fresh Binance Spot account data, not a potentially cached UI.
3. Query the original exchange order by client order ID and verify terminal status, quantity, commissions and cost basis.
4. Use opt-in recovery only for eligible durable pending orders. For a local-only discrepancy, document the correction and verify ownership; do not zero a strategy position or clear flags simply to unblock startup.
5. Restart with orders disabled, confirm fresh balances and zero unresolved orders, and review state and logs before any live restart.

### Suggested operational checks

Use one live execution instance per database/account unless explicit multi-instance coordination has been implemented. Monitor account synchronization age, unresolved journal entries, queue growth, active/held price freshness and the fee reserve balance. Never put API secrets or private account screenshots in a public issue or README.

## Testing and validation checklist

This checklist describes recommended tests, not a claim that the complete suite already exists or passes.

| Area | Test case | Expected behavior |
| --- | --- | --- |
| Data | Weighted trades, no-trade second, timestamp units | Correct VWAP, no fabricated fresh observations |
| Search | Overlapping grid boxes, fixed run identity | No duplicate grid cells; known run outputs |
| Simulator | Hand-calculated drop/rebound/exit | Correct phase changes and modeled next-observation fills |
| Validation | Compare replay with search engine | Identical state/metrics within numerical tolerances |
| Market stream | Non-trade/malformed messages, shutdown event | No symbol-key crash; reconnect for shutdown |
| Execution | Stale signal, unavailable quantity, insufficient funds | No invalid market submission |
| Journal | Network timeout after submission / database failure | Preserve unresolved intent; do not duplicate orders |
| Recovery | Verified terminal order; duplicate apply | Safe recovery; trade applied once |
| Fees | Base, quote and BNB commission, multi-fill order | Correct shares/cost; record third-asset fees |
| Reconciliation | Position imbalance, dust, external reserves | Detect material discrepancies; preserve legitimate reserves |
| Capital allocation | Missing held-position price | Block new allocation until valid valuation |
| Monitoring | Queue backlog and price ages | Observable degradation, actionable logs |

## Limitations & roadmap

### Implemented / reported operational updates

- Daily aggregate-trade download and one-second VWAP research dataset.
- Multi-phase 5D parameter search, region density and chronological candidate replay.
- Regime detection, active-coin masks and periodic live configuration refresh.
- Persistent account/position state and durable order journal with opt-in recovery.
- Grafana dashboard exports for financial, strategy and operational monitoring.
- BNB excluded from active trading in all regimes (updated policy).
- WebSocket event filtering, shutdown handling and queue/price-health logging (December 8 operational update).

### Outstanding work

| Priority | Improvement | Why it matters |
| --- | --- | --- |
| High | Independent best-bid portfolio valuation fallback | Prevent a quiet held pair from blocking allocation, without fabricating fresh strategy prices |
| High | Historical valuation of third-asset commissions | Measure net P&L including BNB fees; keep fee reserve accounting distinct |
| High | Explicit unassigned-holdings reconciliation policy | Detect lost positions without treating legitimate reserves and dust as errors |
| High | Independent holdout / walk-forward testing and promotion gates | Reduce selection bias, especially in the rolling same-window refresh |
| High | Freshness-aware cross-asset crash consensus | Avoid making decisions using stale observer flags |
| Medium | Stream gap/backlog detection, bounded queues and replay policy | Improve resilience during outages and reconnects |
| Medium | USDC historical calibration and liquidity-aware simulation | Reduce research/live basis and execution differences |
| Medium | Reproducible dependency lock, run manifests with data/policy hashes | Make experiments and deployments auditable |
| Medium | Automated tests and isolated testnet deployment | Verify failure scenarios without real capital |
| Medium | Persist per-symbol price timestamps and historical telemetry | Improve operational diagnosis and Grafana visibility |

Additional limitations: the bot uses market orders and has no guarantee of fill price; exits are software-generated, not guaranteed exchange-native stop orders. A prolonged outage can miss exit signals. The current capital model, fees, timing, same-second event ordering and allocation rules differ between research and live trading; a simulator parity test verifies replay consistency, not live profitability. A regime switch can change thresholds while existing positions are held. No audited returns, uptime target, production security assessment or benchmark is claimed.

## References

- [Binance Spot API documentation](https://developers.binance.com/docs/binance-spot-api-docs/)
- [Binance public historical data](https://data.binance.vision/)
- [Numba documentation](https://numba.readthedocs.io/)
- [PostgreSQL documentation](https://www.postgresql.org/docs/)
- [Grafana documentation](https://grafana.com/docs/grafana/latest/)
- [Apache Parquet](https://parquet.apache.org/)

## Documentation scope

This README describes the supplied **December 4, 2026 research pipeline v8 source snapshot**, database schema and Grafana exports, plus the later December 6–8 configuration and runtime changes reported during debugging. The current deployed repository was not directly available for inspection. In particular, the updated BNB policy and WebSocket/health monitoring changes are based on the later reported changes and logs, while the independent valuation fallback and BNB fee conversion remain proposed improvements unless subsequently implemented. The exact repository root, dashboard paths, pinned requirements, deployment service and license were not supplied; confirm these before publishing. No repository URL, CI badge, measured strategy return or license has been invented.
