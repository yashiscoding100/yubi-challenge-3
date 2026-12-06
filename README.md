# Adversarial Market-Making Agent & LOB Tournament Arena

A deterministic, low-latency market-making engine, price-time priority Limit Order Book (LOB), and simultaneous head-to-head tournament arena designed to survive and outperform under adverse selection, informed sweeps, latency arbitrage, and flash-crash shocks.

## Architectural Execution Flow

```text
+-----------------------------------------------------------------------------+
|                        Causal Discrete Tick Loop (t)                        |
+-----------------------------------------------------------------------------+
  1. MarketFlowSimulator.step_tick(t)
       |- Advances Markov / scheduled regime & latent fundamental V_t
       |- Emits Poisson noise flow, passive retail, directional sweeps,
       |  and IOC informed latent-value snipers (zero future lookahead)
       v
  2. LimitOrderBook (Price-Time FIFO, Integer Ticks, Maker/Taker Fees, SMP)
       |- Executes exogenous orders against resting MM & background quotes
       |- Emits atomic Trade records and updates Cash / Inventory / Fee Vault
       v
  3. Strictly Causal MarketObservation(t)
       |- Public L1 state, mid, spread, signed tick volume, own fills only
       v
  4. Market-Making Agents (Simultaneous Head-to-Head Shared LOB)
       |- AdversarialMM (Avellaneda-Stoikov + OFI + VPIN + EWMA Jump + Markout)
       |- UnfilteredAS_MM (Classical Avellaneda-Stoikov baseline)
       |- InventorySkewMM (Linear inventory skew baseline)
       |- NaiveFixedSpreadMM (Symmetric fixed-spread baseline)
       v
  5. Hard Pre-Trade Guardrails & Seeded Fair Order Submission
       |- Enforces bid_ticks < ask_ticks, positive finite ticks, |q| <= Q_max
       |- Drawdown circuit breaker halts risk accumulation & unwinds inventory
+-----------------------------------------------------------------------------+
```

## Core Quantitative Design

- **Decoupled Harness Interface (`src/mm_engine/agent.py`):** `on_tick(order_book_state)` and `quote(order_book_state) -> (bid_price, bid_size, ask_price, ask_size)` accept either `MarketObservation` or generic dictionary/duck-typed order-book states with zero coupling to simulator internals.
- **Scale-Invariant Avellaneda-Stoikov Core:** Operates in dimensionless tick-lot space ($\sigma_{\text{ticks}}$, $q_{\text{lots}} = q / S_0$) to compute bounded reservation price and optimal spread with rolling effective horizon $\tau_t$ across arbitrary price levels, tick sizes, and venue volumes.
- **Causal Toxicity & Adverse-Selection Defense:**
  - **EWMA Volatility & Jump Detector:** Dual fast/slow EWMA variance monitors sudden structural shocks via $J_t = |\Delta s_t| / \sigma_{\text{slow}, t-1}$.
  - **Cont-Kukanov-Stoikov OFI + Signed Trade Flow:** Fuses L1 quote pressure and signed trade imbalance into a bounded directional toxicity signal $\tilde{I}_t \in [-1, 1]$.
  - **Adaptive Streaming VPIN (`_AdaptiveOnlineVPIN`):** Self-calibrates volume bucket sizing to live rolling venue volume, triggers asymmetric toxic-side spread widening and size fading above calm baselines, and pulls toxic quotes during severe storms.
  - **Realized Markout Sensor & Drawdown Circuit Breaker:** Tracks post-fill short-horizon markouts on the agent's own fills and activates risk-off inventory-unwinding mode if peak-to-trough drawdown breaches `max_drawdown_pct`.
- **Deterministic Price-Time LOB (`src/mm_engine/lob.py`):** Exact integer tick price indexing (`_BookSide`), FIFO `deque` queues per level, O(1) lazy cancellation with immediate level eviction, `post_only`, `ioc`, maker rebates/taker fees, and self-match prevention (SMP).

## Repository Structure

```text
yubi-challenge-3/
├── README.md                 # Architecture & single-command run guide
├── SUBMISSION.md             # Technical write-up and benchmark summary
├── Dockerfile                # Reproducible Python 3.11.9 container
├── Makefile                  # `make test`, `make run`, `make bench`, `make stress`
├── pyproject.toml            # Package & pytest configuration
├── requirements.txt          # Exact == pinned dependencies
├── data/
│   ├── scenarios.json        # Multi-regime tournament scenario configs
│   └── tournament_stress.json# Multi-seed out-of-sample stress suite config
├── src/
│   ├── cli.py                # Headless CLI & JSON/table reporter
│   └── mm_engine/
│       ├── types.py          # Slotted domain records & exact tick helpers
│       ├── lob.py            # Price-time FIFO Limit Order Book
│       ├── flows.py          # Causal dynamic flow & regime simulator
│       ├── agent.py          # AdversarialMM + 3 baseline agents
│       ├── metrics.py        # Sharpe, Sortino, MaxDD, Turnover, AS Loss Rate
│       ├── arena.py          # Single-agent & shared-LOB tournament arena
│       └── benchmarks.py     # Nanosecond latency & deterministic replay suite
└── tests/
    ├── test_lob.py           # LOB matching, FIFO, cancel, IOC, post-only, SMP
    ├── test_invariants.py    # INV-1 through INV-6 invariant verification
    ├── test_adversarial.py   # Toxicity skew, size fade, circuit breaker, flash crash
    └── test_cli_bench.py     # CLI end-to-end & sub-millisecond p99 assertion
```

## Quickstart (One-Command Run)

### Local Python 3.11

```bash
pip install -r requirements.txt
python -m pytest -v && python -m src.cli run-all
```

Or via `Makefile`:

```bash
make run
```

### Individual CLI Modes

```bash
python -m src.cli tournament --config data/scenarios.json
python -m src.cli stress --config data/tournament_stress.json
python -m src.cli bench --ticks 10000 --seed 42
```

### Docker (Reproducible Container)

```bash
docker build -t yubi-challenge-3 .
docker run --rm yubi-challenge-3
```
