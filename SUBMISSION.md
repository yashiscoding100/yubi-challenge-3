# Problem 3 – Adversarial Market-Making Agent | Yash Saxena | VIT Bhopal University | 23BCE10699 | https://github.com/yashiscoding100/yubi-challenge-3 | HEAD

## 1. Problem Definition
Market makers capture the bid-ask spread by quoting two-sided liquidity, but face severe adverse selection and the "winner's curse" when informed snipers, directional sweepers, latency arbitrageurs, and flash crashes sweep stale quotes while tight rivals compete on calm ticks. We engineer a decoupled, causal, sub-millisecond agent and shared price-time Limit Order Book (LOB) tournament arena to preserve risk-adjusted PnL across unseen regimes.

## 2. Solution Approach with Use Case
`AdversarialMarketMaker` pairs a dimensionless Avellaneda-Stoikov core with online adaptive toxicity sensors inside `TournamentArena`, competing against `NaiveFixedSpreadMM`, `InventorySkewMM`, and `UnfilteredAS_MM`.
- **Use Case:** Automated liquidity provision on electronic credit, FX, or equity/crypto books where institutional sweeps coexist with retail Poisson flow and tight rival market makers.

## 3. User Interface Design
A headless CLI (`src/cli.py`) provides single-command execution (`python -m src.cli run-all`, `tournament`, `stress`, `bench`), printing ranked leaderboards (`NetPnL`, `Sharpe`, `Sortino`, `MaxDD`, `PnL/DD`, `Turn`, `Fill%`, `AS_Loss%`, `Max|q|`) and optional JSON export via `--json-out`.

## 4. System Architecture & Technical Approach
- **Decoupled Harness Interface (`src/mm_engine/agent.py`):** `on_tick(order_book_state)` and `quote(order_book_state) -> (bid_price, bid_size, ask_price, ask_size)` accept internal observations or external dicts (`coerce_observation`) with zero simulator dependencies.
- **LOB Engine (`src/mm_engine/lob.py`):** Unified `_BookSide` maintains integer tick keys and FIFO `deque` queues, supporting $O(1)$ lazy cancellation, level eviction, `post_only`, `ioc`, fee/rebate settlement, and self-match prevention.
- **Scale-Invariant Avellaneda-Stoikov Core:** Operates in dimensionless tick-lot space ($\sigma_{\text{ticks}}$, $q_{\text{lots}} = q / S_0$) with bounded reservation skew, dual EWMA variance ($\lambda_f=0.72, \lambda_s=0.95$), and jump ratio $J_t$.
- **Adaptive Toxicity Defense:** Blends L1 OFI with signed volume into $\tilde{I}_t \in [-1,1]$, sizes VPIN volume buckets dynamically from live tick volume (`_AdaptiveOnlineVPIN`), widens only the toxic side above $\text{VPIN} = 0.32$, fades/pulls toxic quotes, and tracks 4-tick own-fill markouts.
- **Flow Simulator (`src/mm_engine/flows.py`):** Markov/scheduled regimes (`CALM`, `TRENDING`, `TOXIC_SWEEP`, `LATENCY_ARB`, `FLASH_CRASH`) emit Poisson noise, passive retail, directional sweeps, and IOC snipers.

## 5. Invariants, Concurrency & Edge Conditions
`pytest` suites (`tests/test_invariants.py`, `tests/test_adversarial.py`) verify:
1. **INV-1 Accounting Conservation:** `Cash + Inventory * Mid == Equity`, trade-ledger parity, zero double-fills, and closed-system conservation ($\Delta\text{Cash} + \text{Fees} = 0$, $\sum q = 0$).
2. **INV-2 Valid Quotes:** Finite positive ticks with `bid_ticks < ask_ticks`, including 1-tick spreads and low-price floors.
3. **INV-3 Risk Bounds:** Pre-trade headroom clamping enforces $|q_t| \le Q_{\max}$ under 100% one-sided sweep storms; drawdown circuit breaker halts risk accumulation at `max_drawdown_pct`.
4. **INV-4 Zero Lookahead:** Decisions for $t \le 90$ remain invariant to mutations at $t > 90$.
5. **INV-5 Deterministic Replay:** Fixed seeds yield identical rankings; per-tick submission order is shuffled deterministically to eliminate FIFO bias.
6. **INV-6 Outperformance & Scale Invariance:** Beats baselines and a 1-tick tight rival (`Winner's Curse`), and adapts to 10x price/volume scaling.

## 6. Empirical Benchmarks & Performance Metrics
Observed on Python 3.11.9 (`python -m src.cli run-all`, `Q_max=50`, `20/20` tests passing):
- **Out-of-Sample Stress Suite (16 runs x 1,500 ticks):**
  - `AdversarialMM`: NetPnL **+70.08**, Sharpe **12.05**, Sortino **23.95**, MaxDD **2.98**, PnL/DD **23.99**, AS Loss **37.25%**.
  - `UnfilteredAS_MM`: NetPnL **-63.19**, Sharpe **-5.04**, MaxDD **75.35**, AS Loss **50.46%**.
  - `NaiveFixedSpreadMM`: NetPnL **-539.78**, Sharpe **-7.91**, MaxDD **565.35**, AS Loss **55.50%**.
  - `InventorySkewMM`: NetPnL **-438.88**, Sharpe **-9.07**, MaxDD **446.76**, AS Loss **54.41%**.
- **Scenario Leaderboards:** Rank #1 across all 5 regimes—`calm_mean_reverting` (+74.05, Sharpe 16.70), `toxic_sweep_storm` (+88.02, Sharpe 15.56), `latency_arbitrage_arena` (+45.53, Sharpe 8.32), `flash_crash_shock` (+90.39, Sharpe 15.52), `mixed_adversarial_tournament` (+91.41, Sharpe 13.57).
- **Latency & Throughput (10k ticks):** Agent `on_tick` **p50 = 15.50 us**, **p95 = 21.60 us**, **p99 = 42.40 us**, **56,705 ticks/s**; 4-agent tournament **2,970 ticks/s**; replay **PASS**.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Offs:** Pulling toxic quotes trades lower stress fill rate (20.87% vs 30.34% for `UnfilteredAS_MM`) for a 25x MaxDD reduction. Pure-Python scalar math achieves ~17 us/tick without compiled extensions.
- **10x Bottleneck & Remediation:** At 10x scale (multi-symbol books or 100k+ orders/tick), `bisect.insort` shifts ($O(P)$) and Python tick dispatch limit tournament throughput (~3k ticks/s). Remediation: port the LOB matching core to Cython or Rust (`PyO3`) with a bitmask price tree while preserving the Python agent API.

## 8. AI Assistance Audit Log
An LLM coding assistant helped scaffold test fixtures and check edge cases. Stress testing caught two real flaws that were fixed:
1. **Unbounded Quadratic $\sigma^2$ Skew & Scale Drift (`agent.py`):** Under empty-bid storms and 10x tick scaling (`$1000`, `tick=0.10`), un-normalized `q * gamma * sigma^2` exploded quadratically (`OverflowError` in variance stats and flash-crash loss). Reformulating AS in dimensionless tick-lot space with capped variance shocks and bounded skew eliminated divergence and cut stress MaxDD to 2.98.
2. **Persistent Sniper Caps (`flows.py`):** Informed snipers initially submitted resting limit orders instead of IOC (`ioc=True`), acting as unintended makers; enforcing `ioc=True` fixed execution semantics.
