# Problem 3 – Adversarial Market-Making Agent | Yash Saxena | VIT Bhopal University | 23BCE10699 | https://github.com/yashiscoding100/yubi-challenge-3 | HEAD (exact SHA provided in submission channel)

## 1. Problem Definition
Market makers earn the bid-ask spread by quoting two-sided liquidity, but face severe adverse selection when informed snipers, predatory directional sweepers, latency arbitrageurs, and flash crashes pick off stale quotes. We engineer a causal, deterministic, sub-millisecond market-making agent and a shared price-time Limit Order Book (LOB) tournament arena to defend spread capture and risk-adjusted PnL across hostile regimes.

## 2. Solution Approach with Use Case
`AdversarialMarketMaker` augments an Avellaneda-Stoikov core with online causal toxicity sensors inside `TournamentArena`, competing simultaneously against `NaiveFixedSpreadMM`, `InventorySkewMM`, and `UnfilteredAS_MM`.
- **Use Case:** Automated liquidity provision on electronic credit, FX, or crypto order books where institutional toxic sweeps arrive alongside benign retail flow.

## 3. User Interface Design
A headless CLI (`src/cli.py`) supports single-command execution (`python -m src.cli run-all`, `tournament`, `stress`, `bench`), printing ranked leaderboards (`NetPnL`, `Sharpe`, `Sortino`, `MaxDD`, `PnL/DD`, `Turn`, `Fill%`, `AS_Loss%`, `Max|q|`) and optional JSON export via `--json-out`.

## 4. System Architecture & Technical Approach
- **LOB Engine (`src/mm_engine/lob.py`):** Unified `_BookSide` stores exact integer tick keys (`+p` bids, `-p` asks) and FIFO `deque` queues per level, providing $O(1)$ lazy cancellation, immediate empty-level eviction, `post_only`, `ioc`, maker/taker fee settlement, and self-match prevention (SMP).
- **Avellaneda-Stoikov Core (`src/mm_engine/agent.py`):** Evaluates reservation price $r_t = s_t - q_t \gamma_{\text{eff}} \sigma_t^2 \tau_t$ and optimal spread $\delta_t^{\text{AS}} = \gamma_{\text{eff}}\sigma_t^2\tau_t + \frac{2}{\gamma_{\text{eff}}}\ln(1+\frac{\gamma_{\text{eff}}}{\kappa})$ via dual EWMA variance ($\lambda_f=0.72, \lambda_s=0.95$) and jump ratio $J_t = |\Delta s_t|/\sigma_{\text{slow},t-1}$.
- **Causal Toxicity Defense:**
  - **OFI:** Blends L1 quote-imbalance updates with signed trade volume into $\tilde{I}_t \in [-1,1]$, skewing $r_t$ away from informed pressure.
  - **Streaming VPIN:** Rolling volume-bucket imbalance scales $\gamma_{\text{eff}}$, widens only the toxic side when $\text{VPIN} > 0.32$, fades size, and pulls toxic quotes during extreme storms ($\text{VPIN}>0.60$).
  - **Markout Sensor:** Tracks 4-tick post-fill markouts on own trades to detect latency pick-offs.
- **Flow Simulator (`src/mm_engine/flows.py`):** Markov and scheduled regimes (`CALM`, `TRENDING`, `TOXIC_SWEEP`, `LATENCY_ARB`, `FLASH_CRASH`) emit Poisson retail flow, directional sweeps, and IOC latent-value snipers.

## 5. Invariants, Concurrency & Edge Conditions
Automated `pytest` suites (`tests/test_invariants.py`) prove:
1. **INV-1 Accounting Conservation:** `Cash + Inventory * Mid == Equity`, trade-ledger parity, zero double-fills, and closed-system conservation ($\Delta\text{Cash} + \text{Fees} = 0$, $\sum q = 0$).
2. **INV-2 Valid Quotes:** Finite positive ticks with `bid_ticks < ask_ticks`, including 1-tick spreads and near-zero floors.
3. **INV-3 Risk Bounds:** Pre-trade headroom clamping enforces $|q_t| \le Q_{\max}$ under 100% one-sided sweep storms; drawdown circuit breaker halts risk accumulation at `max_drawdown_pct`.
4. **INV-4 Zero Lookahead:** Decisions for $t \le 90$ remain bit-for-bit identical under mutations at $t > 90$.
5. **INV-5 Deterministic Replay:** Fixed seeds yield identical trades and rankings; per-tick agent submission order is deterministically shuffled to remove FIFO priority bias.
6. **INV-6 Adversarial Outperformance:** Out-of-sample superiority over all baselines.

## 6. Empirical Benchmarks & Performance Metrics
Observed on Python 3.11.9 (`python -m src.cli run-all`, `Q_max=50`):
- **Out-of-Sample Stress Suite (16 runs x 1,500 ticks):**
  - `AdversarialMM`: NetPnL **+72.35**, Sharpe **11.85**, Sortino **20.21**, MaxDD **3.80**, PnL/DD **23.27**, AS Loss **40.38%**.
  - `UnfilteredAS_MM`: NetPnL **-116.95**, Sharpe **-7.22**, MaxDD **129.40**, AS Loss **51.74%**.
  - `NaiveFixedSpreadMM`: NetPnL **-543.74**, Sharpe **-8.17**, MaxDD **566.97**, AS Loss **57.88%**.
  - `InventorySkewMM`: NetPnL **-463.21**, Sharpe **-9.92**, MaxDD **468.64**, AS Loss **56.58%**.
- **Scenario Leaderboards:** Rank #1 in all 5 regimes—`calm_mean_reverting` (+73.57, Sharpe 14.19), `toxic_sweep_storm` (+91.83, Sharpe 17.24), `latency_arbitrage_arena` (+54.28, Sharpe 9.24), `flash_crash_shock` (+108.97, Sharpe 15.08), `mixed_adversarial_tournament` (+93.41, Sharpe 12.69).
- **Latency & Throughput (10k ticks):** Agent `on_tick` **p50 = 13.00 us**, **p95 = 25.10 us**, **p99 = 45.10 us**, **65,397 ticks/s**; 4-agent tournament **2,892 ticks/s**; replay **PASS**.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Offs:** Pulling toxic quotes trades lower stress fill rate (30.05% vs 35.93% for `UnfilteredAS_MM`) for drastic drawdown reduction. Pure-Python scalar math achieves ~15 us/tick without compiled dependencies.
- **10x Bottleneck & Remediation:** At 10x scale (multi-symbol books or 100k+ orders/tick), `bisect.insort` array shifts ($O(P)$) and Python loop dispatch cap tournament throughput (~2.9k ticks/s). Remediation: move the LOB matching core to Cython or Rust (`PyO3`) with a bitmask price tree while keeping the Python agent interface intact.

## 8. AI Assistance Audit Log
An LLM coding assistant helped scaffold test fixtures and check boundary cases. Two real defects were caught during testing:
1. **Persistent Sniper Orders (`flows.py`):** Informed snipers initially submitted resting limit orders instead of IOC (`ioc=True`), leaving unfilled caps on the book as synthetic makers. Adding `ioc` expiration fixed flow fidelity.
2. **Un-gated Calm Toxicity Penalty (`agent.py`):** Scaling `tox_spread_beta` on raw VPIN penalized calm spreads (Rank #4, Fill% 9.63%). Gating penalties on excess VPIN ($\text{VPIN} - 0.32$) restored Rank #1 calm PnL (+73.57) while preserving storm protection.
