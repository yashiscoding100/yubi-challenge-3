"""Quantitative performance, risk, and adverse-selection metrics for market makers."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .types import AccountState, Side, Trade


@dataclass(slots=True, frozen=True)
class AgentMetrics:
    """Comprehensive evaluation metrics for one market-making participant."""

    agent_name: str
    initial_cash: float
    final_cash: float
    final_inventory: int
    final_equity: float
    net_pnl: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    max_drawdown_pct: float
    pnl_to_max_dd: float
    inventory_turnover: float
    total_filled_qty: int
    total_quoted_qty: int
    fill_rate: float
    num_fills: int
    adverse_selection_loss_rate: float
    mean_markout_bps: float
    net_fees_paid: float
    max_abs_inventory_seen: int
    circuit_breaker_ticks: int

    def to_dict(self) -> dict[str, float | int | str]:
        return asdict(self)


def compute_agent_metrics(
    *,
    agent_name: str,
    account: AccountState,
    equity_curve: list[float],
    mid_series: list[float],
    agent_trades: list[Trade],
    total_quoted_qty: int,
    max_inventory: int,
    max_abs_inventory_seen: int,
    circuit_breaker_ticks: int,
    markout_horizon: int = 5,
) -> AgentMetrics:
    """Compute PnL, risk-adjusted ratios, turnover, fill rate, and markout adverse selection."""
    initial_cash = account.initial_cash
    final_mid = mid_series[-1] if mid_series else 100.0
    final_equity = account.equity(final_mid)
    net_pnl = final_equity - initial_cash

    n = len(equity_curve)
    if n >= 2:
        diffs = [equity_curve[i] - equity_curve[i - 1] for i in range(1, n)]
        m = len(diffs)
        mean_d = sum(diffs) / m
        var_d = sum((d - mean_d) ** 2 for d in diffs) / max(1, m - 1)
        std_d = math.sqrt(var_d)
        sharpe = (mean_d / std_d) * math.sqrt(m) if std_d > 1e-12 else 0.0

        downside_sq = sum(min(0.0, d) ** 2 for d in diffs) / m
        downside_std = math.sqrt(downside_sq)
        if downside_std > 1e-12:
            sortino = (mean_d / downside_std) * math.sqrt(m)
        elif mean_d > 0.0:
            sortino = min(99.0, sharpe * 1.5) if sharpe > 0.0 else 0.0
        else:
            sortino = 0.0
    else:
        sharpe = 0.0
        sortino = 0.0

    peak = initial_cash
    max_dd = 0.0
    max_dd_pct = 0.0
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        dd = peak - eq
        if dd > max_dd:
            max_dd = dd
            dd_pct = dd / max(abs(peak), 1.0)
            if dd_pct > max_dd_pct:
                max_dd_pct = dd_pct

    pnl_to_max_dd = net_pnl / max(max_dd, 1.0)

    total_filled_qty = account.total_bought_qty + account.total_sold_qty
    inventory_turnover = total_filled_qty / max(1.0, float(max_inventory))
    fill_rate = min(1.0, total_filled_qty / max(1, total_quoted_qty)) if total_quoted_qty > 0 else 0.0

    # Post-hoc markout adverse selection analysis (never visible during online trading).
    adverse_qty = 0
    total_eval_qty = 0
    weighted_markout_bps = 0.0
    max_idx = len(mid_series) - 1
    for tr in agent_trades:
        if tr.maker_id == agent_name:
            side_sign = 1 if tr.aggressor_side is Side.SELL else -1
        elif tr.taker_id == agent_name:
            side_sign = 1 if tr.aggressor_side is Side.BUY else -1
        else:
            continue
        eval_tick = min(max_idx, tr.tick + markout_horizon)
        future_mid = mid_series[eval_tick] if max_idx >= 0 else tr.price
        markout_per_share = side_sign * (future_mid - tr.price)
        if markout_per_share < -1e-9:
            adverse_qty += tr.qty
        total_eval_qty += tr.qty
        weighted_markout_bps += (markout_per_share / max(tr.price, 1e-6)) * 10_000.0 * tr.qty

    as_loss_rate = (adverse_qty / total_eval_qty) if total_eval_qty > 0 else 0.0
    mean_markout_bps = (weighted_markout_bps / total_eval_qty) if total_eval_qty > 0 else 0.0

    return AgentMetrics(
        agent_name=agent_name,
        initial_cash=round(initial_cash, 6),
        final_cash=round(account.cash, 6),
        final_inventory=account.inventory,
        final_equity=round(final_equity, 6),
        net_pnl=round(net_pnl, 4),
        sharpe_ratio=round(sharpe, 4),
        sortino_ratio=round(sortino, 4),
        max_drawdown=round(max_dd, 4),
        max_drawdown_pct=round(max_dd_pct * 100.0, 4),
        pnl_to_max_dd=round(pnl_to_max_dd, 4),
        inventory_turnover=round(inventory_turnover, 3),
        total_filled_qty=total_filled_qty,
        total_quoted_qty=total_quoted_qty,
        fill_rate=round(fill_rate, 4),
        num_fills=account.num_fills,
        adverse_selection_loss_rate=round(as_loss_rate, 4),
        mean_markout_bps=round(mean_markout_bps, 4),
        net_fees_paid=round(account.cumulative_fees, 4),
        max_abs_inventory_seen=max_abs_inventory_seen,
        circuit_breaker_ticks=circuit_breaker_ticks,
    )


def format_leaderboard_table(metrics_list: list[AgentMetrics]) -> str:
    """Format ranked leaderboard metrics as a clean monospaced ASCII table."""
    ranked = sorted(metrics_list, key=lambda m: (m.sharpe_ratio, m.net_pnl), reverse=True)
    header = (
        f"{'Rank':<4} {'Agent':<24} {'NetPnL':>9} {'Sharpe':>7} {'Sortino':>8} "
        f"{'MaxDD':>8} {'PnL/DD':>7} {'Turn':>6} {'Fill%':>7} {'AS_Loss%':>9} {'Max|q|':>6}"
    )
    sep = "-" * len(header)
    lines = [sep, header, sep]
    for rank, m in enumerate(ranked, start=1):
        lines.append(
            f"{rank:<4} {m.agent_name:<24} {m.net_pnl:>9.2f} {m.sharpe_ratio:>7.2f} "
            f"{m.sortino_ratio:>8.2f} {m.max_drawdown:>8.2f} {m.pnl_to_max_dd:>7.2f} "
            f"{m.inventory_turnover:>6.1f} {m.fill_rate * 100.0:>6.2f}% "
            f"{m.adverse_selection_loss_rate * 100.0:>8.2f}% {m.max_abs_inventory_seen:>6}"
        )
    lines.append(sep)
    return "\n".join(lines)
