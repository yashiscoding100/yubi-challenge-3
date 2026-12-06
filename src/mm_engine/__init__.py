"""Core quantitative market-making engine, limit order book, and evaluation arena."""

from .agent import (
    AdversarialMarketMaker,
    AgentConfig,
    BaseMarketMaker,
    InventorySkewMM,
    NaiveFixedSpreadMM,
    UnfilteredAvellanedaStoikovMM,
    coerce_observation,
)
from .arena import ArenaConfig, SimulationResult, TournamentArena, TournamentResult
from .benchmarks import BenchmarkReport, run_benchmarks
from .flows import FlowConfig, MarketFlowSimulator
from .lob import LimitOrderBook
from .metrics import AgentMetrics, compute_agent_metrics
from .types import (
    AccountState,
    MarketObservation,
    Order,
    OrderType,
    QuoteDecision,
    Regime,
    Side,
    Trade,
)

__all__ = [
    "AccountState",
    "AdversarialMarketMaker",
    "AgentConfig",
    "AgentMetrics",
    "ArenaConfig",
    "BaseMarketMaker",
    "BenchmarkReport",
    "FlowConfig",
    "InventorySkewMM",
    "LimitOrderBook",
    "MarketFlowSimulator",
    "MarketObservation",
    "NaiveFixedSpreadMM",
    "Order",
    "OrderType",
    "QuoteDecision",
    "Regime",
    "Side",
    "SimulationResult",
    "TournamentArena",
    "TournamentResult",
    "Trade",
    "UnfilteredAvellanedaStoikovMM",
    "coerce_observation",
    "compute_agent_metrics",
    "run_benchmarks",
]
