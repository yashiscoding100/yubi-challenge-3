"""Shared pytest fixtures for market-making unit, invariant, and stress tests."""

from __future__ import annotations

import pytest

from src.mm_engine.agent import AdversarialMarketMaker, AgentConfig
from src.mm_engine.arena import ArenaConfig, TournamentArena
from src.mm_engine.flows import FlowConfig


@pytest.fixture()
def arena() -> TournamentArena:
    return TournamentArena(ArenaConfig(record_history=True))


@pytest.fixture()
def default_agent() -> AdversarialMarketMaker:
    return AdversarialMarketMaker(AgentConfig(name="AdversarialMM"))


@pytest.fixture()
def toxic_flow_config() -> FlowConfig:
    return FlowConfig(
        name="toxic_fixture",
        seed=77,
        total_ticks=1000,
        regime_schedule=[
            (0.0, "CALM"),
            (0.20, "TOXIC_SWEEP"),
            (0.50, "LATENCY_ARB"),
            (0.75, "FLASH_CRASH"),
            (0.90, "CALM"),
        ],
    )
