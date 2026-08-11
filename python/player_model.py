
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import math


@dataclass(frozen=True)
class Player:
    player_id: int
    name: str
    team: str
    position: str
    rsi: float
    market_rank: float
    market_adp: float | None
    value_over_market: float
    upside_score: float = 50.0
    bust_risk_score: float = 50.0
    schedule_score: float = 50.0
    tier: int = 0
    position_rank: int = 0

    @classmethod
    def from_row(cls, row: Any) -> "Player":
        def number(value: Any, default: float = 0.0) -> float:
            try:
                parsed = float(value)
                return default if math.isnan(parsed) else parsed
            except (TypeError, ValueError):
                return default

        raw_adp = number(row.get("market_adp"), float("nan"))
        adp = None if math.isnan(raw_adp) else raw_adp

        return cls(
            player_id=int(number(row.get("player_id"))),
            name=str(row.get("player_name", "")).strip(),
            team=str(row.get("team", "")).strip(),
            position=str(row.get("position", "")).strip().upper(),
            rsi=number(row.get("rsi")),
            market_rank=number(row.get("market_rank")),
            market_adp=adp,
            value_over_market=number(row.get("value_over_market")),
            upside_score=number(row.get("upside_score"), 50.0),
            bust_risk_score=number(row.get("bust_risk_score"), 50.0),
            schedule_score=number(row.get("schedule_score"), 50.0),
            tier=int(number(row.get("position_tier"), 0)),
            position_rank=int(number(row.get("position_rank"), 0)),
        )
