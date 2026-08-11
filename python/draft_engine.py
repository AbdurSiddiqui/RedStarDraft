
from __future__ import annotations

from dataclasses import dataclass
import math

from player_model import Player


@dataclass
class Recommendation:
    player: Player
    score: float
    action: str
    confidence: int
    chance_available_next_pick: int
    reasons: list[str]


class DraftEngine:
    def __init__(self, teams: int = 10) -> None:
        self.teams = teams

    def next_user_pick(self, current_pick: int, draft_slot: int) -> int:
        picks = []
        for round_number in range(1, 21):
            if round_number % 2 == 1:
                pick = (round_number - 1) * self.teams + draft_slot
            else:
                pick = round_number * self.teams - draft_slot + 1
            picks.append(pick)

        future = [pick for pick in picks if pick > current_pick]
        return min(future) if future else current_pick + self.teams

    @staticmethod
    def chance_available(adp: float | None, target_pick: int) -> float:
        if adp is None:
            return 0.97
        return max(
            0.01,
            min(0.99, 1 / (1 + math.exp((target_pick - adp) / 8.0)))
        )

    @staticmethod
    def roster_counts(roster: list[Player]) -> dict[str, int]:
        counts = {p: 0 for p in ["QB", "RB", "WR", "TE", "DST", "K"]}
        for player in roster:
            counts[player.position] = counts.get(player.position, 0) + 1
        return counts

    def roster_adjustment(
        self,
        player: Player,
        roster: list[Player],
        current_pick: int
    ) -> float:
        counts = self.roster_counts(roster)
        round_number = ((current_pick - 1) // self.teams) + 1
        score = 0.0

        starter_needs = {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "DST": 1, "K": 1}
        if counts.get(player.position, 0) < starter_needs.get(player.position, 0):
            score += 6.0

        if player.position in {"RB", "WR", "TE"}:
            flex_total = sum(counts.get(pos, 0) for pos in {"RB", "WR", "TE"})
            if flex_total < 5:
                score += 3.0

        if player.position == "QB":
            if round_number <= 5:
                score -= 10.0
            elif counts.get("QB", 0) >= 1:
                score -= 8.0

        if player.position == "TE" and counts.get("TE", 0) >= 1 and round_number <= 10:
            score -= 7.0

        if player.position in {"DST", "K"} and round_number <= 13:
            score -= 30.0

        return score

    def recommend(
        self,
        available: list[Player],
        roster: list[Player],
        current_pick: int,
        draft_slot: int,
        limit: int = 5,
    ) -> list[Recommendation]:
        next_pick = self.next_user_pick(current_pick, draft_slot)

        tier_counts: dict[tuple[str, int], int] = {}
        for player in available:
            key = (player.position, player.tier)
            tier_counts[key] = tier_counts.get(key, 0) + 1

        sorted_by_position: dict[str, list[Player]] = {}
        for player in available:
            sorted_by_position.setdefault(player.position, []).append(player)
        for position in sorted_by_position:
            sorted_by_position[position].sort(key=lambda p: p.rsi, reverse=True)

        recommendations = []

        for player in available:
            chance = self.chance_available(player.market_adp, next_pick)
            roster_bonus = self.roster_adjustment(player, roster, current_pick)

            same_position = sorted_by_position[player.position]
            index = same_position.index(player)
            next_same = same_position[index + 1] if index + 1 < len(same_position) else None
            positional_drop = player.rsi - next_same.rsi if next_same else 0.0

            remaining_in_tier = tier_counts.get((player.position, player.tier), 1)
            tier_pressure = 0.0
            reasons = []

            if remaining_in_tier == 1:
                tier_pressure += 5.0
                reasons.append(f"last {player.position} in Tier {player.tier}")
            elif remaining_in_tier <= 2:
                tier_pressure += 2.0
                reasons.append(f"only {remaining_in_tier} {player.position}s left in tier")

            if positional_drop >= 2.5:
                tier_pressure += 4.0
                reasons.append(f"{positional_drop:.1f}-point positional drop")

            urgency = (1 - chance) * 38.0
            missing_adp_penalty = -35.0 if player.market_adp is None else 0.0

            score = (
                player.rsi * 0.55
                + urgency
                + roster_bonus
                + tier_pressure
                + missing_adp_penalty
            )

            if chance <= 0.30:
                action = "DRAFT NOW"
                reasons.append("unlikely to reach next pick")
            elif chance >= 0.72:
                action = "WAIT"
                reasons.append("likely available later")
            else:
                action = "CONSIDER"

            if roster_bonus >= 6:
                reasons.append("fills roster need")

            recommendations.append(
                Recommendation(
                    player=player,
                    score=round(score, 2),
                    action=action,
                    confidence=0,
                    chance_available_next_pick=round(chance * 100),
                    reasons=reasons or ["best blend of RSI and timing"],
                )
            )

        recommendations.sort(key=lambda rec: rec.score, reverse=True)

        if recommendations:
            top_score = recommendations[0].score
            for rec in recommendations:
                rec.confidence = max(
                    50,
                    min(97, round(65 + (rec.score - (top_score - 15)) * 2))
                )

        return recommendations[:limit]
