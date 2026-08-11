
from __future__ import annotations

from dataclasses import dataclass
import random

from player_model import Player


@dataclass
class CpuPick:
    player: Player
    personality: str
    reason: str
    cpu_slot: int


class MockDraft:
    PERSONALITIES = {
        1: "ADP Follower",
        2: "RB Heavy",
        3: "WR Heavy",
        4: "Upside Hunter",
        5: "Balanced",
        6: "Value Hunter",
        7: "QB Early",
        8: "Safe Drafter",
        9: "Aggressive Reacher",
        10: "Balanced",
    }

    def __init__(self, teams: int = 10, seed: int | None = None) -> None:
        self.teams = teams
        self.random = random.Random(seed)

    def draft_slot_for_pick(self, current_pick: int) -> int:
        round_number = ((current_pick - 1) // self.teams) + 1
        pick_in_round = ((current_pick - 1) % self.teams) + 1

        if round_number % 2 == 1:
            return pick_in_round
        return self.teams - pick_in_round + 1

    def personality_for_slot(self, slot: int) -> str:
        return self.PERSONALITIES.get(slot, "Balanced")

    @staticmethod
    def roster_counts(roster: list[Player]) -> dict[str, int]:
        counts = {p: 0 for p in ["QB", "RB", "WR", "TE", "DST", "K"]}
        for player in roster:
            counts[player.position] = counts.get(player.position, 0) + 1
        return counts

    def roster_need_score(
        self,
        player: Player,
        roster: list[Player],
        round_number: int,
    ) -> tuple[float, list[str]]:
        counts = self.roster_counts(roster)
        score = 0.0
        reasons = []

        if player.position == "QB":
            if counts["QB"] == 0 and round_number >= 4:
                score += 8.0
                reasons.append("fills QB need")
            elif counts["QB"] >= 1:
                score -= 20.0

        elif player.position == "TE":
            if counts["TE"] == 0:
                score += 5.0
                reasons.append("fills TE need")
            elif counts["TE"] >= 1 and round_number <= 10:
                score -= 14.0

        elif player.position == "RB":
            if counts["RB"] < 2:
                score += 8.0
                reasons.append("fills RB starter")
            elif counts["RB"] >= 4 and round_number <= 8:
                score -= 10.0

        elif player.position == "WR":
            if counts["WR"] < 2:
                score += 8.0
                reasons.append("fills WR starter")
            elif counts["WR"] >= 5 and round_number <= 8:
                score -= 10.0

        elif player.position in {"DST", "K"}:
            if round_number <= 13:
                score -= 35.0
            elif counts[player.position] >= 1:
                score -= 25.0

        return score, reasons

    def make_cpu_pick(
        self,
        available: list[Player],
        current_pick: int,
        cpu_roster: list[Player],
    ) -> CpuPick:
        if not available:
            raise ValueError("No players available.")

        cpu_slot = self.draft_slot_for_pick(current_pick)
        personality = self.personality_for_slot(cpu_slot)
        round_number = ((current_pick - 1) // self.teams) + 1

        realistic = [player for player in available if player.market_adp is not None]
        pool = realistic[:45] if realistic else available[:45]

        scored: list[tuple[Player, float, list[str]]] = []

        for player in pool:
            adp = player.market_adp or 999.0
            adp_score = max(0.0, 110.0 - abs(adp - current_pick) * 5.5)
            rsi_score = player.rsi
            upside = player.upside_score
            safety = 100.0 - player.bust_risk_score

            if round_number <= 3:
                score = adp_score * 0.64 + rsi_score * 0.28
            elif round_number <= 8:
                score = adp_score * 0.48 + rsi_score * 0.34
            else:
                score = adp_score * 0.34 + rsi_score * 0.36

            reasons = []

            need_score, need_reasons = self.roster_need_score(
                player,
                cpu_roster,
                round_number,
            )
            score += need_score
            reasons.extend(need_reasons)

            if personality == "ADP Follower":
                score += adp_score * 0.18
                reasons.append("stays close to ADP")

            elif personality == "RB Heavy":
                if player.position == "RB":
                    score += 12
                    reasons.append("prioritizes RBs")

            elif personality == "WR Heavy":
                if player.position == "WR":
                    score += 12
                    reasons.append("prioritizes WRs")

            elif personality == "Upside Hunter":
                score += upside * 0.16
                reasons.append("chases upside")

            elif personality == "Value Hunter":
                score += max(-10, min(20, player.value_over_market)) * 1.2
                reasons.append("targets RSI value")

            elif personality == "QB Early":
                if player.position == "QB" and round_number <= 6:
                    if self.roster_counts(cpu_roster)["QB"] == 0:
                        score += 15
                        reasons.append("willing to draft QB early")
                    else:
                        score -= 20

            elif personality == "Safe Drafter":
                score += safety * 0.15
                reasons.append("prefers lower bust risk")

            elif personality == "Aggressive Reacher":
                score += upside * 0.10
                score += self.random.uniform(-8, 15)
                reasons.append("comfortable reaching")

            else:
                reasons.append("balanced ADP and RSI")

            randomness = (
                self.random.uniform(-3, 3)
                if round_number <= 3
                else self.random.uniform(-7, 7)
            )
            score += randomness

            if adp <= current_pick + 3:
                reasons.append("strong market value at this pick")
            if player.rsi >= 78:
                reasons.append("high RSI")
            if player.tier == 1:
                reasons.append(f"Tier 1 {player.position}")

            scored.append((player, score, reasons))

        scored.sort(key=lambda item: item[1], reverse=True)

        candidate_count = 2 if round_number <= 3 else 4
        candidates = scored[:candidate_count]
        weights = list(range(candidate_count, 0, -1))

        chosen_player, _, chosen_reasons = self.random.choices(
            candidates,
            weights=weights,
            k=1,
        )[0]

        return CpuPick(
            player=chosen_player,
            personality=personality,
            reason=", ".join(dict.fromkeys(chosen_reasons)),
            cpu_slot=cpu_slot,
        )
