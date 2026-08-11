
from __future__ import annotations

from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
INPUT = BASE / "outputs" / "redstar_rankings.csv"
OUTPUT = BASE / "outputs" / "redstar_rankings_v2.csv"

# Early tiers are intentionally smaller and later tiers broader.
TIER_SIZES = {
    "RB": [2, 4, 6, 8, 12],
    "WR": [4, 6, 8, 10, 14],
    "TE": [3, 4, 6, 8, 10],
    "QB": [3, 5, 7, 10, 12],
    "DST": [5, 7, 10],
    "K": [5, 7, 10],
}


def assign_tiers(group: pd.DataFrame) -> pd.DataFrame:
    group = group.sort_values(
        ["rsi", "market_adp"],
        ascending=[False, True],
        na_position="last"
    ).copy()

    position = str(group.iloc[0]["position"])
    tier_sizes = TIER_SIZES.get(position, [4, 6, 8, 10])

    tiers = []
    index = 0
    tier = 1

    for size in tier_sizes:
        for _ in range(size):
            if index >= len(group):
                break
            tiers.append(tier)
            index += 1
        tier += 1
        if index >= len(group):
            break

    while index < len(group):
        tiers.append(tier)
        index += 1

    group["position_tier"] = tiers
    group["position_rank"] = range(1, len(group) + 1)
    return group


def main() -> None:
    if not INPUT.exists():
        raise FileNotFoundError(
            f"Missing {INPUT}\nRun calculate_rsi.py first."
        )

    df = pd.read_csv(INPUT)
    required = {
        "player_id", "player_name", "position",
        "rsi", "market_rank", "market_adp"
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    groups = [
        assign_tiers(group)
        for _, group in df.groupby("position", sort=False)
    ]
    result = pd.concat(groups, ignore_index=True)

    result["players_in_tier"] = (
        result.groupby(["position", "position_tier"])["player_id"]
        .transform("count")
        .astype(int)
    )

    result = result.sort_values(
        ["position", "rsi"],
        ascending=[True, False]
    )
    result["drop_to_next_position"] = (
        result["rsi"] -
        result.groupby("position")["rsi"].shift(-1)
    ).fillna(0).round(2)

    result = result.sort_values(
        ["redstar_rank", "market_adp"],
        ascending=[True, True],
        na_position="last"
    )

    result.to_csv(OUTPUT, index=False)

    print(result[
        [
            "redstar_rank", "player_name", "position", "rsi",
            "position_rank", "position_tier",
            "players_in_tier", "drop_to_next_position"
        ]
    ].head(60).to_string(index=False))
    print(f"\nSaved: {OUTPUT}")


if __name__ == "__main__":
    main()
