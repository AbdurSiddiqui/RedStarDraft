
from __future__ import annotations

from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
INPUT = BASE / "outputs" / "redstar_rankings.csv"
OUTPUT = BASE / "outputs" / "redstar_rankings_with_tiers.csv"

TIER_GAPS = {
    "RB": 2.4,
    "WR": 2.4,
    "TE": 2.8,
    "QB": 3.2,
    "DST": 4.0,
    "K": 4.0,
}


def assign_position_tiers(group: pd.DataFrame) -> pd.DataFrame:
    group = group.sort_values(
        ["rsi", "market_adp"],
        ascending=[False, True],
        na_position="last",
    ).copy()

    position = str(group.iloc[0]["position"])
    gap_threshold = TIER_GAPS.get(position, 2.5)

    tiers = []
    current_tier = 1
    previous_rsi = None

    for rsi in group["rsi"]:
        if previous_rsi is not None:
            gap = previous_rsi - rsi
            if gap >= gap_threshold:
                current_tier += 1

        tiers.append(current_tier)
        previous_rsi = rsi

    group["position_tier"] = tiers
    return group


def main() -> None:
    if not INPUT.exists():
        raise FileNotFoundError(
            f"Missing rankings file:\n{INPUT}\nRun calculate_rsi.py first."
        )

    df = pd.read_csv(INPUT)

    required = {
        "player_id", "player_name", "team", "position",
        "rsi", "redstar_rank", "market_adp"
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    # Compatible with older pandas versions.
    tiered_groups = []
    for _, group in df.groupby("position", sort=False):
        tiered_groups.append(assign_position_tiers(group))

    tiered = pd.concat(tiered_groups, ignore_index=True)

    tiered["position_rank"] = (
        tiered.groupby("position")["rsi"]
        .rank(ascending=False, method="min")
        .astype(int)
    )

    tiered["players_in_position_tier"] = (
        tiered.groupby(["position", "position_tier"])["player_id"]
        .transform("count")
        .astype(int)
    )

    tiered = tiered.sort_values(
        ["position", "rsi"],
        ascending=[True, False]
    )

    tiered["drop_to_next_same_position"] = (
        tiered["rsi"]
        - tiered.groupby("position")["rsi"].shift(-1)
    ).fillna(0).round(2)

    tiered["tier_pressure"] = 0.0
    tiered.loc[
        tiered["players_in_position_tier"] == 1,
        "tier_pressure"
    ] += 5.0
    tiered.loc[
        tiered["drop_to_next_same_position"] >= 2.5,
        "tier_pressure"
    ] += 4.0
    tiered.loc[
        tiered["drop_to_next_same_position"] >= 4.0,
        "tier_pressure"
    ] += 3.0

    tiered["tier_note"] = tiered.apply(
        lambda row: (
            f"Last {row['position']} in Tier {int(row['position_tier'])}"
            if row["players_in_position_tier"] == 1
            else f"{int(row['players_in_position_tier'])} "
                 f"{row['position']}s remain in Tier {int(row['position_tier'])}"
        ),
        axis=1,
    )

    tiered = tiered.sort_values(
        ["redstar_rank", "market_adp"],
        ascending=[True, True],
        na_position="last",
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tiered.to_csv(OUTPUT, index=False)

    columns = [
        "redstar_rank", "player_name", "position", "rsi",
        "position_rank", "position_tier",
        "players_in_position_tier",
        "drop_to_next_same_position",
        "tier_pressure", "tier_note",
    ]
    print(tiered[columns].head(60).to_string(index=False))
    print(f"\nSaved: {OUTPUT}")


if __name__ == "__main__":
    main()
