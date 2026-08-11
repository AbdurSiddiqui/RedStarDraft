
from __future__ import annotations

from pathlib import Path
import math
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RANKINGS = BASE / "outputs" / "redstar_rankings.csv"

TEAMS = 10

STARTER_TARGETS = {
    "QB": 1,
    "RB": 2,
    "WR": 2,
    "TE": 1,
    "FLEX": 1,
    "DST": 1,
    "K": 1,
}

FLEX_POSITIONS = {"RB", "WR", "TE"}


def next_pick_for_slot(current_overall: int, draft_slot: int, teams: int = TEAMS) -> int:
    """
    Return the user's next overall selection in a snake draft.

    draft_slot is 1 through teams.
    current_overall may be any current overall pick in the draft.
    """
    if not 1 <= draft_slot <= teams:
        raise ValueError(f"Draft slot must be between 1 and {teams}.")

    user_picks = []
    # Enough rounds for a normal 16-player roster plus buffer.
    for round_number in range(1, 21):
        if round_number % 2 == 1:
            overall = (round_number - 1) * teams + draft_slot
        else:
            overall = round_number * teams - draft_slot + 1
        user_picks.append(overall)

    future = [pick for pick in user_picks if pick > current_overall]
    if not future:
        raise ValueError("Could not calculate a future pick.")
    return min(future)


def probability_available_at_pick(adp: float, target_pick: int) -> float:
    """
    Heuristic probability that a player remains available at target_pick.

    This is not a trained probability model. It uses a logistic curve around ADP:
    - target pick well before ADP -> player likely available
    - target pick near ADP -> uncertain
    - target pick after ADP -> player unlikely available
    """
    if pd.isna(adp):
        return 0.50

    # Wider scale reflects normal draft-room variation.
    scale = 8.0
    exponent = (target_pick - float(adp)) / scale
    probability = 1.0 / (1.0 + math.exp(exponent))
    return max(0.01, min(0.99, probability))


def roster_need_adjustment(position: str, roster_counts: dict[str, int], round_number: int) -> float:
    score = 0.0

    if position in STARTER_TARGETS:
        if roster_counts.get(position, 0) < STARTER_TARGETS[position]:
            score += 7.0

    if position in FLEX_POSITIONS:
        flex_total = sum(roster_counts.get(pos, 0) for pos in FLEX_POSITIONS)
        if flex_total < 5:
            score += 3.0

    # 10-team, one-QB league: replacement value stays high.
    if position == "QB":
        if round_number <= 5:
            score -= 10.0
        elif roster_counts.get("QB", 0) == 0 and round_number >= 8:
            score += 5.0

    if position == "TE" and roster_counts.get("TE", 0) >= 1 and round_number <= 10:
        score -= 6.0

    if position in {"DST", "K"} and round_number <= 13:
        score -= 25.0

    return score


def recommendation_label(
    available_next_pick_probability: float,
    current_pick: int,
    adp: float,
    rsi_rank: int,
    need_adjustment: float,
) -> str:
    adp_gap = float(adp) - current_pick if not pd.isna(adp) else 0.0
    elite_rsi = rsi_rank <= current_pick + 4
    strong_need = need_adjustment >= 7

    if available_next_pick_probability <= 0.25:
        return "DRAFT NOW"

    if available_next_pick_probability >= 0.72 and adp_gap >= 8 and not strong_need:
        return "WAIT"

    if elite_rsi and available_next_pick_probability <= 0.48:
        return "DRAFT NOW"

    if strong_need and available_next_pick_probability <= 0.58:
        return "DRAFT NOW"

    if available_next_pick_probability >= 0.60:
        return "WAIT"

    return "ONLY IF YOU LOVE HIM"


def build_timing_board(
    df: pd.DataFrame,
    current_pick: int,
    draft_slot: int,
    roster_counts: dict[str, int],
    top_n: int = 20,
) -> pd.DataFrame:
    next_pick = next_pick_for_slot(current_pick, draft_slot)
    round_number = ((current_pick - 1) // TEAMS) + 1

    board = df.copy()
    board["chance_available_next_pick"] = board["market_adp"].apply(
        lambda adp: probability_available_at_pick(adp, next_pick)
    )

    board["roster_need_adjustment"] = board["position"].apply(
        lambda position: roster_need_adjustment(
            position,
            roster_counts,
            round_number,
        )
    )

    # Higher score means stronger reason to select now.
    board["urgency_score"] = (
        (1 - board["chance_available_next_pick"]) * 45
        + board["rsi"] * 0.35
        + board["roster_need_adjustment"]
        + (board["market_rank"] - board["redstar_rank"]).clip(-20, 20) * 0.35
    ).round(2)

    board["timing_recommendation"] = board.apply(
        lambda row: recommendation_label(
            row["chance_available_next_pick"],
            current_pick,
            row["market_adp"],
            int(row["redstar_rank"]),
            row["roster_need_adjustment"],
        ),
        axis=1,
    )

    board["chance_available_next_pick_pct"] = (
        board["chance_available_next_pick"] * 100
    ).round(0).astype(int)

    def timing_reason(row: pd.Series) -> str:
        chance = int(row["chance_available_next_pick_pct"])
        adp = row["market_adp"]
        parts = [f"{chance}% est. chance available at Pick {next_pick}"]

        if not pd.isna(adp):
            if adp > current_pick + 8:
                parts.append("ADP suggests room to wait")
            elif adp <= current_pick + 3:
                parts.append("market may take him before your next pick")

        if row["roster_need_adjustment"] >= 7:
            parts.append("fills a starting roster need")
        elif row["roster_need_adjustment"] < 0:
            parts.append("position is currently replaceable")

        return "; ".join(parts)

    board["timing_reason"] = board.apply(timing_reason, axis=1)

    columns = [
        "redstar_rank",
        "player_name",
        "team",
        "position",
        "rsi",
        "market_adp",
        "chance_available_next_pick_pct",
        "timing_recommendation",
        "urgency_score",
        "timing_reason",
    ]

    return board.sort_values(
        ["urgency_score", "rsi"],
        ascending=False,
    )[columns].head(top_n)


def ask_roster_counts() -> dict[str, int]:
    print("\nEnter how many players you have at each position.")
    print("Press Enter for 0.")

    counts = {}
    for position in ["QB", "RB", "WR", "TE", "DST", "K"]:
        raw = input(f"{position}: ").strip()
        counts[position] = int(raw) if raw else 0
    return counts


def main() -> None:
    if not RANKINGS.exists():
        raise FileNotFoundError(
            f"Missing rankings file:\n{RANKINGS}\n"
            "Run calculate_rsi.py first."
        )

    df = pd.read_csv(RANKINGS)

    required = {
        "redstar_rank",
        "player_name",
        "team",
        "position",
        "rsi",
        "market_rank",
        "market_adp",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Rankings file is missing columns: {sorted(missing)}")

    print("REDSTARDRAFT — DRAFT TIMING")
    draft_slot = int(input("Your draft slot (1-10): "))
    current_pick = int(input("Current overall pick: "))
    roster_counts = ask_roster_counts()

    next_pick = next_pick_for_slot(current_pick, draft_slot)
    print(f"\nYour next scheduled pick is {next_pick}.")

    board = build_timing_board(
        df=df,
        current_pick=current_pick,
        draft_slot=draft_slot,
        roster_counts=roster_counts,
        top_n=20,
    )

    pd.set_option("display.max_colwidth", 90)
    print("\n")
    print(board.to_string(index=False))

    output = BASE / "outputs" / "draft_timing_board.csv"
    board.to_csv(output, index=False)
    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
