
from __future__ import annotations

from difflib import get_close_matches
from pathlib import Path
import json
import math
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
TIERED_FILE = BASE / "outputs" / "redstar_rankings_with_tiers.csv"
FALLBACK_FILE = BASE / "outputs" / "redstar_rankings.csv"
STATE_FILE = BASE / "data" / "live_draft_state.json"

TEAMS = 10
FLEX_POSITIONS = {"RB", "WR", "TE"}
STARTER_LIMITS = {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "DST": 1, "K": 1}


def default_state() -> dict:
    return {
        "draft_slot": None,
        "current_pick": 1,
        "drafted_player_ids": [],
        "my_roster": [],
        "history": [],
    }


def load_state() -> dict:
    if not STATE_FILE.exists():
        return default_state()
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default_state()


def save_state(state: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def user_picks(slot: int, rounds: int = 20) -> list[int]:
    picks = []
    for rnd in range(1, rounds + 1):
        if rnd % 2 == 1:
            picks.append((rnd - 1) * TEAMS + slot)
        else:
            picks.append(rnd * TEAMS - slot + 1)
    return picks


def next_user_pick(current_pick: int, slot: int) -> int:
    future = [pick for pick in user_picks(slot) if pick > current_pick]
    return min(future) if future else current_pick + TEAMS


def current_round(current_pick: int) -> int:
    return ((current_pick - 1) // TEAMS) + 1


def is_user_turn(state: dict) -> bool:
    slot = state.get("draft_slot")
    return slot is not None and int(state["current_pick"]) in user_picks(int(slot))


def chance_available(adp: float, target_pick: int) -> float:
    if pd.isna(adp):
        return 0.97
    return max(
        0.01,
        min(0.99, 1 / (1 + math.exp((target_pick - float(adp)) / 8.0)))
    )


def roster_counts(state: dict) -> dict[str, int]:
    counts = {p: 0 for p in ["QB", "RB", "WR", "TE", "DST", "K"]}
    for player in state["my_roster"]:
        counts[player["position"]] = counts.get(player["position"], 0) + 1
    return counts


def roster_adjustment(position: str, counts: dict[str, int], rnd: int) -> float:
    score = 0.0

    if counts.get(position, 0) < STARTER_LIMITS.get(position, 0):
        score += 6.0

    if position in FLEX_POSITIONS:
        flex_total = sum(counts.get(pos, 0) for pos in FLEX_POSITIONS)
        if flex_total < 5:
            score += 3.0

    if position == "QB":
        if rnd <= 5:
            score -= 10.0
        elif counts.get("QB", 0) == 0 and rnd >= 8:
            score += 5.0
        elif counts.get("QB", 0) >= 1:
            score -= 8.0

    if position == "TE" and counts.get("TE", 0) >= 1 and rnd <= 10:
        score -= 7.0

    if position in {"DST", "K"} and rnd <= 13:
        score -= 30.0

    return score


def available(df: pd.DataFrame, state: dict) -> pd.DataFrame:
    return df[~df["player_id"].isin(set(state["drafted_player_ids"]))].copy()


def dynamic_tier_context(board: pd.DataFrame) -> pd.DataFrame:
    board = board.copy()

    board["remaining_in_tier"] = (
        board.groupby(["position", "position_tier"])["player_id"]
        .transform("count")
        .astype(int)
    )

    board = board.sort_values(
        ["position", "rsi"],
        ascending=[True, False],
    )
    board["live_drop_to_next_position"] = (
        board["rsi"]
        - board.groupby("position")["rsi"].shift(-1)
    ).fillna(0)

    board["live_tier_pressure"] = 0.0
    board.loc[board["remaining_in_tier"] == 1, "live_tier_pressure"] += 5.0
    board.loc[board["live_drop_to_next_position"] >= 2.5, "live_tier_pressure"] += 4.0
    board.loc[board["live_drop_to_next_position"] >= 4.0, "live_tier_pressure"] += 3.0

    return board


def recommendations(df: pd.DataFrame, state: dict, limit: int = 12) -> pd.DataFrame:
    board = dynamic_tier_context(available(df, state))
    if board.empty:
        return board

    pick = int(state["current_pick"])
    next_pick = next_user_pick(pick, int(state["draft_slot"]))
    rnd = current_round(pick)
    counts = roster_counts(state)

    board["chance_next"] = board["market_adp"].apply(
        lambda adp: chance_available(adp, next_pick)
    )
    board["roster_adjustment"] = board["position"].apply(
        lambda pos: roster_adjustment(pos, counts, rnd)
    )
    board["missing_adp_penalty"] = board["market_adp"].isna().astype(float) * -35
    board["urgency"] = (1 - board["chance_next"]) * 38

    board["assistant_score"] = (
        board["rsi"] * 0.55
        + board["urgency"]
        + board["roster_adjustment"]
        + board["live_tier_pressure"]
        + board["missing_adp_penalty"]
    ).round(2)

    board["chance_next_pct"] = (board["chance_next"] * 100).round().astype(int)

    def action(row: pd.Series) -> str:
        if pd.isna(row["market_adp"]):
            return "WAIT"
        if row["chance_next"] <= 0.30:
            return "DRAFT NOW"
        if row["remaining_in_tier"] == 1 and row["live_tier_pressure"] >= 9:
            return "DRAFT NOW"
        if row["chance_next"] >= 0.72:
            return "WAIT"
        return "CONSIDER"

    board["recommendation"] = board.apply(action, axis=1)

    best_score = board["assistant_score"].max()
    board["confidence"] = (
        65 + (board["assistant_score"] - (best_score - 15)) * 2
    ).clip(50, 97).round().astype(int)

    def why(row: pd.Series) -> str:
        reasons = []
        if row["remaining_in_tier"] == 1:
            reasons.append(
                f"last {row['position']} in Tier {int(row['position_tier'])}"
            )
        elif row["remaining_in_tier"] <= 2:
            reasons.append(
                f"only {int(row['remaining_in_tier'])} "
                f"{row['position']}s left in tier"
            )

        if row["live_drop_to_next_position"] >= 2.5:
            reasons.append(
                f"{row['live_drop_to_next_position']:.1f}-point positional drop"
            )

        if row["chance_next"] <= 0.30:
            reasons.append("unlikely to reach next pick")
        elif row["chance_next"] >= 0.72:
            reasons.append("likely available later")

        if row["roster_adjustment"] >= 6:
            reasons.append("fills roster need")

        return ", ".join(reasons) if reasons else "best blend of RSI and timing"

    board["why"] = board.apply(why, axis=1)

    cols = [
        "player_id", "redstar_rank", "player_name", "team", "position",
        "rsi", "market_adp", "position_tier", "remaining_in_tier",
        "live_drop_to_next_position", "chance_next_pct",
        "recommendation", "confidence", "assistant_score", "why",
    ]

    return board.sort_values(
        ["assistant_score", "rsi"],
        ascending=False,
    )[cols].head(limit)


def find_player(df: pd.DataFrame, query: str) -> pd.DataFrame:
    query = query.strip().lower()
    direct = df[
        df["player_name"].str.lower().str.contains(query, regex=False, na=False)
    ]
    if not direct.empty:
        return direct.sort_values("redstar_rank")

    names = df["player_name"].dropna().tolist()
    lower_names = [name.lower() for name in names]
    matches = get_close_matches(query, lower_names, n=5, cutoff=0.55)
    matched_names = {
        names[lower_names.index(match)]
        for match in matches
    }
    return df[df["player_name"].isin(matched_names)].sort_values("redstar_rank")


def choose_match(matches: pd.DataFrame) -> pd.Series | None:
    if matches.empty:
        print("No matching player found.")
        return None

    view = matches[
        ["player_id", "player_name", "team", "position", "redstar_rank"]
    ].head(10)
    print(view.to_string(index=False))

    if len(view) == 1:
        player_id = int(view.iloc[0]["player_id"])
    else:
        raw = input("Enter player_id: ").strip()
        if not raw.isdigit():
            return None
        player_id = int(raw)

    selected = matches[matches["player_id"] == player_id]
    return None if selected.empty else selected.iloc[0]


def resolve_player(df: pd.DataFrame, state: dict, query: str) -> pd.Series | None:
    """Resolve only among available players; never silently guess ambiguity."""
    return choose_match(find_player(available(df, state), query))


def record_pick(state: dict, row: pd.Series, mine: bool) -> None:
    player_id = int(row["player_id"])
    if player_id in state["drafted_player_ids"]:
        print("Already drafted.")
        return

    event = {
        "player_id": player_id,
        "player_name": row["player_name"],
        "position": row["position"],
        "team": row["team"],
        "mine": mine,
        "pick": int(state["current_pick"]),
    }

    state["drafted_player_ids"].append(player_id)
    state["history"].append(event)

    if mine:
        state["my_roster"].append(event.copy())

    state["current_pick"] += 1
    save_state(state)


def simulate_cpu_pick(df: pd.DataFrame, state: dict) -> bool:
    """Draft the market's best available player for a quick mock simulation."""
    board = available(df, state)
    if board.empty:
        print("No players left.")
        return False

    board = board.assign(
        _market=board["market_adp"].fillna(9999),
        _rank=board["redstar_rank"].fillna(9999),
    ).sort_values(["_market", "_rank"])
    row = board.iloc[0]
    pick = int(state["current_pick"])
    record_pick(state, row, mine=False)
    print(f"Pick {pick}: CPU drafted {row['player_name']} ({row['position']})")
    return True


def process_pick_entry(df: pd.DataFrame, state: dict, entry: str) -> bool:
    """Handle full commands, +name, or a bare player name."""
    entry = entry.strip()
    lower = entry.lower()
    mine = entry.startswith("+") or lower.startswith("mine ")

    if entry.startswith("+"):
        query = entry[1:].strip()
    elif lower.startswith("mine ") or lower.startswith("drafted "):
        query = entry.split(" ", 1)[1].strip()
    else:
        query = entry

    if not query:
        print("Enter a player name after +, mine, or drafted.")
        return False

    row = resolve_player(df, state, query)
    if row is None:
        return False
    record_pick(state, row, mine)
    label = "YOUR PICK" if mine else "DRAFTED"
    print(f"{label}: {row['player_name']} ({row['position']} - {row['team']})")
    return True


def undo(state: dict) -> None:
    if not state["history"]:
        print("Nothing to undo.")
        return

    event = state["history"].pop()
    state["drafted_player_ids"] = [
        player_id
        for player_id in state["drafted_player_ids"]
        if player_id != event["player_id"]
    ]
    if event["mine"]:
        state["my_roster"] = [
            player
            for player in state["my_roster"]
            if player["player_id"] != event["player_id"]
        ]
    state["current_pick"] = max(1, state["current_pick"] - 1)
    save_state(state)


def show_recommendation(df: pd.DataFrame, state: dict) -> None:
    board = recommendations(df, state, limit=6)
    if board.empty:
        print("No players left.")
        return

    top = board.iloc[0]
    pick = int(state["current_pick"])
    next_pick = next_user_pick(pick, int(state["draft_slot"]))

    print("\n" + "=" * 72)
    print(f"CURRENT PICK: {pick} | YOUR NEXT PICK: {next_pick}")
    print("=" * 72)
    print(f"RECOMMENDED: {top['player_name']} ({top['position']} - {top['team']})")
    print(
        f"RSI: {top['rsi']:.2f} | "
        f"{top['position']} TIER: {int(top['position_tier'])}"
    )
    print(
        f"ACTION: {top['recommendation']} | "
        f"CONFIDENCE: {int(top['confidence'])}%"
    )
    print(f"WHY: {top['why']}")
    print(f"Chance available next pick: {int(top['chance_next_pct'])}%")

    print("\nALTERNATIVES")
    print(
        board.iloc[1:4][
            [
                "player_name", "position", "rsi", "position_tier",
                "remaining_in_tier", "market_adp",
                "recommendation", "chance_next_pct", "why",
            ]
        ].to_string(index=False)
    )


def show_board(df: pd.DataFrame, state: dict) -> None:
    board = recommendations(df, state, limit=20)
    print(
        board[
            [
                "redstar_rank", "player_name", "position", "rsi",
                "position_tier", "remaining_in_tier",
                "live_drop_to_next_position", "market_adp",
                "recommendation", "confidence",
            ]
        ].to_string(index=False)
    )


def show_roster(state: dict) -> None:
    if not state["my_roster"]:
        print("Roster empty.")
        return
    print(
        pd.DataFrame(state["my_roster"])[
            ["pick", "player_name", "team", "position"]
        ].to_string(index=False)
    )


def setup(state: dict) -> None:
    if state["draft_slot"] is None:
        while True:
            raw = input("Your draft slot (1-10): ").strip()
            if raw.isdigit() and 1 <= int(raw) <= 10:
                state["draft_slot"] = int(raw)
                break
            print("Enter 1-10.")

    raw = input(f"Current overall pick [{state['current_pick']}]: ").strip()
    if raw.isdigit():
        state["current_pick"] = int(raw)
    save_state(state)


def main() -> None:
    rankings_file = TIERED_FILE if TIERED_FILE.exists() else FALLBACK_FILE

    if not rankings_file.exists():
        raise FileNotFoundError(
            "Run calculate_rsi.py and build_tiers.py first."
        )

    df = pd.read_csv(rankings_file)

    if "position_tier" not in df.columns:
        raise ValueError(
            "Tier columns missing. Run:\npython python\\build_tiers.py"
        )

    state = load_state()
    setup(state)

    print("\nREDSTARDRAFT LIVE ASSISTANT — TIER ENGINE")
    print("name = opponent pick | +name = your pick | name; +name = batch")
    print("auto <count> | recommend | board | roster | pick <number>")
    print("undo | reset | quit")

    show_recommendation(df, state)

    while True:
        command = input("\n> ").strip()
        lower = command.lower()

        if lower == "quit":
            break
        if lower == "recommend":
            show_recommendation(df, state)
            continue
        if lower == "board":
            show_board(df, state)
            continue
        if lower == "roster":
            show_roster(state)
            continue
        if lower == "undo":
            undo(state)
            show_recommendation(df, state)
            continue
        if lower == "reset":
            if input("Type YES to reset: ").strip() == "YES":
                state = default_state()
                save_state(state)
                setup(state)
            continue
        if lower.startswith("pick "):
            value = lower.split(" ", 1)[1]
            if value.isdigit():
                state["current_pick"] = int(value)
                save_state(state)
                show_recommendation(df, state)
            continue
        if lower.startswith("auto "):
            value = lower.split(" ", 1)[1]
            if not value.isdigit() or int(value) < 1:
                print("Use: auto <positive number>")
                continue
            completed = 0
            while completed < int(value) and not is_user_turn(state):
                if not simulate_cpu_pick(df, state):
                    break
                completed += 1
            if is_user_turn(state):
                print("Stopped because it is now your turn.")
            elif completed < int(value):
                print(f"Stopped after {completed} CPU picks.")
            show_recommendation(df, state)
            continue

        # Fast entry: "gibbs", "+gibbs", or "chase; bijan; +gibbs".
        entries = [part.strip() for part in command.split(";") if part.strip()]
        if entries:
            changed = False
            for entry in entries:
                changed = process_pick_entry(df, state, entry) or changed
            if changed:
                show_recommendation(df, state)
            continue

        print("Unknown command.")


if __name__ == "__main__":
    main()
