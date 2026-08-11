
from __future__ import annotations

from difflib import get_close_matches
from pathlib import Path
import json
import pandas as pd

from draft_engine import DraftEngine
from mock_draft import MockDraft
from player_model import Player

BASE = Path(__file__).resolve().parents[1]
RANKINGS = BASE / "outputs" / "redstar_rankings_with_tiers.csv"
STATE = BASE / "data" / "draft_state_v2.json"

REQUIRED_RANKING_COLUMNS = {
    "player_id",
    "player_name",
    "team",
    "position",
    "rsi",
    "market_rank",
    "market_adp",
    "value_over_market",
    "position_rank",
    "position_tier",
}


def load_players() -> list[Player]:
    if not RANKINGS.exists():
        raise FileNotFoundError(
            f"Missing {RANKINGS}\n"
            "Run calculate_rsi_v2.py, then build_tiers.py."
        )

    df = pd.read_csv(RANKINGS)

    missing = REQUIRED_RANKING_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(
            f"{RANKINGS.name} is missing required columns: "
            f"{sorted(missing)}\n"
            "Run calculate_rsi_v2.py, then build_tiers.py."
        )

    return [Player.from_row(row) for _, row in df.iterrows()]


def default_state() -> dict:
    return {
        "draft_slot": None,
        "current_pick": 1,
        "drafted_ids": [],
        "roster_ids": [],
        "history": [],
        "cpu_rosters": {str(slot): [] for slot in range(1, 11)},
    }


def load_state() -> dict:
    if not STATE.exists():
        return default_state()
    try:
        state = json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default_state()

    state.setdefault("cpu_rosters", {str(slot): [] for slot in range(1, 11)})
    return state


def save_state(state: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def available_players(players: list[Player], state: dict) -> list[Player]:
    drafted = set(state["drafted_ids"])
    return [player for player in players if player.player_id not in drafted]


def roster_players(players: list[Player], state: dict) -> list[Player]:
    roster_ids = set(state["roster_ids"])
    return [player for player in players if player.player_id in roster_ids]


def cpu_roster_players(
    players: list[Player],
    state: dict,
    slot: int,
) -> list[Player]:
    ids = set(state["cpu_rosters"].get(str(slot), []))
    return [player for player in players if player.player_id in ids]


def find_player(players: list[Player], query: str) -> list[Player]:
    query = query.lower().strip()
    direct = [player for player in players if query in player.name.lower()]
    if direct:
        return sorted(direct, key=lambda p: p.rsi, reverse=True)

    names = [player.name.lower() for player in players]
    matches = get_close_matches(query, names, n=5, cutoff=0.55)
    return [players[names.index(match)] for match in matches]


def choose_player(matches: list[Player]) -> Player | None:
    if not matches:
        print("No player found.")
        return None

    for index, player in enumerate(matches[:10], start=1):
        print(
            f"{index}. {player.name} | {player.team} | "
            f"{player.position} | RSI {player.rsi:.2f}"
        )

    if len(matches) == 1:
        return matches[0]

    raw = input("Choice: ").strip()
    if not raw.isdigit():
        return None

    choice = int(raw) - 1
    if not 0 <= choice < len(matches[:10]):
        return None
    return matches[choice]


def is_user_turn(state: dict, mock: MockDraft) -> bool:
    return mock.draft_slot_for_pick(int(state["current_pick"])) == int(state["draft_slot"])


def record_pick(
    player: Player,
    state: dict,
    mine: bool,
    cpu_slot: int | None = None,
    personality: str | None = None,
    reason: str | None = None,
) -> None:
    if player.player_id in state["drafted_ids"]:
        print("Already drafted.")
        return

    pick_number = int(state["current_pick"])
    state["drafted_ids"].append(player.player_id)

    if mine:
        state["roster_ids"].append(player.player_id)
    elif cpu_slot is not None:
        state["cpu_rosters"].setdefault(str(cpu_slot), []).append(player.player_id)

    state["history"].append({
        "pick": pick_number,
        "player_id": player.player_id,
        "player_name": player.name,
        "team": player.team,
        "position": player.position,
        "mine": mine,
        "cpu_slot": cpu_slot,
        "personality": personality,
        "reason": reason,
    })

    state["current_pick"] = pick_number + 1
    save_state(state)


def simulate_one_cpu_pick(
    players: list[Player],
    state: dict,
    mock: MockDraft,
) -> None:
    pick_number = int(state["current_pick"])
    slot = mock.draft_slot_for_pick(pick_number)
    roster = cpu_roster_players(players, state, slot)

    cpu_pick = mock.make_cpu_pick(
        available_players(players, state),
        pick_number,
        roster,
    )

    record_pick(
        cpu_pick.player,
        state,
        mine=False,
        cpu_slot=cpu_pick.cpu_slot,
        personality=cpu_pick.personality,
        reason=cpu_pick.reason,
    )

    print(
        f"Pick {pick_number}: CPU {cpu_pick.cpu_slot} "
        f"({cpu_pick.personality}) drafted {cpu_pick.player.name} "
        f"— {cpu_pick.reason}"
    )


def simulate_until_user_turn(
    players: list[Player],
    state: dict,
    mock: MockDraft,
) -> None:
    while not is_user_turn(state, mock):
        simulate_one_cpu_pick(players, state, mock)


def setup(
    state: dict,
    players: list[Player],
    mock: MockDraft,
) -> None:
    if state["draft_slot"] is None:
        while True:
            raw = input("Your draft slot (1-10): ").strip()
            if raw.isdigit() and 1 <= int(raw) <= 10:
                state["draft_slot"] = int(raw)
                state["current_pick"] = 1
                save_state(state)
                simulate_until_user_turn(players, state, mock)
                break
            print("Enter 1-10.")


def display_recommendations(
    engine: DraftEngine,
    players: list[Player],
    state: dict,
    mock: MockDraft,
) -> None:
    if not is_user_turn(state, mock):
        current = int(state["current_pick"])
        user_slot = int(state["draft_slot"])
        upcoming = [
            pick
            for pick in range(current, current + 20)
            if mock.draft_slot_for_pick(pick) == user_slot
        ]
        next_pick = upcoming[0] if upcoming else current
        print(
            f"\nCPU TURN — Current Pick {current}. "
            f"Your next pick is {next_pick}."
        )
        return

    available = available_players(players, state)
    roster = roster_players(players, state)

    results = engine.recommend(
        available=available,
        roster=roster,
        current_pick=int(state["current_pick"]),
        draft_slot=int(state["draft_slot"]),
        limit=5,
    )

    if not results:
        print("No players available.")
        return

    top = results[0]
    next_pick = engine.next_user_pick(
        int(state["current_pick"]),
        int(state["draft_slot"])
    )

    print("\n" + "=" * 72)
    print(f"YOUR TURN — PICK {state['current_pick']} | NEXT USER PICK: {next_pick}")
    print("=" * 72)
    print(
        f"RECOMMENDED: {top.player.name} "
        f"({top.player.position} - {top.player.team})"
    )
    print(
        f"RSI: {top.player.rsi:.2f} | "
        f"{top.player.position} TIER: {top.player.tier}"
    )
    print(f"ACTION: {top.action} | CONFIDENCE: {top.confidence}%")
    print("WHY:", ", ".join(top.reasons))
    print(
        f"Chance available next pick: "
        f"{top.chance_available_next_pick}%"
    )

    print("\nALTERNATIVES")
    for rec in results[1:4]:
        print(
            f"- {rec.player.name} | {rec.player.position} | "
            f"RSI {rec.player.rsi:.2f} | Tier {rec.player.tier} | "
            f"{rec.action} | "
            f"{rec.chance_available_next_pick}% next-pick chance"
        )


def show_board(players: list[Player], state: dict, limit: int = 25) -> None:
    board = sorted(
        available_players(players, state),
        key=lambda player: (
            -player.rsi,
            player.market_adp if player.market_adp is not None else 9999,
        ),
    )[:limit]

    print("\nBEST AVAILABLE")
    print("-" * 78)
    print(
        f"{'#':<4}{'PLAYER':<25}{'POS':<6}{'TEAM':<7}"
        f"{'RSI':<8}{'TIER':<7}{'ADP':<8}"
    )
    print("-" * 78)

    for index, player in enumerate(board, start=1):
        adp = f"{player.market_adp:.1f}" if player.market_adp is not None else "-"
        print(
            f"{index:<4}{player.name:<25}{player.position:<6}"
            f"{player.team:<7}{player.rsi:<8.2f}"
            f"{player.tier:<7}{adp:<8}"
        )


def show_tiers(
    players: list[Player],
    state: dict,
    position_filter: str | None = None,
    show_all: bool = False,
) -> None:
    available = available_players(players, state)
    positions = ["RB", "WR", "TE", "QB", "DST", "K"]

    if position_filter:
        position_filter = position_filter.upper()
        if position_filter not in positions:
            print("Use: tiers rb, wr, te, qb, dst, or k")
            return
        positions = [position_filter]

    for position in positions:
        position_players = sorted(
            [player for player in available if player.position == position],
            key=lambda player: (-player.rsi, player.market_adp or 9999),
        )

        if not position_players:
            continue

        print(f"\n{position} TIERS")
        print("=" * 60)

        current_tier = None
        limit = len(position_players) if show_all else (30 if position_filter else 20)

        for player in position_players[:limit]:
            if player.tier != current_tier:
                current_tier = player.tier
                print(f"\nTier {current_tier}")

            adp = f"{player.market_adp:.1f}" if player.market_adp is not None else "-"
            print(
                f"  {player.name:<25} "
                f"RSI {player.rsi:<6.2f} ADP {adp}"
            )

        if len(position_players) > limit:
            print(
                f"\nShowing top {limit}. Use 'tiers {position.lower()} all' "
                f"to show everyone."
            )


def show_history(state: dict, last_n: int | None = None) -> None:
    history = state["history"]
    if last_n:
        history = history[-last_n:]

    if not history:
        print("No picks recorded.")
        return

    print("\nDRAFT HISTORY")
    print("-" * 100)
    print(
        f"{'PICK':<6}{'TEAM':<10}{'PLAYER':<25}{'POS':<6}"
        f"{'STYLE':<20}{'REASON'}"
    )
    print("-" * 100)

    for event in history:
        team_label = "YOU" if event["mine"] else f"CPU {event.get('cpu_slot', '-')}"
        style = "Your Pick" if event["mine"] else (event.get("personality") or "")
        reason = event.get("reason") or ""
        print(
            f"{event['pick']:<6}{team_label:<10}{event['player_name']:<25}"
            f"{event['position']:<6}{style:<20}{reason}"
        )


def show_player_profile(
    players: list[Player],
    state: dict,
    query: str,
) -> None:
    player = choose_player(find_player(players, query))
    if player is None:
        return

    status = (
        "ON YOUR ROSTER"
        if player.player_id in set(state["roster_ids"])
        else "DRAFTED"
        if player.player_id in set(state["drafted_ids"])
        else "AVAILABLE"
    )

    adp = f"{player.market_adp:.1f}" if player.market_adp is not None else "None"

    print("\n" + "=" * 64)
    print(f"{player.name} — {player.team} {player.position}")
    print("=" * 64)
    print(f"Status:             {status}")
    print(f"RSI:                {player.rsi:.2f}")
    print(f"Position rank:      {player.position_rank}")
    print(f"Position tier:      {player.tier}")
    print(f"Market rank:        {player.market_rank:.1f}")
    print(f"Market ADP:         {adp}")
    print(f"Value over market:  {player.value_over_market:+.1f}")
    print(f"Upside score:       {player.upside_score:.0f}")
    print(f"Bust-risk score:    {player.bust_risk_score:.0f}")
    print(f"Schedule score:     {player.schedule_score:.0f}")


def main() -> None:
    players = load_players()
    state = load_state()

    engine = DraftEngine()
    mock = MockDraft(seed=42)

    setup(state, players, mock)

    print("\nREDSTARDRAFT V2")
    print(
        "recommend | board | tiers | tiers rb | tiers rb all | "
        "player <name> | history | history 10 | next | auto <count> | "
        "mine <name> | drafted <name> | roster | undo | reset | quit"
    )

    display_recommendations(engine, players, state, mock)

    while True:
        command = input("\n> ").strip()
        lower = command.lower()

        if lower == "quit":
            break

        if lower == "recommend":
            display_recommendations(engine, players, state, mock)
            continue

        if lower == "board":
            show_board(players, state)
            continue

        if lower == "tiers":
            show_tiers(players, state)
            continue

        if lower.startswith("tiers "):
            parts = lower.split()
            position = parts[1]
            show_all = len(parts) >= 3 and parts[2] == "all"
            show_tiers(players, state, position, show_all)
            continue

        if lower.startswith("player "):
            show_player_profile(players, state, command.split(" ", 1)[1])
            continue

        if lower == "history":
            show_history(state)
            continue

        if lower.startswith("history "):
            raw = lower.split(" ", 1)[1]
            show_history(state, int(raw) if raw.isdigit() else None)
            continue

        if lower == "next":
            if is_user_turn(state, mock):
                print("It is your turn. Use: mine <player name>")
            else:
                simulate_one_cpu_pick(players, state, mock)
            display_recommendations(engine, players, state, mock)
            continue

        if lower.startswith("auto "):
            raw = lower.split(" ", 1)[1]
            if raw.isdigit():
                target = int(raw)
                completed = 0

                while completed < target and not is_user_turn(state, mock):
                    simulate_one_cpu_pick(players, state, mock)
                    completed += 1

                if is_user_turn(state, mock):
                    print("Stopped because it is now your turn.")

                display_recommendations(engine, players, state, mock)
            continue

        if lower == "roster":
            roster = roster_players(players, state)
            if not roster:
                print("Roster empty.")
            else:
                for player in roster:
                    print(f"{player.position}: {player.name} ({player.team})")
            continue

        if lower == "undo":
            if not state["history"]:
                print("Nothing to undo.")
                continue

            event = state["history"].pop()
            state["drafted_ids"].remove(event["player_id"])

            if event["mine"] and event["player_id"] in state["roster_ids"]:
                state["roster_ids"].remove(event["player_id"])

            if not event["mine"] and event.get("cpu_slot") is not None:
                slot_key = str(event["cpu_slot"])
                if event["player_id"] in state["cpu_rosters"].get(slot_key, []):
                    state["cpu_rosters"][slot_key].remove(event["player_id"])

            state["current_pick"] = max(1, state["current_pick"] - 1)
            save_state(state)
            display_recommendations(engine, players, state, mock)
            continue

        if lower == "reset":
            if input("Type YES to reset: ").strip() == "YES":
                state = default_state()
                save_state(state)
                setup(state, players, mock)
                print("Reset complete.")
                display_recommendations(engine, players, state, mock)
            continue

        if lower.startswith("drafted ") or lower.startswith("mine "):
            mine = lower.startswith("mine ")

            if mine and not is_user_turn(state, mock):
                print("It is not your turn yet.")
                continue

            query = command.split(" ", 1)[1]
            selected = choose_player(
                find_player(available_players(players, state), query)
            )

            if selected is not None:
                record_pick(selected, state, mine=mine)

                if mine:
                    simulate_until_user_turn(players, state, mock)

                display_recommendations(engine, players, state, mock)
            continue

        print("Unknown command.")


if __name__ == "__main__":
    main()
