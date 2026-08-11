
from __future__ import annotations

from pathlib import Path
import re
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
INPUT = BASE / "data" / "market_rankings_raw.csv"
CONTEXT = BASE / "data" / "player_context.csv"
CONTEXT_TEMPLATE = BASE / "data" / "player_context_template.csv"
OUTPUT = BASE / "data" / "players_master.csv"


def clean_position(value: object) -> str:
    text = str(value).upper().strip()
    if text.startswith("D/ST") or text.startswith("DST"):
        return "DST"
    match = re.match(r"(QB|RB|WR|TE|K)", text)
    return match.group(1) if match else text


def parse_star_rating(value: object) -> float:
    """Convert values such as '4 out of 5 stars' to a 0-100 score."""
    text = str(value).strip()

    match = re.search(r"(\d+(?:\.\d+)?)\s*out of\s*5", text, flags=re.I)
    if match:
        return max(0.0, min(100.0, float(match.group(1)) * 20.0))

    numeric = pd.to_numeric(text, errors="coerce")
    if pd.isna(numeric):
        return 50.0
    if 0 <= numeric <= 5:
        return float(numeric) * 20.0
    return max(0.0, min(100.0, float(numeric)))


def parse_signed_number(value: object) -> float:
    text = str(value).strip().replace("+", "")
    return pd.to_numeric(text, errors="coerce")


def load_context() -> pd.DataFrame:
    source = CONTEXT if CONTEXT.exists() else CONTEXT_TEMPLATE
    if not source.exists():
        return pd.DataFrame(columns=[
            "player_name", "situation_change", "injury_risk",
            "age", "targets", "receptions", "target_share", "notes"
        ])

    context = pd.read_csv(source)
    context.columns = [
        str(col).strip().lower().replace(" ", "_")
        for col in context.columns
    ]

    defaults = {
        "situation_change": 0,
        "injury_risk": 35,
        "age": pd.NA,
        "targets": pd.NA,
        "receptions": pd.NA,
        "target_share": pd.NA,
        "notes": "",
    }
    for column, default in defaults.items():
        if column not in context.columns:
            context[column] = default

    context["player_name"] = context["player_name"].astype(str).str.strip()
    return context[
        [
            "player_name", "situation_change", "injury_risk",
            "age", "targets", "receptions", "target_share", "notes"
        ]
    ]


def main() -> None:
    if not INPUT.exists():
        raise FileNotFoundError(f"Missing rankings file:\n{INPUT}")

    raw = pd.read_csv(INPUT)
    raw.columns = [str(col).strip().upper() for col in raw.columns]

    required = {
        "RK", "PLAYER NAME", "TEAM", "POS",
        "BYE WEEK", "UPSIDE", "BUST",
        "SOS SEASON", "ECR VS. ADP"
    }
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(
            f"Missing FantasyPros columns: {sorted(missing)}\n"
            f"Columns found: {list(raw.columns)}"
        )

    players = pd.DataFrame({
        "market_rank": pd.to_numeric(raw["RK"], errors="coerce"),
        "player_name": raw["PLAYER NAME"].astype(str).str.strip(),
        "team": raw["TEAM"].fillna("").astype(str).str.strip(),
        "position": raw["POS"].apply(clean_position),
        "bye_week": pd.to_numeric(raw["BYE WEEK"], errors="coerce"),
        "upside_score": raw["UPSIDE"].apply(parse_star_rating),
        "bust_risk_score": raw["BUST"].apply(parse_star_rating),
        "schedule_score": raw["SOS SEASON"].apply(parse_star_rating),
        "ecr_vs_adp": raw["ECR VS. ADP"].apply(parse_signed_number),
    })

    # Approximate ADP using the supplied ECR-vs-ADP gap.
    players["market_adp"] = players["market_rank"] + players["ecr_vs_adp"]

    players = players.dropna(subset=["market_rank", "player_name"])
    players = players[
        players["position"].isin(["QB", "RB", "WR", "TE", "K", "DST"])
    ]
    players = players.drop_duplicates(
        subset=["player_name", "team", "position"]
    ).copy()

    players = players.merge(load_context(), on="player_name", how="left")

    defaults = {
        "situation_change": 0,
        "injury_risk": 35,
        "age": pd.NA,
        "targets": pd.NA,
        "receptions": pd.NA,
        "target_share": pd.NA,
        "notes": "",
    }
    for column, default in defaults.items():
        players[column] = players[column].fillna(default)

    players.insert(0, "player_id", range(1, len(players) + 1))
    players = players.sort_values("market_rank")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    players.to_csv(OUTPUT, index=False)

    print(f"Imported {len(players):,} players.")
    print(f"Created: {OUTPUT}")
    print(players[
        ["market_rank", "player_name", "position",
         "upside_score", "bust_risk_score",
         "schedule_score", "ecr_vs_adp"]
    ].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
