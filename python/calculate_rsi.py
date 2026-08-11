
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
INPUT = BASE / "data" / "players_master.csv"
OUTPUT = BASE / "outputs" / "redstar_rankings.csv"


def minmax(series: pd.Series, neutral: float = 50.0) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    valid = s.dropna()
    if valid.empty or valid.max() == valid.min():
        return pd.Series(neutral, index=s.index)
    return (
        100 * (s - valid.min()) / (valid.max() - valid.min())
    ).fillna(neutral)


def inverse_minmax(series: pd.Series) -> pd.Series:
    return 100 - minmax(series)


def age_curve_score(age: float, position: str) -> float:
    if pd.isna(age):
        return 50.0

    peak_ranges = {
        "RB": (22, 26),
        "WR": (23, 29),
        "TE": (25, 30),
        "QB": (26, 34),
        "K": (24, 38),
        "DST": (0, 99),
    }
    low, high = peak_ranges.get(position, (23, 29))

    if low <= age <= high:
        return 100.0

    distance = low - age if age < low else age - high
    return max(15.0, 100.0 - distance * 12.0)


def target_profile(df: pd.DataFrame) -> pd.Series:
    targets = pd.to_numeric(df["targets"], errors="coerce")
    receptions = pd.to_numeric(df["receptions"], errors="coerce")
    target_share = pd.to_numeric(df["target_share"], errors="coerce")

    catch_rate = receptions / targets.replace(0, np.nan)
    return (
        minmax(target_share) * 0.60
        + minmax(catch_rate) * 0.40
    ).fillna(50.0)


def main() -> None:
    if not INPUT.exists():
        raise FileNotFoundError(
            f"Run python\\import_players.py first. Missing:\n{INPUT}"
        )

    df = pd.read_csv(INPUT)

    numeric_columns = [
        "market_rank", "market_adp", "ecr_vs_adp",
        "upside_score", "bust_risk_score", "schedule_score",
        "situation_change", "injury_risk", "age",
        "targets", "receptions", "target_share"
    ]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Core components
    df["market_quality_score"] = inverse_minmax(df["market_rank"])
    df["market_value_score"] = minmax(df["ecr_vs_adp"])
    df["health_score"] = 100 - df["injury_risk"].fillna(35).clip(0, 100)
    df["age_curve_score"] = df.apply(
        lambda row: age_curve_score(row["age"], row["position"]),
        axis=1
    )
    df["situation_score"] = (
        (df["situation_change"].fillna(0).clip(-10, 10) + 10) * 5
    )
    df["target_profile_score"] = target_profile(df)

    # FantasyPros upside/bust inputs
    df["talent_upside_score"] = (
        df["upside_score"].fillna(50).clip(0, 100) * 0.65
        + (100 - df["bust_risk_score"].fillna(50).clip(0, 100)) * 0.35
    )

    # Base player quality: consensus rank remains the anchor until our own
    # projections and opportunity data are added.
    df["base_rsi"] = (
        df["market_quality_score"] * 0.48
        + df["talent_upside_score"] * 0.18
        + df["market_value_score"] * 0.12
        + df["situation_score"] * 0.08
        + df["health_score"] * 0.06
        + df["age_curve_score"] * 0.04
        + df["schedule_score"].fillna(50) * 0.04
    )

    # Position value for a 10-team, full-PPR, one-QB league.
    # RB and WR receive small premiums; replaceable positions are pushed down.
    position_adjustment = {
        "RB": 5.0,
        "WR": 4.0,
        "TE": 0.0,
        "QB": -10.0,
        "DST": -32.0,
        "K": -36.0,
    }
    df["position_adjustment"] = (
        df["position"].map(position_adjustment).fillna(0.0)
    )

    df["rsi"] = (
        df["base_rsi"] + df["position_adjustment"]
    ).clip(0, 100).round(2)

    df["redstar_rank"] = df["rsi"].rank(
        ascending=False, method="min"
    ).astype(int)

    df["value_over_market"] = (
        df["market_rank"] - df["redstar_rank"]
    ).round(1)

    def reason(row: pd.Series) -> str:
        factors = {
            "Consensus quality": row["market_quality_score"],
            "Upside": row["upside_score"],
            "Market value": row["market_value_score"],
            "Situation": row["situation_score"],
            "Health": row["health_score"],
            "Schedule": row["schedule_score"],
            "Age curve": row["age_curve_score"],
        }
        best = sorted(
            factors.items(),
            key=lambda item: item[1] if not pd.isna(item[1]) else -1,
            reverse=True
        )[:2]
        return "; ".join(f"{name} {score:.0f}" for name, score in best)

    df["top_reasons"] = df.apply(reason, axis=1)
    df = df.sort_values(["redstar_rank", "market_adp"])

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)

    columns = [
        "redstar_rank", "player_name", "team", "position", "rsi",
        "market_rank", "market_adp", "ecr_vs_adp",
        "value_over_market", "top_reasons"
    ]
    print(df[columns].head(50).to_string(index=False))
    print(f"\nSaved: {OUTPUT}")


if __name__ == "__main__":
    main()
