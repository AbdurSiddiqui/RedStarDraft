from __future__ import annotations

r"""Calculate RedStar Index v3 with Phase 2 historical intelligence.

Run from the RedStarDraft project root:
    python python\calculate_rsi_v3.py

Inputs:
    data/players_master.csv
    data/historical/historical_features_v2.csv

Output:
    outputs/redstar_rankings.csv

The historical model already combines production, trend, stability, breakout,
opportunity, usage, and regression. RSI therefore keeps history at one controlled
20% share instead of counting its component scores twice.
"""

from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parents[1]
INPUT = BASE / "data" / "players_master.csv"
HISTORICAL_INPUT = BASE / "data" / "historical" / "historical_features_v2.csv"
OUTPUT = BASE / "outputs" / "redstar_rankings.csv"
HISTORICAL_WEIGHT = 0.20


def minmax(series: pd.Series, neutral: float = 50.0) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    valid = values.dropna()
    if valid.empty or valid.max() == valid.min():
        return pd.Series(neutral, index=values.index, dtype=float)
    return (100 * (values - valid.min()) / (valid.max() - valid.min())).fillna(neutral)


def inverse_minmax(series: pd.Series) -> pd.Series:
    return 100 - minmax(series)


def normalize_name(value: object) -> str:
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.lower().replace("’", "'")
    text = re.sub(r"\b(jr|sr|ii|iii|iv)\.?\b", "", text)
    return re.sub(r"[^a-z0-9]+", "", text)


def age_curve_score(age: float, position: str) -> float:
    if pd.isna(age):
        return 50.0
    peak_ranges = {
        "RB": (22, 26), "WR": (23, 29), "TE": (25, 30),
        "QB": (26, 34), "K": (24, 38), "DST": (0, 99),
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
    return (minmax(target_share) * 0.60 + minmax(catch_rate) * 0.40).fillna(50.0)


def load_historical() -> pd.DataFrame:
    if not HISTORICAL_INPUT.exists():
        raise FileNotFoundError(
            "Run python\\analyze_historical_v2.py first. Missing:\n"
            f"{HISTORICAL_INPUT}"
        )

    historical = pd.read_csv(HISTORICAL_INPUT)
    required = {
        "player_name", "position", "seasons_played", "weighted_ppg",
        "trend_score", "stability_score", "breakout_score",
        "opportunity_score", "usage_score", "regression_score",
        "historical_score",
    }
    missing = sorted(required - set(historical.columns))
    if missing:
        raise ValueError(
            "historical_features_v2.csv is missing required columns: "
            + ", ".join(missing)
        )

    selected = sorted(required)
    if "historical_score_v1" in historical.columns:
        selected.append("historical_score_v1")
    historical = historical[selected].copy()
    historical["name_key"] = historical["player_name"].map(normalize_name)
    historical["position"] = historical["position"].astype(str).str.upper().str.strip()
    historical = historical.sort_values(
        ["name_key", "position", "seasons_played"], ascending=[True, True, False]
    ).drop_duplicates(["name_key", "position"], keep="first")
    return historical.drop(columns="player_name")


def main() -> None:
    if not INPUT.exists():
        raise FileNotFoundError(f"Run python\\import_players.py first. Missing:\n{INPUT}")

    df = pd.read_csv(INPUT)
    required = {
        "player_name", "position", "market_rank", "market_adp", "ecr_vs_adp",
        "upside_score", "bust_risk_score", "schedule_score", "situation_change",
        "injury_risk", "age", "targets", "receptions", "target_share",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError("players_master.csv is missing required columns: " + ", ".join(missing))

    numeric_columns = [
        "market_rank", "market_adp", "ecr_vs_adp", "upside_score",
        "bust_risk_score", "schedule_score", "situation_change", "injury_risk",
        "age", "targets", "receptions", "target_share",
    ]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["position"] = df["position"].astype(str).str.upper().str.strip()
    df["name_key"] = df["player_name"].map(normalize_name)
    df = df.merge(load_historical(), on=["name_key", "position"], how="left")

    df["market_quality_score"] = inverse_minmax(df["market_rank"])
    df["market_value_score"] = minmax(df["ecr_vs_adp"])
    df["health_score"] = 100 - df["injury_risk"].fillna(35).clip(0, 100)
    df["age_curve_score"] = df.apply(
        lambda row: age_curve_score(row["age"], row["position"]), axis=1
    )
    df["situation_score"] = (df["situation_change"].fillna(0).clip(-10, 10) + 10) * 5
    df["target_profile_score"] = target_profile(df)
    df["talent_upside_score"] = (
        df["upside_score"].fillna(50).clip(0, 100) * 0.65
        + (100 - df["bust_risk_score"].fillna(50).clip(0, 100)) * 0.35
    )

    df["forward_score"] = (
        df["market_quality_score"] * 0.48
        + df["talent_upside_score"] * 0.18
        + df["market_value_score"] * 0.12
        + df["situation_score"] * 0.08
        + df["health_score"] * 0.06
        + df["age_curve_score"] * 0.04
        + df["schedule_score"].fillna(50) * 0.04
    )

    # Unmatched players, especially rookies, retain the complete forward score.
    df["historical_data_available"] = df["historical_score"].notna()
    df["base_rsi"] = df["forward_score"]
    matched = df["historical_data_available"]
    df.loc[matched, "base_rsi"] = (
        df.loc[matched, "forward_score"] * (1 - HISTORICAL_WEIGHT)
        + df.loc[matched, "historical_score"].clip(0, 100) * HISTORICAL_WEIGHT
    )

    position_adjustment = {
        "RB": 5.0, "WR": 4.0, "TE": 0.0, "QB": -10.0, "DST": -32.0, "K": -36.0,
    }
    df["position_adjustment"] = df["position"].map(position_adjustment).fillna(0.0)
    df["rsi"] = (df["base_rsi"] + df["position_adjustment"]).clip(0, 100).round(2)
    df["redstar_rank"] = df["rsi"].rank(ascending=False, method="min").astype(int)
    df["value_over_market"] = (df["market_rank"] - df["redstar_rank"]).round(1)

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
        if row["historical_data_available"]:
            factors.update({
                "Historical profile": row["historical_score"],
                "Opportunity": row["opportunity_score"],
                "Usage": row["usage_score"],
                "Positive regression": row["regression_score"],
            })
        best = sorted(
            factors.items(),
            key=lambda item: item[1] if not pd.isna(item[1]) else -1,
            reverse=True,
        )[:2]
        return "; ".join(f"{name} {score:.0f}" for name, score in best)

    df["top_reasons"] = df.apply(reason, axis=1)
    df = df.drop(columns="name_key").sort_values(["redstar_rank", "market_adp"])

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)

    columns = [
        "redstar_rank", "player_name", "team", "position", "rsi",
        "market_rank", "market_adp", "historical_score", "opportunity_score",
        "usage_score", "regression_score", "value_over_market", "top_reasons",
    ]
    printable = [column for column in columns if column in df.columns]
    print(df[printable].head(50).to_string(index=False))
    print(f"\nHistorical matches: {int(matched.sum())} of {len(df)} players")
    print(f"Historical weight: {HISTORICAL_WEIGHT:.0%}")
    print("Historical model: production + trend + stability + breakout + opportunity + usage + regression")
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
