from __future__ import annotations

"""Build player-level historical features from nflverse seasonal stats.

Run from the RedStarDraft project root:
    python python\analyze_historical.py

Input:
    data/historical/player_stats_2023.csv
    data/historical/player_stats_2024.csv
    data/historical/player_stats_2025.csv

Output:
    data/historical/historical_features.csv
"""

from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parents[1]
INPUT_DIR = BASE / "data" / "historical"
OUTPUT = INPUT_DIR / "historical_features.csv"
YEARS = (2023, 2024, 2025)
FANTASY_POSITIONS = {"QB", "RB", "WR", "TE"}


def first_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    lookup = {str(column).lower(): str(column) for column in df.columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


def normalized_name(value: object) -> str:
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(char for char in text if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9]", "", text.lower())


def percentile_score(series: pd.Series, neutral: float = 50.0) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()
    if len(valid) < 2 or valid.nunique() < 2:
        return pd.Series(neutral, index=series.index, dtype=float)
    return numeric.rank(method="average", pct=True).mul(100).fillna(neutral)


def load_season(year: int) -> pd.DataFrame:
    path = INPUT_DIR / f"player_stats_{year}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}\nRun python\\download_historical_data.py first."
        )

    raw = pd.read_csv(path, low_memory=False)
    if raw.empty:
        raise ValueError(f"{path.name} contains no rows.")

    id_col = first_column(raw, ("player_id", "gsis_id", "id"))
    name_col = first_column(
        raw,
        ("player_display_name", "player_name", "name", "full_name"),
    )
    position_col = first_column(raw, ("position", "fantasy_position", "pos"))
    team_col = first_column(raw, ("recent_team", "team", "team_abbr"))
    games_col = first_column(raw, ("games", "games_played", "g"))
    ppr_col = first_column(raw, ("fantasy_points_ppr", "ppr_points"))
    points_col = first_column(raw, ("fantasy_points", "standard_points"))

    missing = []
    if not name_col:
        missing.append("player name")
    if not position_col:
        missing.append("position")
    if not games_col:
        missing.append("games")
    if not ppr_col and not points_col:
        missing.append("fantasy_points_ppr/fantasy_points")
    if missing:
        raise ValueError(
            f"{path.name} is missing required data: {', '.join(missing)}.\n"
            f"Available columns: {', '.join(map(str, raw.columns))}"
        )

    frame = pd.DataFrame(index=raw.index)
    frame["player_name"] = raw[name_col].astype("string").str.strip()
    frame["normalized_name"] = frame["player_name"].map(normalized_name)
    frame["position"] = raw[position_col].astype("string").str.upper().str.strip()
    frame["team"] = (
        raw[team_col].astype("string").str.upper().str.strip()
        if team_col
        else pd.Series(pd.NA, index=raw.index, dtype="string")
    )
    frame["games"] = pd.to_numeric(raw[games_col], errors="coerce").fillna(0)
    frame["fantasy_points_ppr"] = pd.to_numeric(
        raw[ppr_col] if ppr_col else raw[points_col], errors="coerce"
    )
    frame["player_id"] = (
        raw[id_col].astype("string").str.strip()
        if id_col
        else pd.Series(pd.NA, index=raw.index, dtype="string")
    )
    frame["season"] = year

    frame = frame[
        frame["position"].isin(FANTASY_POSITIONS)
        & frame["normalized_name"].ne("")
        & frame["fantasy_points_ppr"].notna()
    ].copy()

    # Regular/postseason or team splits can produce duplicate player rows.
    # Prefer a stable ID, but retain a name-based fallback for unmatched imports.
    frame["identity"] = frame["player_id"].mask(
        frame["player_id"].isna() | frame["player_id"].isin(["", "<NA>"]),
        "name:" + frame["normalized_name"],
    )
    grouped = frame.groupby(["identity", "season"], as_index=False).agg(
        player_id=("player_id", "first"),
        player_name=("player_name", "first"),
        normalized_name=("normalized_name", "first"),
        position=("position", "first"),
        team=("team", "last"),
        games=("games", "max"),
        fantasy_points_ppr=("fantasy_points_ppr", "max"),
    )
    grouped["ppg"] = grouped["fantasy_points_ppr"] / grouped["games"].replace(0, np.nan)
    return grouped


def calculate_features(long: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []

    for identity, group in long.groupby("identity", sort=False):
        group = group.sort_values("season")
        ppg_by_year = group.set_index("season")["ppg"]
        games_by_year = group.set_index("season")["games"]
        valid = group.dropna(subset=["ppg"])

        latest = group.iloc[-1]
        ppg_values = valid["ppg"].to_numpy(dtype=float)
        seasons = valid["season"].to_numpy(dtype=float)
        slope = float(np.polyfit(seasons, ppg_values, 1)[0]) if len(valid) >= 2 else np.nan
        mean_ppg = float(np.mean(ppg_values)) if len(ppg_values) else np.nan
        ppg_std = float(np.std(ppg_values, ddof=0)) if len(ppg_values) >= 2 else np.nan
        coefficient_variation = (
            ppg_std / abs(mean_ppg)
            if pd.notna(ppg_std) and pd.notna(mean_ppg) and abs(mean_ppg) > 0.01
            else np.nan
        )
        prior = ppg_values[:-1]
        breakout_delta = (
            float(ppg_values[-1] - np.mean(prior))
            if len(ppg_values) >= 2
            else np.nan
        )

        record: dict[str, object] = {
            "player_id": latest["player_id"],
            "player_name": latest["player_name"],
            "normalized_name": latest["normalized_name"],
            "position": latest["position"],
            "current_team": latest["team"],
            "seasons_played": len(valid),
            "career_games_sample": float(valid["games"].sum()),
            "weighted_ppg": (
                float(np.average(ppg_values, weights=valid["games"].clip(lower=1)))
                if len(valid)
                else np.nan
            ),
            "ppg_trend": slope,
            "ppg_volatility": ppg_std,
            "coefficient_variation": coefficient_variation,
            "breakout_delta": breakout_delta,
        }
        for year in YEARS:
            record[f"games_{year}"] = games_by_year.get(year, np.nan)
            record[f"ppg_{year}"] = ppg_by_year.get(year, np.nan)
        records.append(record)

    features = pd.DataFrame(records)
    if features.empty:
        raise ValueError("No QB, RB, WR, or TE rows were found in the historical files.")

    # Compare players within their positions so QB scoring does not distort RB/WR/TE.
    features["production_score"] = features.groupby("position")["weighted_ppg"].transform(
        percentile_score
    )
    features["trend_score_raw"] = features.groupby("position")["ppg_trend"].transform(
        percentile_score
    )
    features["stability_score_raw"] = features.groupby("position")[
        "coefficient_variation"
    ].transform(lambda series: percentile_score(-series))
    features["breakout_score_raw"] = features.groupby("position")["breakout_delta"].transform(
        percentile_score
    )

    # Shrink small samples toward neutral instead of treating a rookie season
    # as equally reliable as three complete seasons.
    season_reliability = (features["seasons_played"] / len(YEARS)).clip(0, 1)
    game_reliability = (features["career_games_sample"] / 36).clip(0, 1)
    reliability = (season_reliability * game_reliability).pow(0.5)
    features["sample_reliability"] = reliability.mul(100)

    def shrink(column: str) -> pd.Series:
        return 50 + (features[column].fillna(50) - 50) * reliability

    features["trend_score"] = shrink("trend_score_raw")
    features["stability_score"] = shrink("stability_score_raw")
    features["breakout_score"] = shrink("breakout_score_raw")
    features["historical_score"] = (
        features["production_score"] * 0.40
        + features["trend_score"] * 0.25
        + features["stability_score"] * 0.20
        + features["breakout_score"] * 0.15
    )

    output_columns = [
        "player_id", "player_name", "normalized_name", "position", "current_team",
        "seasons_played", "career_games_sample", "sample_reliability",
        *[item for year in YEARS for item in (f"games_{year}", f"ppg_{year}")],
        "weighted_ppg", "ppg_trend", "ppg_volatility", "breakout_delta",
        "production_score", "trend_score", "stability_score", "breakout_score",
        "historical_score",
    ]
    features = features[output_columns].copy()
    numeric_columns = features.select_dtypes(include="number").columns
    features[numeric_columns] = features[numeric_columns].round(2)
    return features.sort_values(["historical_score", "weighted_ppg"], ascending=False)


def main() -> None:
    seasons = [load_season(year) for year in YEARS]
    long = pd.concat(seasons, ignore_index=True)
    features = calculate_features(long)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(OUTPUT, index=False)

    print(
        features[
            [
                "player_name", "position", "seasons_played", "weighted_ppg",
                "trend_score", "stability_score", "breakout_score", "historical_score",
            ]
        ].head(30).to_string(index=False)
    )
    print(f"\nPlayers analyzed: {len(features):,}")
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
