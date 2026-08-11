from __future__ import annotations

"""Build RedStarDraft historical features with opportunity, usage, and regression.

Run from the RedStarDraft project root:
    python python\analyze_historical_v2.py

Requires analyze_historical.py beside this file. The working v1 output is not
overwritten; this script writes historical_features_v2.csv.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

import analyze_historical as v1


BASE = Path(__file__).resolve().parents[1]
INPUT_DIR = BASE / "data" / "historical"
OUTPUT = INPUT_DIR / "historical_features_v2.csv"
YEARS = v1.YEARS


ALIASES: dict[str, tuple[str, ...]] = {
    "attempts": ("attempts", "passing_attempts", "pass_attempts"),
    "carries": ("carries", "rushing_attempts", "rush_attempts"),
    "targets": ("targets", "receiving_targets"),
    "receptions": ("receptions",),
    "target_share": ("target_share", "tgt_share"),
    "air_yards_share": ("air_yards_share", "ay_share"),
    "wopr": ("wopr",),
    "passing_yards": ("passing_yards", "pass_yards"),
    "rushing_yards": ("rushing_yards", "rush_yards"),
    "receiving_yards": ("receiving_yards", "rec_yards"),
    "passing_tds": ("passing_tds", "passing_touchdowns", "pass_tds"),
    "rushing_tds": ("rushing_tds", "rushing_touchdowns", "rush_tds"),
    "receiving_tds": ("receiving_tds", "receiving_touchdowns", "rec_tds"),
    "interceptions": ("interceptions", "passing_interceptions"),
}


def _numeric(raw: pd.DataFrame, metric: str) -> pd.Series:
    column = v1.first_column(raw, ALIASES[metric])
    if column is None:
        return pd.Series(np.nan, index=raw.index, dtype=float)
    return pd.to_numeric(raw[column], errors="coerce")


def load_season(year: int) -> tuple[pd.DataFrame, set[str]]:
    """Load v1 production data and attach every usable volume/share metric."""
    base = v1.load_season(year)
    path = INPUT_DIR / f"player_stats_{year}.csv"
    raw = pd.read_csv(path, low_memory=False)

    id_col = v1.first_column(raw, ("player_id", "gsis_id", "id"))
    name_col = v1.first_column(
        raw, ("player_display_name", "player_name", "name", "full_name")
    )
    position_col = v1.first_column(raw, ("position", "fantasy_position", "pos"))
    if name_col is None or position_col is None:
        raise ValueError(f"{path.name} lacks player name or position data.")

    extra = pd.DataFrame(index=raw.index)
    extra["normalized_name"] = raw[name_col].map(v1.normalized_name)
    extra["position"] = raw[position_col].astype("string").str.upper().str.strip()
    ids = (
        raw[id_col].astype("string").str.strip()
        if id_col
        else pd.Series(pd.NA, index=raw.index, dtype="string")
    )
    extra["identity"] = ids.mask(
        ids.isna() | ids.isin(["", "<NA>"]), "name:" + extra["normalized_name"]
    )

    available: set[str] = set()
    for metric, aliases in ALIASES.items():
        if v1.first_column(raw, aliases):
            available.add(metric)
        extra[metric] = _numeric(raw, metric)

    extra = extra[
        extra["position"].isin(v1.FANTASY_POSITIONS)
        & extra["normalized_name"].ne("")
    ]
    # Seasonal nflverse files normally contain one row per player. max avoids
    # double-counting if an import also includes a duplicate split row.
    extra = extra.groupby("identity", as_index=False).agg(
        {metric: "max" for metric in ALIASES}
    )
    return base.merge(extra, on="identity", how="left"), available


def _position_percentile(
    frame: pd.DataFrame, column: str, *, invert: bool = False
) -> pd.Series:
    values = -frame[column] if invert else frame[column]
    return frame.assign(_value=values).groupby(["season", "position"])[
        "_value"
    ].transform(v1.percentile_score)


def score_season_usage(long: pd.DataFrame) -> pd.DataFrame:
    """Create comparable 0-100 opportunity/usage scores within season/position."""
    scored = long.copy()
    games = scored["games"].replace(0, np.nan)
    for metric in ("attempts", "carries", "targets", "receptions"):
        scored[f"{metric}_pg"] = scored[metric] / games

    for metric in (
        "attempts_pg", "carries_pg", "targets_pg", "receptions_pg",
        "target_share", "air_yards_share", "wopr",
    ):
        scored[f"{metric}_pct"] = _position_percentile(scored, metric)

    scored["opportunity_score_season"] = 50.0
    scored["usage_score_season"] = 50.0

    recipes = {
        "QB": {
            "opportunity": [("attempts_pg_pct", .75), ("carries_pg_pct", .25)],
            "usage": [("attempts_pg_pct", .55), ("carries_pg_pct", .45)],
        },
        "RB": {
            "opportunity": [("carries_pg_pct", .65), ("targets_pg_pct", .35)],
            "usage": [("carries_pg_pct", .45), ("targets_pg_pct", .35),
                      ("receptions_pg_pct", .20)],
        },
        "WR": {
            "opportunity": [("targets_pg_pct", .70), ("air_yards_share_pct", .30)],
            "usage": [("target_share_pct", .45), ("air_yards_share_pct", .30),
                      ("wopr_pct", .25)],
        },
        "TE": {
            "opportunity": [("targets_pg_pct", .75), ("receptions_pg_pct", .25)],
            "usage": [("target_share_pct", .55), ("targets_pg_pct", .25),
                      ("wopr_pct", .20)],
        },
    }

    def weighted_available(rows: pd.DataFrame, terms: list[tuple[str, float]]) -> pd.Series:
        numerator = pd.Series(0.0, index=rows.index)
        denominator = pd.Series(0.0, index=rows.index)
        for column, weight in terms:
            valid = rows[column].notna()
            numerator = numerator.add(rows[column].fillna(0) * weight)
            denominator = denominator.add(valid.astype(float) * weight)
        return numerator.div(denominator.replace(0, np.nan)).fillna(50)

    for position, recipe in recipes.items():
        mask = scored["position"].eq(position)
        scored.loc[mask, "opportunity_score_season"] = weighted_available(
            scored.loc[mask], recipe["opportunity"]
        )
        scored.loc[mask, "usage_score_season"] = weighted_available(
            scored.loc[mask], recipe["usage"]
        )
    return scored


def _weighted(values: pd.Series, games: pd.Series, seasons: pd.Series) -> float:
    valid = values.notna()
    if not valid.any():
        return 50.0
    recency = seasons.map({2023: 1.0, 2024: 1.35, 2025: 1.75}).fillna(1.0)
    weights = games.clip(lower=1).pow(.5) * recency
    return float(np.average(values[valid], weights=weights[valid]))


def calculate_features(long: pd.DataFrame) -> pd.DataFrame:
    base = v1.calculate_features(long)
    scored = score_season_usage(long)
    records: list[dict[str, float | str]] = []

    for identity, group in scored.groupby("identity", sort=False):
        group = group.sort_values("season")
        latest = group.iloc[-1]
        opportunity = _weighted(
            group["opportunity_score_season"], group["games"], group["season"]
        )
        usage = _weighted(group["usage_score_season"], group["games"], group["season"])

        # Directional mean-reversion signal. High opportunity relative to actual
        # PPG suggests positive regression; production outrunning usage suggests
        # negative regression. Shrink it by sample reliability later.
        latest_peer_ppg = v1.percentile_score(
            scored[(scored["season"] == latest["season"])
                   & (scored["position"] == latest["position"])]["ppg"]
        )
        peer_rows = scored[(scored["season"] == latest["season"])
                           & (scored["position"] == latest["position"])]
        latest_ppg_pct = float(
            latest_peer_ppg.loc[peer_rows.index[peer_rows["identity"].eq(identity)][0]]
        )
        latest_input = .6 * float(latest["opportunity_score_season"]) + .4 * float(
            latest["usage_score_season"]
        )
        signal = float(np.clip(latest_input - latest_ppg_pct, -50, 50))
        records.append({
            "identity": identity,
            "opportunity_score_raw": opportunity,
            "usage_score_raw": usage,
            "regression_signal": signal,
            "regression_score_raw": 50 + signal,
        })

    additions = pd.DataFrame(records)
    identity_map = scored[["identity", "normalized_name", "position"]].drop_duplicates(
        "identity", keep="last"
    )
    additions = additions.merge(identity_map, on="identity", how="left")
    features = base.merge(
        additions.drop(columns=["identity"]), on=["normalized_name", "position"], how="left"
    )

    reliability = features["sample_reliability"].fillna(0).div(100).clip(0, 1)
    for raw, final in (
        ("opportunity_score_raw", "opportunity_score"),
        ("usage_score_raw", "usage_score"),
        ("regression_score_raw", "regression_score"),
    ):
        features[final] = 50 + (features[raw].fillna(50) - 50) * reliability

    # Phase 2 composite: production remains the anchor while new model signals
    # receive a controlled 30% share.
    features["historical_score_v1"] = features["historical_score"]
    features["historical_score"] = (
        features["production_score"] * .30
        + features["trend_score"] * .15
        + features["stability_score"] * .15
        + features["breakout_score"] * .10
        + features["opportunity_score"] * .12
        + features["usage_score"] * .10
        + features["regression_score"] * .08
    )

    drop = ["opportunity_score_raw", "usage_score_raw", "regression_score_raw"]
    features = features.drop(columns=drop)
    numeric = features.select_dtypes(include="number").columns
    features[numeric] = features[numeric].round(2)
    return features.sort_values(["historical_score", "weighted_ppg"], ascending=False)


def main() -> None:
    loaded = [load_season(year) for year in YEARS]
    long = pd.concat([item[0] for item in loaded], ignore_index=True)
    available = set.intersection(*(item[1] for item in loaded))
    features = calculate_features(long)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(OUTPUT, index=False)

    columns = [
        "player_name", "position", "weighted_ppg", "opportunity_score",
        "usage_score", "regression_score", "historical_score",
    ]
    print(features[columns].head(30).to_string(index=False))
    print(f"\nPlayers analyzed: {len(features):,}")
    print("Metrics found in all seasons: " + ", ".join(sorted(available)))
    missing = sorted(set(ALIASES) - available)
    if missing:
        warnings.warn("Optional metrics unavailable in one or more seasons: " + ", ".join(missing))
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
