from __future__ import annotations

r"""Leakage-safe walk-forward RSI validation for RedStarDraft Phase 2.5.

Run from the RedStarDraft project root:
    python python\walk_forward_rsi.py

Optional explicit workbook path:
    python python\walk_forward_rsi.py --input path\to\workbook.xlsx

The test uses same-season preseason ADP plus only statistics from seasons before
the prediction year. With the 2023-2025 workbook, valid test seasons are 2024
and 2025. Current schedule, health, situation, and 2026 consensus inputs are
intentionally excluded because historical preseason snapshots are unavailable.
"""

from argparse import ArgumentParser
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data" / "backtesting"
OUTPUT_DIR = BASE / "outputs" / "backtesting" / "walk_forward"
DEFAULT_PATTERN = "redstar_adp_vs_final_ppr_2023_2025*.xlsx"
POSITIONS = {"QB", "RB", "WR", "TE"}
HISTORICAL_WEIGHT = 0.20
TOP_CUTS = (12, 24)
POSITION_ADJUSTMENT = {"RB": 5.0, "WR": 4.0, "TE": 0.0, "QB": -10.0}


def normalize_name(value: object) -> str:
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower().replace("’", "'")
    text = re.sub(r"\b(jr|sr|ii|iii|iv)\.?\b", "", text)
    return re.sub(r"[^a-z0-9]+", "", text)


def find_input(explicit: str | None) -> Path:
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Workbook not found: {path}")
        return path
    matches = sorted(DATA_DIR.glob(DEFAULT_PATTERN))
    if not matches:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        raise FileNotFoundError(
            "Historical ADP workbook not found. Copy it to:\n"
            f"{DATA_DIR}\n\nExpected filename pattern: {DEFAULT_PATTERN}"
        )
    if len(matches) > 1:
        raise ValueError("Multiple matching workbooks found; use --input to select one.")
    return matches[0]


def percentile(series: pd.Series, neutral: float = 50.0) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    valid = values.notna()
    result = pd.Series(neutral, index=series.index, dtype=float)
    if valid.sum() > 1:
        result.loc[valid] = values.loc[valid].rank(pct=True, method="average") * 100
    return result


def weighted_available(frame: pd.DataFrame, terms: list[tuple[str, float]]) -> pd.Series:
    numerator = pd.Series(0.0, index=frame.index)
    denominator = pd.Series(0.0, index=frame.index)
    for column, weight in terms:
        valid = frame[column].notna()
        numerator += frame[column].fillna(0) * weight
        denominator += valid.astype(float) * weight
    return numerator.div(denominator.replace(0, np.nan)).fillna(50.0)


def load_workbook(path: Path) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name="Player Data")
    aliases = {
        "Season": "season", "Player": "player_name", "Pos": "position",
        "Preseason Rank": "market_rank", "ADP": "market_adp",
        "Final PPR Points": "fantasy_points", "Games w/ Stats": "games",
        "Pass Yds": "pass_yards", "Pass TD": "pass_tds", "INT": "interceptions",
        "Rush Att": "carries", "Rush Yds": "rush_yards", "Rush TD": "rush_tds",
        "Rec": "receptions", "Targets": "targets", "Rec Yds": "rec_yards",
        "Rec TD": "rec_tds", "Match Status": "match_status",
    }
    data = raw.rename(columns=aliases).copy()
    required = {
        "season", "player_name", "position", "market_rank", "fantasy_points",
        "games", "pass_yards", "pass_tds", "interceptions", "carries",
        "rush_yards", "rush_tds", "receptions", "targets", "rec_yards", "rec_tds",
    }
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError("Player Data is missing: " + ", ".join(missing))
    numeric = required - {"player_name", "position"}
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data["position"] = data["position"].astype(str).str.upper().str.strip()
    data["name_key"] = data["player_name"].map(normalize_name)
    data = data[
        data["season"].notna() & data["position"].isin(POSITIONS)
        & data["name_key"].ne("")
    ].copy()
    data["season"] = data["season"].astype(int)
    data = data.sort_values(["season", "market_rank"]).drop_duplicates(
        ["season", "name_key", "position"], keep="first"
    )
    return data


def add_season_scores(data: pd.DataFrame) -> pd.DataFrame:
    scored = data.copy()
    games = scored["games"].replace(0, np.nan)
    scored["ppg"] = scored["fantasy_points"] / games
    for metric in (
        "pass_yards", "pass_tds", "interceptions", "carries", "rush_yards",
        "rush_tds", "receptions", "targets", "rec_yards", "rec_tds",
    ):
        scored[f"{metric}_pg"] = scored[metric] / games
    percentile_metrics = [
        "ppg", "pass_yards_pg", "pass_tds_pg", "carries_pg", "rush_yards_pg",
        "rush_tds_pg", "receptions_pg", "targets_pg", "rec_yards_pg", "rec_tds_pg",
    ]
    for metric in percentile_metrics:
        scored[f"{metric}_pct"] = scored.groupby(["season", "position"])[metric].transform(percentile)
    scored["interception_pct"] = scored.groupby(["season", "position"])["interceptions_pg"].transform(
        lambda s: 100 - percentile(s)
    )
    scored["opportunity_season"] = 50.0
    scored["usage_season"] = 50.0
    recipes = {
        "QB": ([('pass_yards_pg_pct', .75), ('carries_pg_pct', .25)],
               [('pass_tds_pg_pct', .45), ('pass_yards_pg_pct', .35), ('interception_pct', .20)]),
        "RB": ([('carries_pg_pct', .65), ('targets_pg_pct', .35)],
               [('carries_pg_pct', .45), ('targets_pg_pct', .35), ('receptions_pg_pct', .20)]),
        "WR": ([('targets_pg_pct', .70), ('rec_yards_pg_pct', .30)],
               [('targets_pg_pct', .45), ('receptions_pg_pct', .30), ('rec_yards_pg_pct', .25)]),
        "TE": ([('targets_pg_pct', .75), ('receptions_pg_pct', .25)],
               [('targets_pg_pct', .45), ('receptions_pg_pct', .35), ('rec_yards_pg_pct', .20)]),
    }
    for position, (opp, usage) in recipes.items():
        mask = scored["position"].eq(position)
        scored.loc[mask, "opportunity_season"] = weighted_available(scored.loc[mask], opp)
        scored.loc[mask, "usage_season"] = weighted_available(scored.loc[mask], usage)
    scored["regression_season"] = (
        50 + (.60 * scored["opportunity_season"] + .40 * scored["usage_season"] - scored["ppg_pct"])
    ).clip(0, 100)
    return scored


def historical_features(prior: pd.DataFrame, target_year: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (name_key, position), group in prior.groupby(["name_key", "position"], sort=False):
        group = group.sort_values("season")
        latest = group.iloc[-1]
        recency = np.power(0.72, target_year - 1 - group["season"])
        reliability = min(1.0, float(group["games"].fillna(0).sum()) / 32.0)

        def avg(column: str) -> float:
            values = group[column]
            valid = values.notna()
            return float(np.average(values[valid], weights=recency[valid])) if valid.any() else 50.0

        production = avg("ppg_pct")
        opportunity = avg("opportunity_season")
        usage = avg("usage_season")
        regression = 50 + (float(latest["regression_season"]) - 50) * reliability
        if len(group) >= 2:
            trend = 50 + np.clip(float(group.iloc[-1]["ppg_pct"] - group.iloc[-2]["ppg_pct"]), -50, 50)
            stability = max(0.0, 100.0 - float(group["ppg_pct"].std(ddof=0)) * 2)
        else:
            trend = stability = 50.0
        breakout = float(max(group["ppg_pct"].max(), latest["opportunity_season"]))
        history = (
            production * .30 + trend * .15 + stability * .15 + breakout * .10
            + opportunity * .12 + usage * .10 + regression * .08
        )
        history = 50 + (history - 50) * reliability
        rows.append({
            "name_key": name_key, "position": position,
            "historical_score": history, "production_score": production,
            "trend_score": trend, "stability_score": stability,
            "breakout_score": breakout, "opportunity_score": opportunity,
            "usage_score": usage, "regression_score": regression,
            "prior_seasons": len(group), "prior_games": group["games"].fillna(0).sum(),
        })
    return pd.DataFrame(rows)


def predict_season(all_data: pd.DataFrame, year: int) -> pd.DataFrame:
    target = all_data[all_data["season"].eq(year)].copy()
    prior = all_data[all_data["season"].lt(year)].copy()
    features = historical_features(prior, year)
    target = target.merge(features, on=["name_key", "position"], how="left")
    target["historical_match"] = target["historical_score"].notna()
    target["market_score"] = 100 - percentile(target["market_rank"]) + 100 / len(target)
    target["rsi"] = target["market_score"]
    matched = target["historical_match"]
    target.loc[matched, "rsi"] = (
        target.loc[matched, "market_score"] * (1 - HISTORICAL_WEIGHT)
        + target.loc[matched, "historical_score"] * HISTORICAL_WEIGHT
    )
    target["rsi"] = target["rsi"] + target["position"].map(POSITION_ADJUSTMENT).fillna(0)
    target["rsi_rank"] = target["rsi"].rank(ascending=False, method="min")
    target["actual_rank"] = target["fantasy_points"].rank(ascending=False, method="min")
    target["actual_position_rank"] = target.groupby("position")["fantasy_points"].rank(
        ascending=False, method="min"
    )
    target["player_key"] = target["season"].astype(str) + ":" + target["position"] + ":" + target["name_key"]
    return target


def spearman(predicted: pd.Series, actual: pd.Series) -> float:
    valid = predicted.notna() & actual.notna()
    return float(predicted[valid].rank().corr(actual[valid].rank())) if valid.sum() >= 2 else np.nan


def mae(predicted: pd.Series, actual: pd.Series) -> float:
    valid = predicted.notna() & actual.notna()
    return float((predicted[valid] - actual[valid]).abs().mean()) if valid.any() else np.nan


def top_hit(frame: pd.DataFrame, prediction: str, cutoff: int) -> float:
    n = min(cutoff, len(frame))
    predicted = set(frame.nsmallest(n, prediction)["player_key"])
    actual = set(frame.nsmallest(n, "actual_rank")["player_key"])
    return len(predicted & actual) / n if n else np.nan


def evaluate(frame: pd.DataFrame, season: object, position: str = "ALL") -> dict[str, object]:
    row: dict[str, object] = {
        "season": season, "position": position, "players": len(frame),
        "historical_matches": int(frame["historical_match"].sum()),
        "market_spearman": spearman(frame["market_rank"], frame["actual_rank"]),
        "rsi_spearman": spearman(frame["rsi_rank"], frame["actual_rank"]),
        "market_rank_mae": mae(frame["market_rank"], frame["actual_rank"]),
        "rsi_rank_mae": mae(frame["rsi_rank"], frame["actual_rank"]),
    }
    row["spearman_edge"] = row["rsi_spearman"] - row["market_spearman"]
    row["mae_edge"] = row["market_rank_mae"] - row["rsi_rank_mae"]
    for cutoff in TOP_CUTS:
        market_hit = top_hit(frame, "market_rank", cutoff)
        rsi_hit = top_hit(frame, "rsi_rank", cutoff)
        row[f"market_top{cutoff}_hit_rate"] = market_hit
        row[f"rsi_top{cutoff}_hit_rate"] = rsi_hit
        row[f"top{cutoff}_edge"] = rsi_hit - market_hit
    return row


def build_reports(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = pd.DataFrame([
        evaluate(group, season) for season, group in predictions.groupby("season", sort=True)
    ])
    position_rows = []
    for (season, position), group in predictions.groupby(["season", "position"], sort=True):
        local = group.copy()
        local["market_rank"] = local["market_rank"].rank(method="min")
        local["rsi_rank"] = local["rsi_rank"].rank(method="min")
        local["actual_rank"] = local["actual_position_rank"]
        position_rows.append(evaluate(local, season, position))
    return summary, pd.DataFrame(position_rows)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="Path to historical ADP/results workbook")
    args = parser.parse_args()
    path = find_input(args.input)
    data = add_season_scores(load_workbook(path))
    seasons = sorted(data["season"].unique())
    test_seasons = [year for year in seasons if (data["season"] < year).any()]
    if not test_seasons:
        raise ValueError("At least two seasons are required for walk-forward testing.")
    predictions = pd.concat([predict_season(data, year) for year in test_seasons], ignore_index=True)
    summary, position_summary = build_reports(predictions)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(OUTPUT_DIR / "walk_forward_summary.csv", index=False)
    position_summary.round(4).to_csv(OUTPUT_DIR / "walk_forward_position_summary.csv", index=False)
    predictions.drop(columns="name_key").sort_values(["season", "rsi_rank"]).round(4).to_csv(
        OUTPUT_DIR / "walk_forward_player_results.csv", index=False
    )
    print("\nRedStarDraft Phase 2.5: leakage-safe walk-forward RSI")
    print(f"Workbook: {path.name}")
    print(f"Test seasons: {', '.join(map(str, test_seasons))}")
    print(f"Historical weight: {HISTORICAL_WEIGHT:.0%}")
    print("\nRSI versus market")
    for _, row in summary.iterrows():
        print(
            f"{int(row['season'])}: RSI Spearman {row['rsi_spearman']:.3f} vs market {row['market_spearman']:.3f} "
            f"(edge {row['spearman_edge']:+.3f}) | RSI MAE {row['rsi_rank_mae']:.2f} vs market "
            f"{row['market_rank_mae']:.2f} (edge {row['mae_edge']:+.2f}) | "
            f"Top-12 {row['rsi_top12_hit_rate']:.1%} | Top-24 {row['rsi_top24_hit_rate']:.1%}"
        )
    print(f"\nSaved reports: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
