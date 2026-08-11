from __future__ import annotations

r"""Backtest historical RedStar rankings against a market baseline.

Run from the RedStarDraft project root:
    python python\backtest_rsi.py

Input:
    data/backtesting/backtest_input.csv

Required columns:
    season, player_name, position, rsi_rank, market_rank,
    actual_fantasy_points

Each row must represent information frozen before the listed season plus that
season's final result. Do not use rankings or features calculated after the
season began. Evaluation uses only paired rows where RSI, market, and actual
results are all present, so the comparison is apples-to-apples.

Outputs:
    outputs/backtesting/summary.csv
    outputs/backtesting/position_summary.csv
    outputs/backtesting/player_results.csv
"""

from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parents[1]
INPUT = BASE / "data" / "backtesting" / "backtest_input.csv"
OUTPUT_DIR = BASE / "outputs" / "backtesting"
TOP_CUTS = (12, 24)
POSITIONS = {"QB", "RB", "WR", "TE"}


def normalize_name(value: object) -> str:
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.lower().replace("’", "'")
    text = re.sub(r"\b(jr|sr|ii|iii|iv)\.?\b", "", text)
    return re.sub(r"[^a-z0-9]+", "", text)


def create_template() -> None:
    INPUT.parent.mkdir(parents=True, exist_ok=True)
    template = pd.DataFrame(columns=[
        "season", "player_name", "position", "rsi_rank", "market_rank",
        "actual_fantasy_points",
    ])
    template.to_csv(INPUT, index=False)


def dense_rank_desc(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce").rank(
        ascending=False, method="min"
    )


def rank_correlation(predicted: pd.Series, actual_rank: pd.Series) -> float:
    valid = predicted.notna() & actual_rank.notna()
    if valid.sum() < 2:
        return np.nan
    # Spearman correlation is Pearson correlation of the two rank vectors.
    return float(predicted[valid].rank().corr(actual_rank[valid].rank()))


def mean_absolute_rank_error(predicted: pd.Series, actual_rank: pd.Series) -> float:
    valid = predicted.notna() & actual_rank.notna()
    if not valid.any():
        return np.nan
    return float((predicted[valid] - actual_rank[valid]).abs().mean())


def top_hit_rate(frame: pd.DataFrame, prediction: str, cutoff: int) -> float:
    """Share of the actual top-N players captured by a model's top N."""
    n = min(cutoff, len(frame))
    if n == 0:
        return np.nan
    predicted_ids = set(frame.nsmallest(n, prediction)["player_key"])
    actual_ids = set(frame.nsmallest(n, "actual_rank")["player_key"])
    return len(predicted_ids & actual_ids) / n


def evaluate(frame: pd.DataFrame, label: str, season: object = "ALL") -> dict[str, object]:
    row: dict[str, object] = {
        "season": season,
        "position": label,
        "players": len(frame),
        "rsi_spearman": rank_correlation(frame["rsi_rank"], frame["actual_rank"]),
        "market_spearman": rank_correlation(frame["market_rank"], frame["actual_rank"]),
        "rsi_mae": mean_absolute_rank_error(frame["rsi_rank"], frame["actual_rank"]),
        "market_mae": mean_absolute_rank_error(frame["market_rank"], frame["actual_rank"]),
    }
    row["spearman_edge"] = row["rsi_spearman"] - row["market_spearman"]
    row["mae_edge"] = row["market_mae"] - row["rsi_mae"]
    for cutoff in TOP_CUTS:
        rsi_hit = top_hit_rate(frame, "rsi_rank", cutoff)
        market_hit = top_hit_rate(frame, "market_rank", cutoff)
        row[f"rsi_top{cutoff}_hit_rate"] = rsi_hit
        row[f"market_top{cutoff}_hit_rate"] = market_hit
        row[f"top{cutoff}_edge"] = rsi_hit - market_hit
    return row


def load_input() -> tuple[pd.DataFrame, dict[str, int]]:
    if not INPUT.exists():
        create_template()
        raise FileNotFoundError(
            "Created the backtest template. Add preseason RSI/market snapshots "
            f"and final results to:\n{INPUT}"
        )

    raw = pd.read_csv(INPUT)
    required = {
        "season", "player_name", "position", "rsi_rank", "market_rank",
        "actual_fantasy_points",
    }
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError("backtest_input.csv is missing: " + ", ".join(missing))

    original_rows = len(raw)
    raw["season"] = pd.to_numeric(raw["season"], errors="coerce")
    raw["position"] = raw["position"].astype(str).str.upper().str.strip()
    raw["name_key"] = raw["player_name"].map(normalize_name)
    for column in ("rsi_rank", "market_rank", "actual_fantasy_points"):
        raw[column] = pd.to_numeric(raw[column], errors="coerce")

    usable_identity = (
        raw["season"].notna() & raw["name_key"].ne("")
        & raw["position"].isin(POSITIONS)
    )
    identity_rows = int(usable_identity.sum())
    data = raw.loc[usable_identity].copy()
    duplicate_mask = data.duplicated(["season", "name_key", "position"], keep=False)
    duplicate_rows = int(duplicate_mask.sum())
    if duplicate_rows:
        examples = data.loc[duplicate_mask, ["season", "player_name", "position"]]
        raise ValueError(
            "Duplicate season/player/position rows found:\n"
            + examples.head(10).to_string(index=False)
        )

    complete = data[["rsi_rank", "market_rank", "actual_fantasy_points"]].notna().all(axis=1)
    paired = data.loc[complete].copy()
    paired["season"] = paired["season"].astype(int)
    paired["player_key"] = (
        paired["season"].astype(str) + ":" + paired["position"] + ":" + paired["name_key"]
    )
    paired["actual_rank"] = paired.groupby("season")["actual_fantasy_points"].transform(
        dense_rank_desc
    )
    paired["actual_position_rank"] = paired.groupby(
        ["season", "position"]
    )["actual_fantasy_points"].transform(dense_rank_desc)

    coverage = {
        "original_rows": original_rows,
        "valid_identity_rows": identity_rows,
        "paired_rows": len(paired),
        "excluded_incomplete_rows": identity_rows - len(paired),
        "duplicate_rows": duplicate_rows,
    }
    if paired.empty:
        raise ValueError("No complete paired RSI/market/outcome rows were found.")
    return paired, coverage


def round_report(frame: pd.DataFrame) -> pd.DataFrame:
    numeric = frame.select_dtypes(include="number").columns
    frame[numeric] = frame[numeric].round(4)
    return frame


def main() -> None:
    players, coverage = load_input()
    summary_rows = [evaluate(group, "ALL", season) for season, group in players.groupby("season")]
    summary_rows.append(evaluate(players, "ALL", "ALL"))
    summary = round_report(pd.DataFrame(summary_rows))

    position_rows: list[dict[str, object]] = []
    for (season, position), group in players.groupby(["season", "position"]):
        position_frame = group.copy()
        position_frame["rsi_rank"] = position_frame["rsi_rank"].rank(method="min")
        position_frame["market_rank"] = position_frame["market_rank"].rank(method="min")
        position_frame["actual_rank"] = position_frame["actual_position_rank"]
        position_rows.append(evaluate(position_frame, position, season))
    position_summary = round_report(pd.DataFrame(position_rows))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT_DIR / "summary.csv", index=False)
    position_summary.to_csv(OUTPUT_DIR / "position_summary.csv", index=False)
    players.drop(columns="name_key").sort_values(
        ["season", "actual_rank"]
    ).to_csv(OUTPUT_DIR / "player_results.csv", index=False)

    overall = summary.iloc[-1]
    coverage_pct = coverage["paired_rows"] / max(coverage["valid_identity_rows"], 1)
    print("\nRedStarDraft historical backtest")
    print(f"Seasons: {', '.join(map(str, sorted(players['season'].unique())))}")
    print(f"Paired players: {coverage['paired_rows']:,} / {coverage['valid_identity_rows']:,} ({coverage_pct:.1%})")
    print(f"Excluded incomplete rows: {coverage['excluded_incomplete_rows']:,}")
    print("\nOverall comparison (positive edge favors RSI)")
    print(f"Spearman: RSI {overall['rsi_spearman']:.3f} | Market {overall['market_spearman']:.3f} | Edge {overall['spearman_edge']:+.3f}")
    print(f"Rank MAE: RSI {overall['rsi_mae']:.2f} | Market {overall['market_mae']:.2f} | Edge {overall['mae_edge']:+.2f}")
    for cutoff in TOP_CUTS:
        print(
            f"Top-{cutoff} hit rate: RSI {overall[f'rsi_top{cutoff}_hit_rate']:.1%} | "
            f"Market {overall[f'market_top{cutoff}_hit_rate']:.1%} | "
            f"Edge {overall[f'top{cutoff}_edge']:+.1%}"
        )
    print(f"\nSaved reports: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
