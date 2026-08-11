from __future__ import annotations

r"""Validate historical market ADP and, when available, compare walk-forward RSI.

Run from the RedStarDraft project root:
    python python\backtest_rsi_v2.py

Put the historical workbook in data/backtesting, or pass its path explicitly:
    python python\backtest_rsi_v2.py --input path\to\workbook.xlsx

The workbook must contain a ``Player Data`` sheet with the RedStarDraft
2023-2025 ADP-versus-final-PPR columns. A leakage-safe ``rsi_rank`` column is
optional. Without it, the script produces the market baseline only.
"""

from argparse import ArgumentParser
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data" / "backtesting"
OUTPUT_DIR = BASE / "outputs" / "backtesting"
DEFAULT_PATTERN = "redstar_adp_vs_final_ppr_2023_2025*.xlsx"
POSITIONS = {"QB", "RB", "WR", "TE"}
TOP_CUTS = (12, 24)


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
        names = "\n".join(f"  - {p.name}" for p in matches)
        raise ValueError(
            "Multiple historical workbooks found. Keep one file or select one "
            f"with --input:\n{names}"
        )
    return matches[0]


def standardize_columns(raw: pd.DataFrame) -> pd.DataFrame:
    aliases = {
        "Season": "season",
        "Player": "player_name",
        "Pos": "position",
        "Preseason Rank": "market_rank",
        "ADP": "market_adp",
        "Final PPR Points": "actual_fantasy_points",
        "Final PPR Rank": "provided_actual_rank",
        "Match Status": "match_status",
    }
    data = raw.rename(columns=aliases).copy()
    required = {
        "season", "player_name", "position", "market_rank",
        "actual_fantasy_points",
    }
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError("Player Data is missing: " + ", ".join(missing))
    return data


def load_workbook(path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    book = pd.ExcelFile(path)
    if "Player Data" not in book.sheet_names:
        raise ValueError(
            f"Workbook has no 'Player Data' sheet. Found: {', '.join(book.sheet_names)}"
        )
    data = standardize_columns(pd.read_excel(path, sheet_name="Player Data"))
    original_rows = len(data)
    data["season"] = pd.to_numeric(data["season"], errors="coerce")
    data["position"] = data["position"].astype(str).str.upper().str.strip()
    data["name_key"] = data["player_name"].map(normalize_name)
    for col in ("market_rank", "market_adp", "actual_fantasy_points", "rsi_rank"):
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    identity = (
        data["season"].notna() & data["name_key"].ne("")
        & data["position"].isin(POSITIONS)
    )
    data = data.loc[identity].copy()
    duplicates = data.duplicated(["season", "name_key", "position"], keep=False)
    if duplicates.any():
        examples = data.loc[duplicates, ["season", "player_name", "position"]]
        raise ValueError(
            "Duplicate season/player/position rows found:\n"
            + examples.head(10).to_string(index=False)
        )

    usable = data[["market_rank", "actual_fantasy_points"]].notna().all(axis=1)
    data = data.loc[usable].copy()
    if data.empty:
        raise ValueError("No rows have both market rank and final PPR points.")
    data["season"] = data["season"].astype(int)
    data["player_key"] = (
        data["season"].astype(str) + ":" + data["position"] + ":" + data["name_key"]
    )
    data["actual_rank"] = data.groupby("season")["actual_fantasy_points"].transform(
        lambda s: s.rank(ascending=False, method="min")
    )
    data["actual_position_rank"] = data.groupby(
        ["season", "position"]
    )["actual_fantasy_points"].transform(
        lambda s: s.rank(ascending=False, method="min")
    )

    matched = (
        data.get("match_status", pd.Series("", index=data.index))
        .astype(str).str.lower().eq("matched").sum()
    )
    coverage = {
        "workbook_rows": original_rows,
        "valid_identity_rows": int(identity.sum()),
        "evaluation_rows": len(data),
        "matched_stat_rows": int(matched),
    }
    return data, coverage


def spearman(predicted: pd.Series, actual: pd.Series) -> float:
    valid = predicted.notna() & actual.notna()
    if valid.sum() < 2:
        return np.nan
    return float(predicted[valid].rank().corr(actual[valid].rank()))


def rank_mae(predicted: pd.Series, actual: pd.Series) -> float:
    valid = predicted.notna() & actual.notna()
    if not valid.any():
        return np.nan
    return float((predicted[valid] - actual[valid]).abs().mean())


def top_hit_rate(frame: pd.DataFrame, prediction: str, cutoff: int) -> float:
    usable = frame.dropna(subset=[prediction, "actual_rank"])
    n = min(cutoff, len(usable))
    if not n:
        return np.nan
    predicted = set(usable.nsmallest(n, prediction)["player_key"])
    actual = set(usable.nsmallest(n, "actual_rank")["player_key"])
    return len(predicted & actual) / n


def evaluate_market(frame: pd.DataFrame, season: object, position: str) -> dict[str, object]:
    row: dict[str, object] = {
        "season": season,
        "position": position,
        "players": len(frame),
        "market_spearman": spearman(frame["market_rank"], frame["actual_rank"]),
        "market_rank_mae": rank_mae(frame["market_rank"], frame["actual_rank"]),
    }
    for cutoff in TOP_CUTS:
        row[f"market_top{cutoff}_hit_rate"] = top_hit_rate(frame, "market_rank", cutoff)
    return row


def market_reports(players: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    season_rows = [
        evaluate_market(group, season, "ALL")
        for season, group in players.groupby("season", sort=True)
    ]
    season_rows.append(evaluate_market(players, "ALL", "ALL"))

    position_rows = []
    for (season, position), group in players.groupby(["season", "position"], sort=True):
        local = group.copy()
        local["market_rank"] = local["market_rank"].rank(method="min")
        local["actual_rank"] = local["actual_position_rank"]
        position_rows.append(evaluate_market(local, season, position))
    return pd.DataFrame(season_rows), pd.DataFrame(position_rows)


def comparison_report(players: pd.DataFrame) -> pd.DataFrame | None:
    if "rsi_rank" not in players.columns or players["rsi_rank"].notna().sum() < 2:
        return None
    rows = []
    for season, group in players.dropna(subset=["rsi_rank"]).groupby("season", sort=True):
        row = evaluate_market(group, season, "ALL")
        row["rsi_spearman"] = spearman(group["rsi_rank"], group["actual_rank"])
        row["rsi_rank_mae"] = rank_mae(group["rsi_rank"], group["actual_rank"])
        row["spearman_edge"] = row["rsi_spearman"] - row["market_spearman"]
        row["mae_edge"] = row["market_rank_mae"] - row["rsi_rank_mae"]
        for cutoff in TOP_CUTS:
            rsi_hit = top_hit_rate(group, "rsi_rank", cutoff)
            row[f"rsi_top{cutoff}_hit_rate"] = rsi_hit
            row[f"top{cutoff}_edge"] = rsi_hit - row[f"market_top{cutoff}_hit_rate"]
        rows.append(row)
    return pd.DataFrame(rows)


def rounded(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    numeric = result.select_dtypes(include="number").columns
    result[numeric] = result[numeric].round(4)
    return result


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="Path to the historical ADP .xlsx workbook")
    args = parser.parse_args()

    input_path = find_input(args.input)
    players, coverage = load_workbook(input_path)
    summary, position_summary = market_reports(players)
    comparison = comparison_report(players)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rounded(summary).to_csv(OUTPUT_DIR / "market_summary.csv", index=False)
    rounded(position_summary).to_csv(
        OUTPUT_DIR / "market_position_summary.csv", index=False
    )
    players.drop(columns="name_key").sort_values(
        ["season", "actual_rank", "market_rank"]
    ).to_csv(OUTPUT_DIR / "market_player_results.csv", index=False)
    if comparison is not None:
        rounded(comparison).to_csv(OUTPUT_DIR / "rsi_vs_market_summary.csv", index=False)

    print("\nRedStarDraft Phase 2.5: market baseline validation")
    print(f"Workbook: {input_path.name}")
    print(f"Seasons: {', '.join(map(str, sorted(players['season'].unique())))}")
    print(
        f"Evaluation rows: {coverage['evaluation_rows']:,} / "
        f"{coverage['workbook_rows']:,}"
    )
    print(f"Matched statistical rows: {coverage['matched_stat_rows']:,}")
    print("\nMarket performance by season")
    for _, row in summary[summary["season"] != "ALL"].iterrows():
        print(
            f"{int(row['season'])}: Spearman {row['market_spearman']:.3f} | "
            f"Rank MAE {row['market_rank_mae']:.2f} | "
            f"Top-12 {row['market_top12_hit_rate']:.1%} | "
            f"Top-24 {row['market_top24_hit_rate']:.1%}"
        )
    if comparison is None:
        print(
            "\nMarket-only report complete. No rsi_rank column was present; "
            "this is expected until walk-forward RSI predictions are built."
        )
    else:
        print("\nRSI comparison report created from the supplied rsi_rank values.")
    print(f"\nSaved reports: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
