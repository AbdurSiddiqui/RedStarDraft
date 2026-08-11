
from __future__ import annotations

from pathlib import Path
from typing import Any
import re

import pandas as pd
import requests

BASE = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE / "data" / "historical"

YEARS = [2023, 2024, 2025]

GITHUB_API = (
    "https://api.github.com/repos/"
    "nflverse/nflverse-data/releases/tags/stats_player"
)


def get_release_assets() -> list[dict[str, Any]]:
    response = requests.get(
        GITHUB_API,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "RedStarDraft-Historical-Downloader",
        },
        timeout=30,
    )
    response.raise_for_status()

    payload = response.json()
    assets = payload.get("assets", [])

    if not assets:
        raise RuntimeError(
            "The nflverse release returned no downloadable assets."
        )

    return assets


def asset_score(name: str, year: int) -> int:
    """
    Score filenames so the regular-season, season-level CSV
    for the requested year is selected.
    """
    lower = name.lower()

    if str(year) not in lower:
        return -999
    if not lower.endswith(".csv"):
        return -999

    score = 0

    positive_terms = {
        "reg": 30,
        "regular": 30,
        "season": 20,
        "player_stats": 15,
        "stats_player": 15,
    }

    negative_terms = {
        "week": -40,
        "weekly": -40,
        "post": -35,
        "playoff": -35,
        "combined": -10,
    }

    for term, value in positive_terms.items():
        if term in lower:
            score += value

    for term, value in negative_terms.items():
        if term in lower:
            score += value

    # Prefer a filename where the season appears as a distinct number.
    if re.search(rf"(^|[^0-9]){year}([^0-9]|$)", lower):
        score += 10

    return score


def choose_asset(
    assets: list[dict[str, Any]],
    year: int,
) -> dict[str, Any]:
    candidates = []

    for asset in assets:
        name = str(asset.get("name", ""))
        score = asset_score(name, year)

        if score > -999:
            candidates.append((score, asset))

    if not candidates:
        available = [
            str(asset.get("name", ""))
            for asset in assets
            if str(year) in str(asset.get("name", ""))
        ]

        raise RuntimeError(
            f"Could not find a CSV asset for {year}.\n"
            f"Assets containing {year}: {available[:30]}"
        )

    candidates.sort(
        key=lambda item: (item[0], item[1].get("name", "")),
        reverse=True,
    )

    best_score, best_asset = candidates[0]

    print(f"\n{year} candidate files:")
    for score, asset in candidates[:8]:
        print(f"  score={score:>3}  {asset.get('name')}")

    print(f"Selected: {best_asset.get('name')}")

    return best_asset


def download_file(url: str, destination: Path) -> None:
    with requests.get(
        url,
        headers={"User-Agent": "RedStarDraft-Historical-Downloader"},
        timeout=120,
        stream=True,
    ) as response:
        response.raise_for_status()

        destination.parent.mkdir(parents=True, exist_ok=True)

        with destination.open("wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)


def validate_csv(path: Path, year: int) -> None:
    df = pd.read_csv(path)

    if df.empty:
        raise RuntimeError(f"{path.name} downloaded but contains no rows.")

    season_columns = [
        column
        for column in df.columns
        if column.lower() in {"season", "year"}
    ]

    if season_columns:
        values = pd.to_numeric(
            df[season_columns[0]],
            errors="coerce",
        ).dropna()

        if not values.empty and year not in set(values.astype(int)):
            raise RuntimeError(
                f"{path.name} does not appear to contain season {year}."
            )

    print(
        f"Validated {path.name}: "
        f"{len(df):,} rows, {len(df.columns):,} columns"
    )
    print("Example columns:")
    print(", ".join(df.columns[:25]))


def main() -> None:
    print("Finding official nflverse player-stat files...")
    assets = get_release_assets()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    downloaded_paths = []

    for year in YEARS:
        asset = choose_asset(assets, year)

        url = asset.get("browser_download_url")
        if not url:
            raise RuntimeError(
                f"Asset {asset.get('name')} has no download URL."
            )

        destination = OUTPUT_DIR / f"player_stats_{year}.csv"

        print(f"Downloading {year}...")
        download_file(url, destination)
        validate_csv(destination, year)
        downloaded_paths.append(destination)

    print("\nHistorical data download complete:")
    for path in downloaded_paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
