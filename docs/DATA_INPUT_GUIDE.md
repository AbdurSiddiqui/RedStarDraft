# RedStarDraft Data Input Guide

RedStarDraft v0.2 uses two inputs.

## 1. Market rankings CSV

Download a current PPR rankings or ADP CSV and save it as:

`data/market_rankings_raw.csv`

The importer recognizes common column names such as:

- Rank / RK
- Name / Player
- Team
- Position / POS
- Bye
- Age
- ADP

## 2. Player context CSV

Use `player_context_template.csv` for the factors that consensus rankings often miss:

- `situation_change`: -10 to +10
- `injury_risk`: 0 to 100, where higher is worse
- `schedule_score`: 0 to 100, where higher is easier/better
- `age`
- `targets`
- `receptions`
- `target_share`
- `notes`

### Situation-change examples

- New elite QB: +6
- Clear promotion to starter: +5
- Better offensive coordinator: +3
- Worse quarterback: -5
- Added major target competition: -4
- New team with uncertain role: -2

Do not invent precision. A transparent estimate with a note is better than a fake exact statistic.
