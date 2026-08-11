
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
INPUT = BASE / "data" / "players_template.csv"
OUTPUT = BASE / "outputs" / "redstar_rankings.csv"

def scale(s):
    lo, hi = s.min(), s.max()
    if hi == lo:
        return pd.Series([50.0] * len(s), index=s.index)
    return 100 * (s - lo) / (hi - lo)

df = pd.read_csv(INPUT)
numeric = ["espn_rank","market_adp","projected_points","projected_ppg","floor_score",
           "ceiling_score","injury_risk","role_security","offense_quality",
           "opportunity_score","talent_score","situation_score","risk_score"]
for c in numeric:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df["projection_component"] = scale(df["projected_points"]) * .55 + scale(df["projected_ppg"]) * .45
df["upside_component"] = df["ceiling_score"] * .70 + df["floor_score"] * .30
df["context_component"] = (
    df["opportunity_score"] * .40 + df["talent_score"] * .25 +
    df["situation_score"] * .20 + df["role_security"] * .15
)
df["risk_penalty"] = df["injury_risk"] * .60 + df["risk_score"] * .40
df["base_redstar_score"] = (
    df["projection_component"] * .35 + df["upside_component"] * .20 +
    df["context_component"] * .35 - df["risk_penalty"] * .10
)
df["model_rank_pre_value"] = df["base_redstar_score"].rank(ascending=False, method="min")
df["value_over_adp"] = df["market_adp"] - df["model_rank_pre_value"]
df["espn_value"] = df["espn_rank"] - df["model_rank_pre_value"]
df["value_component"] = scale(df["value_over_adp"])
df["redstar_score"] = (df["base_redstar_score"] * .90 + df["value_component"] * .10).round(2)
df["redstar_rank"] = df["redstar_score"].rank(ascending=False, method="min").astype(int)
df["value_label"] = pd.cut(
    df["value_over_adp"], [-999,-8,-2,2,8,999],
    labels=["Major Reach","Slight Reach","Fair Value","Good Value","Major Value"]
)
df = df.sort_values(["redstar_rank","market_adp"])
OUTPUT.parent.mkdir(exist_ok=True)
df.to_csv(OUTPUT, index=False)
print(df[["redstar_rank","player_name","position","team","redstar_score","market_adp","value_over_adp","value_label"]].to_string(index=False))
print(f"\nSaved: {OUTPUT}")
