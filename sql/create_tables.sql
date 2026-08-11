
CREATE TABLE fantasy_players (
    player_id INTEGER PRIMARY KEY,
    player_name VARCHAR(100) NOT NULL,
    team VARCHAR(5),
    position VARCHAR(5),
    bye_week INTEGER,
    espn_rank NUMERIC(8,2),
    market_adp NUMERIC(8,2),
    projected_points NUMERIC(8,2),
    projected_ppg NUMERIC(8,2),
    floor_score NUMERIC(6,2),
    ceiling_score NUMERIC(6,2),
    injury_risk NUMERIC(6,2),
    role_security NUMERIC(6,2),
    offense_quality NUMERIC(6,2),
    opportunity_score NUMERIC(6,2),
    talent_score NUMERIC(6,2),
    situation_score NUMERIC(6,2),
    risk_score NUMERIC(6,2),
    notes TEXT
);
