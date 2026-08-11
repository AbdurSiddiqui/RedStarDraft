## Live Applications

### RedStarDraft — Live Draft Assistant
Interactive fantasy football draft assistant using RSI, RSE, positional scarcity,
roster construction and next-pick probability.

Live App:
https://redstar-draft.bushy-tang-7933.chatgpt.site/

### RedStarDraft — In-Season Intelligence
Rest-of-season player rankings designed to update RSI using production,
opportunity, recent form and future outlook.

Live App:
https://redstar-in-season.bushy-tang-7933.chatgpt.site/
# RedStarDraft

RedStarDraft is a fantasy football analytics and draft decision-support system built in Python.

The project was designed to go beyond traditional fantasy rankings by combining market consensus, historical player performance, opportunity, usage, positional scarcity, and draft context into a custom player evaluation system.

## Core Metrics

### RSI — RedStar Index

RSI is RedStarDraft's proprietary player scoring metric.

It combines multiple factors including:

- Historical fantasy production
- Recent performance trends
- Opportunity and usage
- Player situation
- Schedule
- Health/risk factors
- Market consensus
- Positional context

Players are ranked using RSI rather than relying solely on consensus ADP.

### RSE — RedStar Edge

RSE measures the difference between RedStarDraft's evaluation of a player and the market's valuation.

A positive edge can indicate that RedStarDraft considers a player undervalued relative to market consensus, while a negative edge can indicate potential overvaluation.

## Historical Analysis

RedStarDraft incorporates historical NFL fantasy data from the 2023-2025 seasons.

Historical features include:

- Fantasy production
- Production trends
- Stability
- Breakout performance
- Opportunity
- Usage
- Regression indicators

The historical model is incorporated into the RSI calculation to help evaluate current players using previous NFL performance.

## Backtesting

The project includes a backtesting framework that compares preseason market expectations with actual fantasy performance.

Testing includes:

- ADP vs. final fantasy performance
- Rank correlation analysis
- Mean absolute error
- Walk-forward RSI validation
- Top-player identification

Walk-forward testing is designed to reduce data leakage by using only information that would have been available before each prediction season.

## Live Draft Assistant

RedStarDraft includes an interactive Python draft assistant designed for use during a live fantasy draft.

The assistant tracks:

- Players already drafted
- User roster
- Current overall pick
- Position tiers
- Remaining players within each tier
- RSI
- RSE
- Market ADP
- Positional scarcity
- Probability of a player surviving until the next pick

The system then produces recommendations and alternative selections based on the current state of the draft.

## Project Structure

```text
RedStarDraft/
├── data/           # Player, historical and backtesting data
├── docs/           # Project documentation
├── images/         # Project images/screenshots
├── outputs/        # Generated model outputs
├── python/         # Analytics and draft engine
├── sql/            # SQL analysis
├── README.md
└── requirements.txt
```

## Technology

- Python
- pandas
- NumPy
- SQL
- CSV/JSON data pipelines
- Statistical analysis
- Historical backtesting

## Project Goal

The goal of RedStarDraft is not simply to reproduce existing fantasy football rankings.

The project explores whether historical performance, market information, player context, and live draft conditions can be combined into a transparent decision engine that explains:

- Who should I draft?
- Why does the model prefer this player?
- Is the player undervalued relative to the market?
- What is the cost of waiting until my next pick?
- How does this selection affect roster construction?

## Status

RedStarDraft was developed as a functional fantasy football analytics and live draft decision-support project.

Future development could include automated weekly data updates, in-season player evaluation, injury/news integration, and expanded predictive modeling.

## Disclaimer

RedStarDraft is an independent portfolio project and is not affiliated with ESPN, the NFL, or any NFL team.
