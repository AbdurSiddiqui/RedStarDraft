# RedStar Index v0.2

The first RSI model reflects five forward-looking ideas selected by the project owner:

1. Situation changes: coach, quarterback, team, role and competition.
2. Injury risk.
3. Schedule quality.
4. Position-specific age curves.
5. Target efficiency: target share plus catch rate.

## Initial weights

- Situation: 25%
- Health: 20%
- Schedule: 15%
- Age curve: 15%
- Target profile: 15%
- Market baseline: 10%

These are starting assumptions, not proven truths. We will backtest and adjust them using prior-season data rather than pretending the first weights are perfect.

QB, K and DST currently use a temporary position-specific adjustment because target efficiency does not apply to them.
