# Wharton Global Youth Investment Challenge

Semifinalist portfolio tools and quantitative models from the **Wharton Global Youth High School Investment Challenge** — top 50 of 2,300+ teams.

## Models

This repository preserves the evolution of our team's Python models, organized by family:

| Folder | Description |
|--------|-------------|
| [`models/cfm/`](models/cfm/) | **Community Financial Model (CFM)** — core stock scoring and screening |
| [`models/black_litterman/`](models/black_litterman/) | **Black-Litterman** — portfolio optimization with investor views |
| [`models/monte_carlo/`](models/monte_carlo/) | **Monte Carlo** — simulation-based risk and return analysis |
| [`models/volatility/`](models/volatility/) | **Volatility** — standalone volatility modeling |
| [`models/portfolio_optimizer/`](models/portfolio_optimizer/) | **Portfolio Optimizer** — alternative optimization approach |
| [`models/shared/`](models/shared/) | Shared utilities (data loading, GARCH, diagnostics) |

## Version History

Files are committed in **creation-date order** (Oct 2025 – Feb 2026). Each commit adds the next batch of iterations; the latest commit on `main` contains all final versions.

Browse history:

```bash
git log --oneline --reverse
```

To see the repo as it looked at a specific point:

```bash
git checkout <commit-hash>
```

## Timeline

- **Oct 2025** — CFM scoring scripts and early iterations
- **Oct–Dec 2025** — Black-Litterman, portfolio optimizer, Monte Carlo, volatility models
- **Feb 2026** — Final CFM iterations before semifinal submission
