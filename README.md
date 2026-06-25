
A quantitative machine learning framework for pricing, risk attribution, and hedging illiquid Fixed Income ETFs using liquid market proxies. The project leverages regularized regression models to estimate daily NAV, extract risk sensitivities, and generate sparse, cost-efficient hedge portfolios.

## Overview

Illiquid Fixed Income ETFs often contain hundreds of OTC bonds whose prices are stale or unavailable, making real-time pricing and hedging challenging. This framework models an ETF as a weighted combination of liquid market instruments such as Treasury securities, Treasury Futures, CDX indices, and proxy ETFs.

The pipeline addresses three key tasks:

- Estimate the daily Net Asset Value (NAV) of an illiquid ETF.
- Extract interest rate (DV01) and credit spread (CS01) risk exposures.
- Construct a sparse, transaction cost-aware hedging portfolio.

## Methodology

### NAV Estimation
- Built an **ElasticNetCV** regression model with positive constraints to estimate daily ETF NAV using liquid market proxies.
- Combined L1 and L2 regularization to generate stable and sparse proxy weights.

### Risk Attribution
- Used **RidgeCV** regression to overcome multicollinearity among Treasury tenors and CDX indices.
- Estimated pure **DV01** and **CS01** sensitivities for portfolio risk decomposition.

### Cost-Aware Hedging
- Developed a **LassoCV** optimization model to construct sparse, variance-minimizing hedge portfolios.
- Incorporated transaction costs through feature scaling to balance hedge quality and trading cost.

## Tech Stack

- Python
- scikit-learn
- pandas
- NumPy

## Performance

- Baseline Score: **70.59**
- Evaluation Metrics:
  - NAV Mean Absolute Percentage Error (MAPE)
  - Risk L2 Norms
  - Hedge Effectiveness Ratio (HER)
  - Tracking Error

## Future Improvements

- Replace Lasso-based hedging with convex optimization (CVXPY).
- Add rolling-window training for changing market conditions.
- Extend the framework with dynamic hedge rebalancing.
