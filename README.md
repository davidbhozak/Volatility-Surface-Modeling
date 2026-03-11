# Volatility Surface Modeling

Built an implied volatility surface for AAPL options using Black-Scholes IV inversion and the SABR model.

Implied vol isn't flat across strikes — it forms a smile or skew depending on market conditions. This is one of the core things options desks model every day.

## What it does
- Inverts Black-Scholes to extract implied volatility from real option prices
- Fits the SABR model to capture the vol smile across strikes
- Builds a full 3D surface across strikes and expiries
- Removes outliers using a rolling median filter

## Results
AAPL spot $257.46 — SABR params: alpha=4.72, rho=-0.561, nu=1.26

## Stack
Python, yfinance, numpy, scipy, matplotlib