import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import brentq, minimize
import yfinance as yf
import warnings
warnings.filterwarnings("ignore")

# CONFIGURATION
TICKER = "AAPL"
RISK_FREE_RATE = 0.04138   # approximate current risk-free rate

# STEP 1: Fetch option chain
stock = yf.Ticker(TICKER)
spot_price = stock.history(period="1d")["Close"].iloc[-1]
print(f"AAPL Spot Price: ${spot_price:.2f}")

# Get available expiration dates
expirations = stock.options
print(f"\nAvailable expiries ({len(expirations)} total):")
for exp in expirations[:8]:
    print(f"  {exp}")

# STEP 2: Fetch calls across multiple expiries
import datetime

today = datetime.date.today()

# Pick 6 expiries spread across time
selected_expiries = expirations[:10:2]  # every 2nd expiry from first 10
print(f"\nSelected expiries: {list(selected_expiries)}")

all_options = []

for exp in selected_expiries:
    chain = stock.option_chain(exp)
    calls = chain.calls.copy()
    calls["expiry"] = exp
    
    # Calculate time to expiry in years
    exp_date = datetime.date.fromisoformat(exp)
    T = (exp_date - today).days / 365.0
    calls["T"] = T
    
    # Filter for options near the money (0.7x to 1.3x spot)
    calls = calls[(calls["strike"] >= spot_price * 0.7) & 
                  (calls["strike"] <= spot_price * 1.3)]
    
    # Only keep options with valid market prices
    calls = calls[calls["lastPrice"] > 0.01]
    
    all_options.append(calls)

options_df = pd.concat(all_options, ignore_index=True)
print(f"\nTotal options fetched: {len(options_df)}")
print(options_df[["strike", "lastPrice", "impliedVolatility", "expiry", "T"]].head(10))

# STEP 3: Black-Scholes & IV calculation
def black_scholes_call(S, K, T, r, sigma):
    """Calculate Black-Scholes call price"""
    if T <= 0 or sigma <= 0:
        return max(S - K, 0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

def implied_volatility(market_price, S, K, T, r):
    """Extract IV by inverting Black-Scholes using Brent's method"""
    if T <= 0:
        return np.nan
    intrinsic = max(S - K, 0)
    if market_price <= intrinsic:
        return np.nan
    try:
        iv = brentq(
            lambda sigma: black_scholes_call(S, K, T, r, sigma) - market_price,
            1e-6, 10.0,   # search between 0.0001% and 1000% vol
            xtol=1e-6
        )
        return iv
    except:
        return np.nan

# Calculate IV for every option
print("Calculating implied volatilities...")
options_df["IV"] = options_df.apply(
    lambda row: implied_volatility(
        row["lastPrice"], spot_price, row["strike"], row["T"], RISK_FREE_RATE
    ), axis=1
)

# Drop options where IV calculation failed
options_df = options_df.dropna(subset=["IV"])
options_df = options_df[(options_df["IV"] > 0.01) & (options_df["IV"] < 5.0)]

print(f"Valid options after IV calculation: {len(options_df)}")
print(options_df[["strike", "lastPrice", "IV", "expiry", "T"]].head(10))

# STEP 4: Plot volatility smile
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle(f"AAPL Volatility Smile by Expiry (Spot: ${spot_price:.2f})", fontsize=14)

for ax, exp in zip(axes.flatten(), selected_expiries):
    subset = options_df[options_df["expiry"] == exp].sort_values("strike")
    if len(subset) == 0:
        continue
    ax.plot(subset["strike"], subset["IV"] * 100, "o-", markersize=4)
    ax.axvline(spot_price, color="red", linestyle="--", alpha=0.5, label="Spot")
    ax.set_title(f"Expiry: {exp}")
    ax.set_xlabel("Strike")
    ax.set_ylabel("Implied Vol (%)")
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("vol_smile.png")
plt.show()

# STEP 5: Clean data for surface modeling
# Remove very short dated options (less than 7 days)
options_clean = options_df[options_df["T"] > 7/365].copy()

# Remove extreme IVs — keep between 10% and 150%
options_clean = options_clean[(options_clean["IV"] > 0.10) & 
                               (options_clean["IV"] < 1.50)]

# Only keep strikes within 20% of spot
options_clean = options_clean[
    (options_clean["strike"] >= spot_price * 0.80) &
    (options_clean["strike"] <= spot_price * 1.20)
]

# Remove outliers using rolling median filter per expiry
def remove_outliers(group):
    median = group["IV"].median()
    std = group["IV"].std()
    return group[abs(group["IV"] - median) < 2 * std]

options_clean = options_clean.groupby("expiry", group_keys=False).apply(remove_outliers)
print(f"After outlier removal: {len(options_clean)}")


# STEP 6: Build the 3D Implied Volatility Surface
from scipy.interpolate import RectBivariateSpline, griddata

# Get unique strikes and expiries
strikes = np.array(sorted(options_clean["strike"].unique()))
expiries_T = np.array(sorted(options_clean["T"].unique()))

print(f"Strikes: {strikes}")
print(f"Expiries (T): {expiries_T}")

# Create grid
strike_grid, T_grid = np.meshgrid(
    np.linspace(strikes.min(), strikes.max(), 50),
    np.linspace(expiries_T.min(), expiries_T.max(), 50)
)

# Interpolate IV onto grid using griddata
points = options_clean[["strike", "T"]].values
values = options_clean["IV"].values

IV_grid = griddata(points, values, (strike_grid, T_grid), method="cubic")

# Plot 3D surface
fig = plt.figure(figsize=(14, 8))
ax = fig.add_subplot(111, projection="3d")
surf = ax.plot_surface(strike_grid, T_grid * 365, IV_grid * 100,
                       cmap="viridis", alpha=0.8)
ax.scatter(options_clean["strike"], options_clean["T"] * 365,
           options_clean["IV"] * 100, color="red", s=20, label="Market data")
ax.set_xlabel("Strike ($)")
ax.set_ylabel("Days to Expiry")
ax.set_zlabel("Implied Vol (%)")
ax.set_title(f"AAPL Implied Volatility Surface")
fig.colorbar(surf, shrink=0.5, label="IV (%)")
plt.tight_layout()
plt.savefig("iv_surface.png")
plt.show()

# STEP 7: SABR Model
def sabr_vol(F, K, T, alpha, beta, rho, nu):
    """Hagan et al. SABR approximation formula"""
    if abs(F - K) < 1e-10:  # ATM case
        term1 = alpha / (F ** (1 - beta))
        term2 = 1 + ((1-beta)**2/24 * alpha**2/F**(2-2*beta) +
                     rho*beta*nu*alpha/(4*F**(1-beta)) +
                     (2-3*rho**2)/24 * nu**2) * T
        return term1 * term2

    log_FK = np.log(F / K)
    FK_mid = np.sqrt(F * K)

    z = nu / alpha * FK_mid**(1-beta) * log_FK
    x = np.log((np.sqrt(1 - 2*rho*z + z**2) + z - rho) / (1 - rho))

    term1 = alpha / (FK_mid**(1-beta) * (1 + (1-beta)**2/24 * log_FK**2 +
             (1-beta)**4/1920 * log_FK**4))
    term2 = z / x if abs(x) > 1e-10 else 1.0
    term3 = 1 + ((1-beta)**2/24 * alpha**2/FK_mid**(2-2*beta) +
                  rho*beta*nu*alpha/(4*FK_mid**(1-beta)) +
                  (2-3*rho**2)/24 * nu**2) * T

    return term1 * term2 * term3

def fit_sabr(strikes, market_vols, F, T, beta=0.5):
    """Fit SABR parameters to market vols"""
    def error(params):
        alpha, rho, nu = params
        if alpha <= 0 or nu <= 0 or abs(rho) >= 1:
            return 1e10
        try:
            model_vols = [sabr_vol(F, K, T, alpha, beta, rho, nu) for K in strikes]
            return np.sum((np.array(model_vols) - market_vols)**2)
        except:
            return 1e10

    result = minimize(error, [0.3, -0.3, 0.3],
                     method="Nelder-Mead",
                     options={"maxiter": 10000})
    return result.x

# Fit SABR to the longest expiry (most liquid)
longest_expiry = options_clean[options_clean["T"] == options_clean["T"].max()]
longest_expiry = longest_expiry.sort_values("strike")

F = spot_price  # forward price ≈ spot for simplicity
T = longest_expiry["T"].iloc[0]
strikes_sabr = longest_expiry["strike"].values
market_vols = longest_expiry["IV"].values

alpha, rho, nu = fit_sabr(strikes_sabr, market_vols, F, T)
beta = 0.5

print(f"\nSABR Parameters (expiry {T*365:.0f} days):")
print(f"  alpha (vol level):    {alpha:.4f}")
print(f"  beta (fixed):         {beta:.4f}")
print(f"  rho (stock-vol corr): {rho:.4f}")
print(f"  nu (vol of vol):      {nu:.4f}")

# Plot SABR fit vs market
strike_fine = np.linspace(strikes_sabr.min(), strikes_sabr.max(), 100)
sabr_vols = [sabr_vol(F, K, T, alpha, beta, rho, nu) for K in strike_fine]

plt.figure(figsize=(10, 6))
plt.plot(strikes_sabr, market_vols * 100, "o", label="Market IV", markersize=8)
plt.plot(strike_fine, np.array(sabr_vols) * 100, "-", label="SABR fit", linewidth=2)
plt.axvline(spot_price, color="red", linestyle="--", alpha=0.5, label="Spot")
plt.xlabel("Strike ($)")
plt.ylabel("Implied Vol (%)")
plt.title(f"SABR Model Fit — AAPL {T*365:.0f} day expiry")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("sabr_fit.png")
plt.show()