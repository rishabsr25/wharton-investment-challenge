import numpy as np
import pandas as pd
from scipy.optimize import minimize
import json
import matplotlib.pyplot as plt

# ============================================================================
# USER INPUT CONFIGURATION
# ============================================================================

def get_user_portfolio():
    """
    Interactive function to build portfolio from user input
    Returns: assets list, sector_dict, sector_weights, cfm_scores
    """
    print("\n" + "=" * 80)
    print("PORTFOLIO BUILDER - USER INPUT MODE")
    print("=" * 80)
    
    sectors = {}
    sector_weights_input = {}
    cfm_scores = {}
    
    # Get number of sectors
    while True:
        try:
            n_sectors = int(input("\nHow many sectors do you want? (e.g., 7): "))
            if n_sectors > 0:
                break
            print("Please enter a positive number.")
        except ValueError:
            print("Please enter a valid number.")
    
    # Get each sector's info
    for i in range(n_sectors):
        print(f"\n--- Sector {i+1} ---")
        sector_name = input("Sector name (e.g., Construction): ").strip()
        
        # Get sector weight
        while True:
            try:
                weight = float(input(f"Target weight for {sector_name} (as decimal, e.g., 0.18 for 18%): "))
                if 0 <= weight <= 1:
                    sector_weights_input[sector_name] = weight
                    break
                print("Weight must be between 0 and 1.")
            except ValueError:
                print("Please enter a valid number.")
        
        # Get stocks in sector
        stocks_input = input(f"Enter tickers for {sector_name} (comma-separated, e.g., MLI,FIX,PHM): ")
        stocks = [s.strip().upper() for s in stocks_input.split(',')]
        sectors[sector_name] = stocks
        
        # Get CFM scores for each stock
        print(f"Enter CFM scores for {sector_name}:")
        for stock in stocks:
            while True:
                try:
                    score = float(input(f"  {stock} CFM score (e.g., 70.40): "))
                    if 0 <= score <= 100:
                        cfm_scores[stock] = score
                        break
                    print("Score must be between 0 and 100")
                except ValueError:
                    print("Please enter a valid number")
    
    # Flatten to get all assets
    all_assets = []
    for stocks in sectors.values():
        all_assets.extend(stocks)
    
    return all_assets, sectors, sector_weights_input, cfm_scores

def load_portfolio_from_file(filename='portfolio_config.json'):
    """
    Load portfolio configuration from JSON file
    Example file format:
    {
        "sectors": {
            "Construction": ["MLI", "FIX", "PHM", "TREX", "IBP"],
            "Materials": ["SMID", "SSD"],
            ...
        },
        "sector_weights": {
            "Construction": 0.225,
            "Materials": 0.075,
            ...
        },
        "cfm_scores": {
            "MLI": 70.40,
            "FIX": 68.21,
            ...
        }
    }
    """
    try:
        with open(filename, 'r') as f:
            config = json.load(f)
        
        sectors = config['sectors']
        sector_weights = config['sector_weights']
        cfm_scores = config.get('cfm_scores', {})
        
        # Flatten to get all assets
        all_assets = []
        for stocks in sectors.values():
            all_assets.extend(stocks)
        
        # If CFM scores missing, use default 65
        for asset in all_assets:
            if asset not in cfm_scores:
                cfm_scores[asset] = 65.0
                print(f"⚠️  No CFM score for {asset}, using default 65.0")
        
        print(f"\n✓ Portfolio loaded from {filename}")
        return all_assets, sectors, sector_weights, cfm_scores
    
    except FileNotFoundError:
        print(f"\n✗ File {filename} not found. Using interactive input...")
        return get_user_portfolio()
    except (json.JSONDecodeError, KeyError) as e:
        print(f"\n✗ Error reading file: {e}. Using interactive input...")
        return get_user_portfolio()

def save_portfolio_template(filename='portfolio_config.json'):
    """Save a template portfolio configuration file"""
    template = {
        "sectors": {
            "Construction": ["MLI", "FIX", "PHM", "TREX", "IBP"],
            "Materials": ["SMID", "SSD"],
            "Environmental": ["ECL", "WM"],
            "Tech": ["FICO", "ADSK", "NOW", "MSI"],
            "Clean Energy": ["FLNC", "FSLR", "XEL", "CEG"],
            "Utilities": ["VST", "SUUN", "SBS", "LNT"],
            "ETFs": ["PAVE", "GRID"]
        },
        "sector_weights": {
            "Construction": 0.225,
            "Materials": 0.075,
            "Environmental": 0.075,
            "Tech": 0.175,
            "Clean Energy": 0.175,
            "Utilities": 0.15,
            "ETFs": 0.05
        },
        "cfm_scores": {
            "MLI": 70.40, "FIX": 68.21, "PHM": 67.85, "TREX": 66.77, "IBP": 66.54,
            "SMID": 70.13, "SSD": 68.00,
            "ECL": 65.82, "WM": 65.28,
            "FICO": 74.58, "ADSK": 71.89, "NOW": 70.64, "MSI": 69.94,
            "FLNC": 70.94, "FSLR": 69.69, "XEL": 69.34, "CEG": 68.21,
            "VST": 73.37, "SUUN": 72.63, "SBS": 71.82, "LNT": 70.55,
            "PAVE": 68.88, "GRID": 66.88
        }
    }
    
    with open(filename, 'w') as f:
        json.dump(template, f, indent=4)
    
    print(f"\n✓ Template saved to {filename}")
    print("  Edit this file and re-run to use your custom portfolio!")

def get_current_risk_free_rate():
    """Fetch current 10-year Treasury yield dynamically"""
    try:
        import yfinance as yf
        tnx = yf.Ticker("^TNX")
        rf = tnx.history(period="1d")["Close"].iloc[-1] / 100
        print(f"✓ Current 10-year Treasury yield: {rf:.3%}")
        return rf
    except Exception as e:
        print(f"⚠️  Could not fetch live rate ({e}), using default 4.5%")
        return 0.045

# ============================================================================
# MAIN SETUP
# ============================================================================

print("=" * 80)
print("BLACK-LITTERMAN PORTFOLIO OPTIMIZER (ENHANCED)")
print("Connor Barwin - Make the World Better Foundation")
print("Features: Dynamic tau, refined Omega, live risk-free rate, flexible bounds")
print("=" * 80)

# User choice: Load from file or interactive input
print("\n" + "=" * 80)
print("PORTFOLIO INPUT OPTIONS")
print("=" * 80)
print("1. Load from JSON file (portfolio_config.json)")
print("2. Interactive input (type stocks manually)")
print("3. Create template JSON file")

while True:
    choice = input("\nSelect option (1, 2, or 3): ").strip()
    if choice in ['1', '2', '3']:
        break
    print("Please enter 1, 2, or 3")

if choice == '3':
    save_portfolio_template()
    print("\nNow edit portfolio_config.json and re-run with option 1!")
    exit()
elif choice == '1':
    assets, sector_dict, sector_targets, cfm_scores = load_portfolio_from_file()
else:
    assets, sector_dict, sector_targets, cfm_scores = get_user_portfolio()

n_assets = len(assets)

# Display portfolio summary
print("\n" + "=" * 80)
print("PORTFOLIO SUMMARY")
print("=" * 80)
print(f"Total Assets: {n_assets}")
print(f"Total Sectors: {len(sector_dict)}")
print(f"\nSector Breakdown:")
for sector, stocks in sector_dict.items():
    weight = sector_targets[sector]
    avg_cfm = np.mean([cfm_scores[s] for s in stocks])
    print(f"  {sector:<20s} ({weight:>5.1%}): {', '.join(stocks)} [Avg CFM: {avg_cfm:.1f}]")

total_weight = sum(sector_targets.values())
print(f"\nTotal Sector Weights: {total_weight:.1%}")

if abs(total_weight - 0.95) > 0.01:
    print(f"\n⚠️  Warning: Total weights = {total_weight:.1%} (should be ~95% for 5% bonds)")
    adjust = input("\nAdjust weights proportionally to 95%? (y/n): ").lower()
    if adjust == 'y':
        scale_factor = 0.95 / total_weight
        sector_targets = {k: v * scale_factor for k, v in sector_targets.items()}
        print("✓ Weights adjusted to sum to 95%")

# ============================================================================
# CFM-WEIGHTED INITIAL ALLOCATION
# ============================================================================

print("\n" + "=" * 80)
print("CALCULATING CFM-WEIGHTED MARKET PORTFOLIO")
print("=" * 80)

w_mkt = np.zeros(n_assets)
idx = 0
sector_indices = {}

for sector, stocks in sector_dict.items():
    # Calculate CFM-weighted allocation within sector
    sector_cfm_scores = np.array([cfm_scores[s] for s in stocks])
    total_sector_cfm = sector_cfm_scores.sum()
    
    indices = list(range(idx, idx + len(stocks)))
    sector_indices[sector] = indices
    
    for i, stock in enumerate(stocks):
        # Weight by CFM score within sector
        cfm_weight = cfm_scores[stock] / total_sector_cfm
        w_mkt[idx] = sector_targets[sector] * cfm_weight
        idx += 1

print(f"✓ CFM-weighted market portfolio calculated (sum = {w_mkt.sum():.2%})")

# Display top holdings
top_indices = np.argsort(w_mkt)[-5:][::-1]
print(f"\nTop 5 Holdings:")
for i in top_indices:
    print(f"  {assets[i]:<8s}: {w_mkt[i]:>6.2%} (CFM: {cfm_scores[assets[i]]:.1f})")

# ============================================================================
# COVARIANCE MATRIX
# ============================================================================

print("\n" + "=" * 80)
print("GENERATING COVARIANCE MATRIX")
print("=" * 80)

use_historical = input("\nUse historical data from Yahoo Finance? (y/n): ").lower()

if use_historical == 'y':
    try:
        import yfinance as yf
        print("\nDownloading 5 years of historical data...")
        
        data = yf.download(assets, period="5y", progress=False)['Adj Close']
        
        # Check for missing tickers
        available_assets = [a for a in assets if a in data.columns]
        missing_assets = [a for a in assets if a not in data.columns]
        
        if missing_assets:
            print(f"⚠️  Missing data for: {', '.join(missing_assets)}")
        
        returns = data[available_assets].pct_change().dropna()
        Sigma_historical = returns.cov().values * 252
        
        # Build full covariance matrix
        volatilities = np.zeros(n_assets)
        corr_matrix = np.eye(n_assets)
        
        for i, asset in enumerate(assets):
            if asset in available_assets:
                idx_hist = available_assets.index(asset)
                volatilities[i] = np.sqrt(Sigma_historical[idx_hist, idx_hist])
            else:
                sector_for_asset = [s for s, stocks in sector_dict.items() if asset in stocks][0]
                vol_map = {'Construction': 0.22, 'Materials': 0.21, 'Environmental': 0.17,
                          'Tech': 0.30, 'Clean Energy': 0.28, 'Utilities': 0.14, 'ETFs': 0.18}
                volatilities[i] = vol_map.get(sector_for_asset, 0.20)
        
        # Realistic correlations
        for sector, indices in sector_indices.items():
            for i in indices:
                for j in indices:
                    if i != j:
                        corr_matrix[i, j] = 0.40  # Within-sector
        
        for i in range(n_assets):
            for j in range(n_assets):
                if i != j and corr_matrix[i, j] == 0:
                    corr_matrix[i, j] = 0.15  # Cross-sector
        
        Sigma = np.outer(volatilities, volatilities) * corr_matrix
        print(f"✓ Covariance matrix calculated")
        
    except Exception as e:
        print(f"✗ Error: {e}. Using simulated covariance...")
        use_historical = 'n'

if use_historical != 'y':
    print("Generating simulated covariance matrix...")
    np.random.seed(42)
    
    corr_matrix = np.eye(n_assets)
    for sector, indices in sector_indices.items():
        for i in indices:
            for j in indices:
                if i != j:
                    corr_matrix[i, j] = 0.40
    
    for i in range(n_assets):
        for j in range(n_assets):
            if i != j and corr_matrix[i, j] == 0:
                corr_matrix[i, j] = 0.15
    
    volatilities = np.zeros(n_assets)
    vol_map = {'Construction': 0.22, 'Materials': 0.21, 'Environmental': 0.17,
               'Tech': 0.30, 'Clean Energy': 0.28, 'Utilities': 0.14, 'ETFs': 0.18}
    
    for sector, indices in sector_indices.items():
        base_vol = vol_map.get(sector, 0.20)
        for idx in indices:
            volatilities[idx] = base_vol * (1 + np.random.uniform(-0.1, 0.1))
    
    Sigma = np.outer(volatilities, volatilities) * corr_matrix
    print(f"✓ Simulated covariance matrix generated")

print(f"  Volatility range: {volatilities.min():.2%} - {volatilities.max():.2%}")

# ============================================================================
# IMPLIED EQUILIBRIUM RETURNS & TAU CALCULATION
# ============================================================================

market_risk_premium = 0.08
market_variance = np.dot(w_mkt, np.dot(Sigma, w_mkt))
lambda_risk_aversion = market_risk_premium / market_variance

Pi = lambda_risk_aversion * np.dot(Sigma, w_mkt)

# REFINEMENT #1: Dynamic tau calculation
# tau = Var(Pi) / Var(Sigma * w_mkt)
var_pi = np.var(Pi)
var_sigma_wmkt = market_variance
tau_calculated = var_pi / var_sigma_wmkt

print("\n" + "=" * 80)
print("IMPLIED EQUILIBRIUM RETURNS & TAU")
print("=" * 80)
print(f"Risk Aversion (λ): {lambda_risk_aversion:.2f}")
print(f"Market Variance: {market_variance:.4f}")
print(f"Calculated tau: {tau_calculated:.4f} (dynamic based on prior uncertainty)")

# Allow user to override
use_custom_tau = input(f"\nUse calculated tau ({tau_calculated:.4f})? (y/n, default y): ").lower()
if use_custom_tau == 'n':
    tau = float(input("Enter custom tau (typical range 0.01-0.05): "))
else:
    tau = tau_calculated

print(f"✓ Using tau = {tau:.4f}")

print(f"\nTop 5 Equilibrium Expected Returns:")
top_indices = np.argsort(Pi)[-5:][::-1]
for idx in top_indices:
    print(f"  {assets[idx]:<8s}: {Pi[idx]:>7.2%} (CFM: {cfm_scores[assets[idx]]:.1f})")

# ============================================================================
# USER VIEWS INPUT
# ============================================================================

print("\n" + "=" * 80)
print("INVESTMENT VIEWS")
print("=" * 80)

while True:
    try:
        n_views = int(input("\nHow many views do you want to specify? (e.g., 3): "))
        if n_views >= 0:
            break
    except ValueError:
        print("Please enter a valid number.")

if n_views == 0:
    print("No views specified. Using market equilibrium returns only.")
    P = np.zeros((1, n_assets))
    Q = np.array([0.0])
    confidence_levels = np.array([0.0])
else:
    P = np.zeros((n_views, n_assets))
    Q = np.zeros(n_views)
    confidence_levels = np.zeros(n_views)
    
    for k in range(n_views):
        print(f"\n--- View {k+1} ---")
        
        print("View types:")
        print("  1. Absolute (stock/sector will return X%)")
        print("  2. Relative (stock/sector A outperforms B by X%)")
        
        while True:
            view_type = input("Select view type (1 or 2): ").strip()
            if view_type in ['1', '2']:
                break
        
        if view_type == '1':
            tickers_input = input("Enter ticker(s) (comma-separated): ")
            tickers = [t.strip().upper() for t in tickers_input.split(',')]
            
            valid_tickers = []
            for ticker in tickers:
                if ticker in assets:
                    idx = assets.index(ticker)
                    P[k, idx] = 1.0 / len(tickers)
                    valid_tickers.append(ticker)
                else:
                    print(f"⚠️  {ticker} not in portfolio")
            
            if not valid_tickers:
                continue
            
            expected_return = float(input("Expected return (decimal, e.g., 0.12): "))
            
            if abs(expected_return) > 0.25:
                confirm = input(f"⚠️  {expected_return:.0%} is aggressive. Continue? (y/n): ")
                if confirm.lower() != 'y':
                    expected_return = 0.12
            
            Q[k] = expected_return
        
        else:
            print("Outperforming assets:")
            out_tickers = [t.strip().upper() for t in input("  Tickers: ").split(',')]
            
            print("Underperforming assets:")
            under_tickers = [t.strip().upper() for t in input("  Tickers: ").split(',')]
            
            for ticker in out_tickers:
                if ticker in assets:
                    P[k, assets.index(ticker)] = 1.0 / len(out_tickers)
            
            for ticker in under_tickers:
                if ticker in assets:
                    P[k, assets.index(ticker)] = -1.0 / len(under_tickers)
            
            outperformance = float(input("Expected outperformance (decimal, e.g., 0.02): "))
            Q[k] = outperformance
        
        while True:
            try:
                conf = float(input("Confidence level (0-100, e.g., 75): "))
                if 0 <= conf <= 100:
                    confidence_levels[k] = conf / 100.0
                    break
            except ValueError:
                pass

print("\n✓ Views configured")

# ============================================================================
# BLACK-LITTERMAN OPTIMIZATION
# ============================================================================

print("\n" + "=" * 80)
print("RUNNING BLACK-LITTERMAN OPTIMIZATION...")
print("=" * 80)

# REFINEMENT #2: Improved Omega calculation
# Omega = diag(P * Sigma * P') * (1-c)/c
if n_views > 0 and Q[0] != 0.0:
    Omega = np.zeros((n_views, n_views))
    for k in range(n_views):
        view_variance = np.dot(P[k, :], np.dot(Sigma, P[k, :]))
        c = confidence_levels[k]
        if c > 0.99:
            c = 0.99  # Prevent division by zero
        # Refined formula: scales inversely with confidence
        Omega[k, k] = view_variance * (1 - c) / c
    
    print(f"✓ Omega matrix calculated using confidence-scaled uncertainty")
    
    # Black-Litterman formula
    tau_Sigma_inv = np.linalg.inv(tau * Sigma)
    Omega_inv = np.linalg.inv(Omega)
    
    left_term = np.linalg.inv(
        tau_Sigma_inv + np.dot(P.T, np.dot(Omega_inv, P))
    )
    right_term = (
        np.dot(tau_Sigma_inv, Pi) + 
        np.dot(P.T, np.dot(Omega_inv, Q))
    )
    
    E_R = np.dot(left_term, right_term)
else:
    E_R = Pi.copy()

print("✓ Black-Litterman returns calculated")

# ============================================================================
# PORTFOLIO OPTIMIZATION WITH FLEXIBLE BOUNDS
# ============================================================================

def portfolio_variance(weights, Sigma):
    return np.dot(weights, np.dot(Sigma, weights))

def portfolio_return(weights, returns):
    return np.dot(weights, returns)

def optimize_portfolio(E_R, Sigma, w_mkt, lambda_risk, sector_indices, cfm_scores_dict):
    n = len(E_R)
    
    def objective(w):
        ret = portfolio_return(w, E_R)
        var = portfolio_variance(w, Sigma)
        return -(ret - 0.5 * lambda_risk * var)
    
    # Liquidity constraint
    def liquidity_constraint(w):
        util_indices = sector_indices.get('Utilities', [])
        if util_indices:
            return w[util_indices].sum() - 0.15
        return 0
    
    constraints = [
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 0.95},
        {'type': 'ineq', 'fun': liquidity_constraint}
    ]
    
    # REFINEMENT #4: Flexible bounds based on CFM + sector
    bounds = []
    for i, asset in enumerate(assets):
        cfm = cfm_scores_dict.get(asset, 65)
        
        # Find sector
        asset_sector = "Unknown"
        for sector, stocks in sector_dict.items():
            if asset in stocks:
                asset_sector = sector
                break
        
        # Higher quality = higher max weight
        if cfm >= 70:
            max_weight = 0.15 if asset_sector != 'Utilities' else 0.08
        elif cfm >= 65:
            max_weight = 0.10 if asset_sector != 'Utilities' else 0.06
        else:
            max_weight = 0.05
        
        # Allow small negative weights (pseudo-shorting) for realism
        bounds.append((-0.02, max_weight))
    
    w0 = w_mkt
    
    result = minimize(
        objective, w0,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000}
    )
    
    return result.x, result.success

w_optimal, success = optimize_portfolio(E_R, Sigma, w_mkt, lambda_risk_aversion, 
                                        sector_indices, cfm_scores)

if success:
    print("✓ Optimal weights calculated successfully")
else:
    print("⚠️  Optimization may not have converged fully")

# ============================================================================
# RESULTS & PERFORMANCE METRICS
# ============================================================================

# REFINEMENT #3: Dynamic risk-free rate
RISK_FREE_RATE = get_current_risk_free_rate()

print("\n" + "=" * 80)
print("BLACK-LITTERMAN OPTIMAL WEIGHTS")
print("=" * 80)
print(f"{'Asset':<10s} {'Sector':<20s} {'CFM':<6s} {'Mkt Wt':<9s} {'BL Wt':<9s} {'Change':<10s}")
print("-" * 75)

for i, asset in enumerate(assets):
    asset_sector = "Unknown"
    for sector, stocks in sector_dict.items():
        if asset in stocks:
            asset_sector = sector
            break
    
    change = w_optimal[i] - w_mkt[i]
    symbol = "↑" if change > 0.001 else "↓" if change < -0.001 else "→"
    cfm = cfm_scores.get(asset, 0)
    print(f"{asset:<10s} {asset_sector:<20s} {cfm:>5.1f}  {w_mkt[i]:>7.2%}  {w_optimal[i]:>7.2%}  {change:>8.2%} {symbol}")

print(f"\nTotal: {w_optimal.sum():.2%}")

# Sector allocation
print("\n" + "=" * 80)
print("SECTOR ALLOCATION")
print("=" * 80)
print(f"{'Sector':<20s} {'Target':<10s} {'Actual':<10s} {'Difference':<10s}")
print("-" * 55)

for sector, indices in sector_indices.items():
    target = sector_targets[sector]
    actual = w_optimal[indices].sum()
    diff = actual - target
    print(f"{sector:<20s} {target:>8.2%}  {actual:>8.2%}  {diff:>8.2%}")

# REFINEMENT #5: Enhanced performance metrics
port_return_opt = portfolio_return(w_optimal, E_R)
port_vol_opt = np.sqrt(portfolio_variance(w_optimal, Sigma))
sharpe_opt = (port_return_opt - RISK_FREE_RATE) / port_vol_opt

port_return_mkt = portfolio_return(w_mkt, Pi)
port_vol_mkt = np.sqrt(portfolio_variance(w_mkt, Sigma))
sharpe_mkt = (port_return_mkt - RISK_FREE_RATE) / port_vol_mkt

# Information Ratio
active_return = port_return_opt - port_return_mkt
tracking_error = np.sqrt(np.dot(w_optimal - w_mkt, np.dot(Sigma, w_optimal - w_mkt)))
information_ratio = active_return / tracking_error if tracking_error > 0 else 0

print("\n" + "=" * 80)
print("PORTFOLIO STATISTICS")
print("=" * 80)

print(f"\nRisk-Free Rate: {RISK_FREE_RATE:.3%} (live 10-year Treasury)")

print("\nMARKET EQUILIBRIUM (CFM-Weighted):")
print(f"  Expected Return:  {port_return_mkt:>8.2%}")
print(f"  Volatility:       {port_vol_mkt:>8.2%}")
print(f"  Sharpe Ratio:     {sharpe_mkt:>8.2f}")

print("\nBLACK-LITTERMAN OPTIMAL:")
print(f"  Expected Return:  {port_return_opt:>8.2%}")
print(f"  Volatility:       {port_vol_opt:>8.2%}")
print(f"  Sharpe Ratio:     {sharpe_opt:>8.2f}")
print(f"  Information Ratio: {information_ratio:>7.2f} (vs. market)")

print(f"\nIMPROVEMENT:")
print(f"  Return Gain:      {active_return:>+8.2%}")
print(f"  Volatility Change: {port_vol_opt - port_vol_mkt:>+7.2%}")
print(f"  Sharpe Gain:      {sharpe_opt - sharpe_mkt:>+8.2f}")

# ============================================================================
# VISUALIZATION
# ============================================================================

create_viz = input("\n\nCreate visualization charts? (y/n): ").lower()

if create_viz == 'y':
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Weight changes
    changes = w_optimal - w_mkt
    colors = ['green' if c > 0 else 'red' if c < 0 else 'gray' for c in changes]
    axes[0, 0].barh(assets, changes, color=colors)
    axes[0, 0].set_xlabel('Weight Change')
    axes[0, 0].set_title('Black-Litterman Portfolio Adjustments')
    axes[0, 0].axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    axes[0, 0].tick_params(axis='y', labelsize=7)
    
    # 2. Sector allocation
    sector_names = list(sector_indices.keys())
    sector_weights_opt = [w_optimal[sector_indices[s]].sum() for s in sector_names]
    axes[0, 1].pie(sector_weights_opt, labels=sector_names, autopct='%1.1f%%', startangle=90)
    axes[0, 1].set_title('Optimal Sector Allocation')
    
    # 3. Prior vs. Posterior returns
    axes[1, 0].barh(assets, Pi, alpha=0.5, label='Prior (Equilibrium)', color='blue')
    axes[1, 0].barh(assets, E_R, alpha=0.7, label='Posterior (BL)', color='orange')
    axes[1, 0].set_xlabel('Expected Return')
    axes[1, 0].set_title('Prior vs. Posterior Expected Returns')
    axes[1, 0].legend()
    axes[1, 0].tick_params(axis='y', labelsize=7)
    
    # 4. Risk-Return scatter
    individual_returns_opt = E_R * w_optimal
    individual_vols = volatilities * w_optimal
    
    axes[1, 1].scatter(port_vol_mkt, port_return_mkt, s=200, c='blue', 
                       marker='o', label='Market Portfolio', alpha=0.6)
    axes[1, 1].scatter(port_vol_opt, port_return_opt, s=200, c='green', 
                       marker='*', label='BL Optimal', alpha=0.8)
    
    # Add efficient frontier curve (simplified)
    vol_range = np.linspace(port_vol_mkt * 0.8, port_vol_opt * 1.2, 50)
    ret_range = RISK_FREE_RATE + (port_return_opt - RISK_FREE_RATE) * (vol_range / port_vol_opt)
    axes[1, 1].plot(vol_range, ret_range, 'k--', alpha=0.3, label='Capital Market Line')
    
    axes[1, 1].set_xlabel('Volatility (Risk)')
    axes[1, 1].set_ylabel('Expected Return')
    axes[1, 1].set_title('Risk-Return Profile')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('bl_optimization_results.png', dpi=300, bbox_inches='tight')
    print(f"✓ Visualization saved to 'bl_optimization_results.png'")
    
    # Additional: Return contribution breakdown
    fig2, ax = plt.subplots(figsize=(10, 6))
    
    return_contributions = E_R * w_optimal
    sorted_indices = np.argsort(return_contributions)[::-1]
    top_contributors = sorted_indices[:10]
    
    contrib_assets = [assets[i] for i in top_contributors]
    contrib_values = [return_contributions[i] for i in top_contributors]
    
    colors_contrib = ['green' if v > 0 else 'red' for v in contrib_values]
    ax.barh(contrib_assets, contrib_values, color=colors_contrib)
    ax.set_xlabel('Contribution to Portfolio Return')
    ax.set_title('Top 10 Return Contributors')
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    
    plt.tight_layout()
    plt.savefig('bl_return_contributions.png', dpi=300, bbox_inches='tight')
    print(f"✓ Return contributions saved to 'bl_return_contributions.png'")

# ============================================================================
# SAVE RESULTS
# ============================================================================

save_results = input("\n\nSave optimal weights to CSV? (y/n): ").lower()
if save_results == 'y':
    results_df = pd.DataFrame({
        'Asset': assets,
        'Sector': [next((s for s, stks in sector_dict.items() if asset in stks), 'Unknown') 
                   for asset in assets],
        'CFM_Score': [cfm_scores.get(asset, 0) for asset in assets],
        'Market_Weight': w_mkt,
        'BL_Optimal_Weight': w_optimal,
        'Weight_Change': w_optimal - w_mkt,
        'Prior_Return': Pi,
        'Posterior_Return': E_R,
        'Return_Contribution': E_R * w_optimal
    })
    
    results_df = results_df.sort_values('BL_Optimal_Weight', ascending=False)
    
    filename = 'bl_optimal_weights.csv'
    results_df.to_csv(filename, index=False)
    print(f"✓ Results saved to {filename}")
    
    # Save summary statistics
    summary_stats = {
        'Metric': [
            'Risk-Free Rate', 
            'Market Return', 'Market Volatility', 'Market Sharpe',
            'Optimal Return', 'Optimal Volatility', 'Optimal Sharpe',
            'Active Return', 'Tracking Error', 'Information Ratio',
            'Return Gain', 'Volatility Change', 'Sharpe Gain'
        ],
        'Value': [
            f"{RISK_FREE_RATE:.4f}",
            f"{port_return_mkt:.4f}", f"{port_vol_mkt:.4f}", f"{sharpe_mkt:.4f}",
            f"{port_return_opt:.4f}", f"{port_vol_opt:.4f}", f"{sharpe_opt:.4f}",
            f"{active_return:.4f}", f"{tracking_error:.4f}", f"{information_ratio:.4f}",
            f"{active_return:.4f}", f"{port_vol_opt - port_vol_mkt:.4f}", 
            f"{sharpe_opt - sharpe_mkt:.4f}"
        ]
    }
    
    summary_df = pd.DataFrame(summary_stats)
    summary_df.to_csv('bl_summary_statistics.csv', index=False)
    print(f"✓ Summary statistics saved to 'bl_summary_statistics.csv'")

print("\n" + "=" * 80)
print("BLACK-LITTERMAN OPTIMIZATION COMPLETE")
print("=" * 80)
print("\nKEY ENHANCEMENTS APPLIED:")
print("  ✓ Dynamic tau calculation based on prior uncertainty")
print("  ✓ Refined Omega matrix using confidence-scaled uncertainty")
print("  ✓ Live risk-free rate from 10-year Treasury")
print("  ✓ Flexible position bounds based on CFM scores & sectors")
print("  ✓ Enhanced performance metrics (Information Ratio, tracking error)")
print("  ✓ Posterior vs. prior return visualization")
print("\nREADY FOR CONNOR'S PORTFOLIO!")
print("=" * 80)