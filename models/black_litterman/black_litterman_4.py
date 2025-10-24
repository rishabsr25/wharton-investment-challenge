import numpy as np
import pandas as pd
from scipy.optimize import minimize
import json

# ============================================================================
# USER INPUT CONFIGURATION
# ============================================================================

def get_user_portfolio():
    """
    Interactive function to build portfolio from user input
    Returns: assets list, sector_dict, sector_weights
    """
    print("\n" + "=" * 80)
    print("PORTFOLIO BUILDER - USER INPUT MODE")
    print("=" * 80)
    
    sectors = {}
    sector_weights_input = {}
    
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
    
    # Flatten to get all assets
    all_assets = []
    for stocks in sectors.values():
        all_assets.extend(stocks)
    
    return all_assets, sectors, sector_weights_input

def load_portfolio_from_file(filename='portfolio_config.json'):
    """
    Load portfolio configuration from JSON file
    """
    try:
        with open(filename, 'r') as f:
            config = json.load(f)
        
        sectors = config['sectors']
        sector_weights = config['sector_weights']
        
        # Flatten to get all assets
        all_assets = []
        for stocks in sectors.values():
            all_assets.extend(stocks)
        
        print(f"\n✓ Portfolio loaded from {filename}")
        return all_assets, sectors, sector_weights
    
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
            "Tech": ["FICO", "ADSK", "NOW", "MSI", "UBER"],
            "Clean Energy": ["FLNC", "FSLR", "XEL", "CEG"],
            "Utilities": ["VST", "SUUN", "SBS", "LNT"],
            "ETFs": ["PAVE", "GRID"]
        },
        "sector_weights": {
            "Construction": 0.18,
            "Materials": 0.06,
            "Environmental": 0.06,
            "Tech": 0.15,
            "Clean Energy": 0.18,
            "Utilities": 0.20,
            "ETFs": 0.12
        }
    }
    
    with open(filename, 'w') as f:
        json.dump(template, f, indent=4)
    
    print(f"\n✓ Template saved to {filename}")
    print("  Edit this file and re-run to use your custom portfolio!")

# ============================================================================
# MAIN SETUP
# ============================================================================

print("=" * 80)
print("BLACK-LITTERMAN PORTFOLIO OPTIMIZER (ENHANCED)")
print("Connor Barwin - Make the World Better Foundation")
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
    assets, sector_dict, sector_targets = load_portfolio_from_file()
else:
    assets, sector_dict, sector_targets = get_user_portfolio()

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
    print(f"  {sector:<20s} ({weight:>5.1%}): {', '.join(stocks)}")

total_weight = sum(sector_targets.values())
print(f"\nTotal Sector Weights: {total_weight:.1%}")

if abs(total_weight - 0.95) > 0.01:
    print(f"\n⚠️  Warning: Total weights = {total_weight:.1%} (should be ~95% for 5% bonds)")
    adjust = input("\nAdjust weights proportionally to 95%? (y/n): ").lower()
    if adjust == 'y':
        scale_factor = 0.95 / total_weight
        sector_targets = {k: v * scale_factor for k, v in sector_targets.items()}
        print("✓ Weights adjusted to sum to 95%")

# Calculate individual stock weights (equal weight within sector)
w_mkt = np.zeros(n_assets)
idx = 0
sector_indices = {}

for sector, stocks in sector_dict.items():
    n_stocks_in_sector = len(stocks)
    weight_per_stock = sector_targets[sector] / n_stocks_in_sector
    
    indices = list(range(idx, idx + n_stocks_in_sector))
    sector_indices[sector] = indices
    
    for i in range(n_stocks_in_sector):
        w_mkt[idx] = weight_per_stock
        idx += 1

print(f"\n✓ Market weights calculated (sum = {w_mkt.sum():.2%})")

# ============================================================================
# COVARIANCE MATRIX
# ============================================================================

print("\n" + "=" * 80)
print("GENERATING COVARIANCE MATRIX")
print("=" * 80)

# Option to use historical data or generate sample
use_historical = input("\nUse historical data from Yahoo Finance? (y/n): ").lower()

if use_historical == 'y':
    try:
        import yfinance as yf
        print("\nDownloading 5 years of historical data...")
        
        # Download data
        data = yf.download(assets, period="5y", progress=False)['Adj Close']
        
        # Calculate returns
        returns = data.pct_change().dropna()
        
        # Calculate annualized covariance matrix
        Sigma = returns.cov().values * 252
        
        # Get volatilities
        volatilities = np.sqrt(np.diag(Sigma))
        
        print(f"✓ Historical covariance matrix calculated")
        print(f"  Average volatility: {volatilities.mean():.2%}")
        
    except Exception as e:
        print(f"✗ Error downloading data: {e}")
        print("  Falling back to simulated covariance matrix...")
        use_historical = 'n'

if use_historical != 'y':
    # Generate simulated covariance matrix
    print("Generating simulated covariance matrix...")
    
    np.random.seed(42)
    
    # Create correlation matrix with high within-sector correlation
    corr_matrix = np.eye(n_assets)
    
    for sector, indices in sector_indices.items():
        for i in indices:
            for j in indices:
                if i != j:
                    corr_matrix[i, j] = 0.70  # High within-sector correlation
    
    # Assign volatilities based on sector
    volatilities = np.zeros(n_assets)
    
    # Default volatilities by sector type
    vol_map = {
        'Construction': 0.22,
        'Materials': 0.21,
        'Environmental': 0.17,
        'Tech': 0.30,
        'Clean Energy': 0.28,
        'Utilities': 0.14,
        'ETFs': 0.18
    }
    
    for sector, indices in sector_indices.items():
        base_vol = vol_map.get(sector, 0.20)  # Default 20% if not found
        for idx in indices:
            # Add some randomness
            volatilities[idx] = base_vol * (1 + np.random.uniform(-0.1, 0.1))
    
    # Construct covariance matrix
    Sigma = np.outer(volatilities, volatilities) * corr_matrix
    
    print(f"✓ Simulated covariance matrix generated")

print(f"  Min volatility: {volatilities.min():.2%}")
print(f"  Max volatility: {volatilities.max():.2%}")

# ============================================================================
# DYNAMIC RISK-FREE RATE
# ============================================================================

print("\n" + "=" * 80)
print("RISK-FREE RATE CONFIGURATION")
print("=" * 80)

rf_choice = input("\nFetch current 10-year Treasury rate? (y/n, default=y): ").lower()

if rf_choice != 'n':
    try:
        import yfinance as yf
        print("Fetching current 10-year Treasury yield...")
        tnx = yf.Ticker("^TNX")
        rf_rate = tnx.history(period="1d")["Close"].iloc[-1] / 100
        print(f"✓ Current risk-free rate: {rf_rate:.2%}")
    except Exception as e:
        print(f"✗ Error fetching rate: {e}")
        rf_rate = 0.04
        print(f"  Using default: {rf_rate:.2%}")
else:
    while True:
        try:
            rf_rate = float(input("Enter risk-free rate (decimal, e.g., 0.04 for 4%): "))
            if 0 <= rf_rate <= 0.20:
                break
            print("Please enter a rate between 0 and 0.20")
        except ValueError:
            print("Please enter a valid number")

# ============================================================================
# IMPLIED EQUILIBRIUM RETURNS
# ============================================================================

market_risk_premium = 0.08
market_variance = np.dot(w_mkt, np.dot(Sigma, w_mkt))
lambda_risk_aversion = market_risk_premium / market_variance

Pi = lambda_risk_aversion * np.dot(Sigma, w_mkt)

print("\n" + "=" * 80)
print("IMPLIED EQUILIBRIUM RETURNS")
print("=" * 80)
print(f"Risk Aversion (λ): {lambda_risk_aversion:.2f}")
print(f"Market Variance: {market_variance:.4f}")
print(f"\nTop 5 Expected Returns:")
top_indices = np.argsort(Pi)[-5:][::-1]
for idx in top_indices:
    print(f"  {assets[idx]:<8s}: {Pi[idx]:>7.2%}")

# ============================================================================
# TAU PARAMETER CONFIGURATION
# ============================================================================

print("\n" + "=" * 80)
print("TAU (τ) PARAMETER CONFIGURATION")
print("=" * 80)
print("Options for tau:")
print("  1. Standard value (0.025)")
print("  2. Custom value (0.01-0.05)")
print("  3. Auto-compute from prior uncertainty")

while True:
    tau_choice = input("\nSelect option (1, 2, or 3, default=1): ").strip()
    if tau_choice in ['1', '2', '3', '']:
        tau_choice = tau_choice or '1'
        break
    print("Please enter 1, 2, or 3")

if tau_choice == '1':
    tau = 0.025
    print(f"✓ Using standard tau = {tau}")
elif tau_choice == '2':
    while True:
        try:
            tau = float(input("Enter tau value (0.01-0.05): "))
            if 0.01 <= tau <= 0.05:
                break
            print("Please enter a value between 0.01 and 0.05")
        except ValueError:
            print("Please enter a valid number")
    print(f"✓ Using custom tau = {tau}")
else:
    # Compute tau from prior uncertainty
    # tau = Var(Pi) / Var(Sigma * w_mkt)
    var_pi = np.var(Pi)
    var_sigma_w = np.var(np.dot(Sigma, w_mkt))
    tau = var_pi / var_sigma_w if var_sigma_w > 0 else 0.025
    tau = np.clip(tau, 0.01, 0.05)  # Keep in reasonable range
    print(f"✓ Auto-computed tau = {tau:.4f}")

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
        print("Please enter a non-negative number.")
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
        
        # View type
        print("View types:")
        print("  1. Absolute (stock/sector will return X%)")
        print("  2. Relative (stock/sector A outperforms B by X%)")
        
        while True:
            view_type = input("Select view type (1 or 2): ").strip()
            if view_type in ['1', '2']:
                break
            print("Please enter 1 or 2")
        
        if view_type == '1':
            # Absolute view
            tickers_input = input("Enter ticker(s) for view (comma-separated): ")
            tickers = [t.strip().upper() for t in tickers_input.split(',')]
            
            # Find indices
            for ticker in tickers:
                if ticker in assets:
                    idx = assets.index(ticker)
                    P[k, idx] = 1.0 / len(tickers)  # Equal weight
                else:
                    print(f"⚠️  Warning: {ticker} not in portfolio, skipping...")
            
            expected_return = float(input("Expected return (as decimal, e.g., 0.12 for 12%): "))
            Q[k] = expected_return
        
        else:
            # Relative view
            print("Outperforming assets:")
            out_tickers = input("  Enter tickers (comma-separated): ")
            out_tickers = [t.strip().upper() for t in out_tickers.split(',')]
            
            print("Underperforming assets:")
            under_tickers = input("  Enter tickers (comma-separated): ")
            under_tickers = [t.strip().upper() for t in under_tickers.split(',')]
            
            # Assign weights
            for ticker in out_tickers:
                if ticker in assets:
                    idx = assets.index(ticker)
                    P[k, idx] = 1.0 / len(out_tickers)
            
            for ticker in under_tickers:
                if ticker in assets:
                    idx = assets.index(ticker)
                    P[k, idx] = -1.0 / len(under_tickers)
            
            outperformance = float(input("Expected outperformance (decimal, e.g., 0.02 for 2%): "))
            Q[k] = outperformance
        
        # Confidence level
        while True:
            try:
                conf = float(input("Confidence level (0-100, e.g., 75): "))
                if 0 <= conf <= 100:
                    confidence_levels[k] = conf / 100.0
                    break
                print("Please enter a value between 0 and 100")
            except ValueError:
                print("Please enter a valid number")

print("\n✓ Views configured")

# ============================================================================
# BLACK-LITTERMAN OPTIMIZATION
# ============================================================================

print("\n" + "=" * 80)
print("RUNNING BLACK-LITTERMAN OPTIMIZATION...")
print("=" * 80)

# Calculate Omega using improved formula
if n_views > 0:
    Omega = np.zeros((n_views, n_views))
    for k in range(n_views):
        # View variance: P * Sigma * P^T
        view_variance = np.dot(P[k, :], np.dot(Sigma, P[k, :]))
        
        # Improved Omega formula: Omega = diag(P*Sigma*P^T) * (1-c)/c
        c = max(confidence_levels[k], 0.01)  # Avoid division by zero
        if c >= 0.99:
            # Very high confidence: minimal additional uncertainty
            Omega[k, k] = tau * view_variance * 0.01
        else:
            # Scale by confidence: Omega = diag(P*Sigma*P^T) * (1-c)/c
            Omega[k, k] = view_variance * (1 - c) / c
    
    print(f"✓ Omega matrix calculated (improved formula)")
    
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
    # No views, use equilibrium returns
    E_R = Pi.copy()

print("✓ Combined returns calculated")

# ============================================================================
# POSITION BOUNDS CONFIGURATION
# ============================================================================

print("\n" + "=" * 80)
print("POSITION BOUNDS CONFIGURATION")
print("=" * 80)
print("Options:")
print("  1. Conservative (0% to 10% per stock)")
print("  2. Moderate (0% to 15% per stock)")
print("  3. Flexible (-2% to 12% per stock, allows small shorts)")
print("  4. Custom bounds")

while True:
    bounds_choice = input("\nSelect option (1-4, default=1): ").strip()
    if bounds_choice in ['1', '2', '3', '4', '']:
        bounds_choice = bounds_choice or '1'
        break
    print("Please enter 1, 2, 3, or 4")

if bounds_choice == '1':
    bounds = tuple((0, 0.10) for _ in range(n_assets))
    print("✓ Using conservative bounds: 0% to 10%")
elif bounds_choice == '2':
    bounds = tuple((0, 0.15) for _ in range(n_assets))
    print("✓ Using moderate bounds: 0% to 15%")
elif bounds_choice == '3':
    bounds = tuple((-0.02, 0.12) for _ in range(n_assets))
    print("✓ Using flexible bounds: -2% to 12% (small shorts allowed)")
else:
    while True:
        try:
            lower = float(input("Enter lower bound (e.g., -0.02 for -2%): "))
            upper = float(input("Enter upper bound (e.g., 0.15 for 15%): "))
            if lower < upper and abs(lower) < 1 and abs(upper) <= 1:
                bounds = tuple((lower, upper) for _ in range(n_assets))
                print(f"✓ Using custom bounds: {lower:.1%} to {upper:.1%}")
                break
            print("Invalid bounds. Ensure lower < upper and |bounds| < 1")
        except ValueError:
            print("Please enter valid numbers")

# Constrained optimization
def portfolio_variance(weights, Sigma):
    return np.dot(weights, np.dot(Sigma, weights))

def portfolio_return(weights, returns):
    return np.dot(weights, returns)

def optimize_portfolio(E_R, Sigma, w_mkt, lambda_risk, bounds):
    n = len(E_R)
    
    def objective(w):
        ret = portfolio_return(w, E_R)
        var = portfolio_variance(w, Sigma)
        return -(ret - 0.5 * lambda_risk * var)
    
    constraints = [
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 0.95}
    ]
    
    w0 = w_mkt
    
    result = minimize(
        objective, w0,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000}
    )
    
    return result.x

w_optimal = optimize_portfolio(E_R, Sigma, w_mkt, lambda_risk_aversion, bounds)

print("✓ Optimal weights calculated")

# ============================================================================
# RESULTS
# ============================================================================

print("\n" + "=" * 80)
print("BLACK-LITTERMAN OPTIMAL WEIGHTS")
print("=" * 80)
print(f"{'Asset':<10s} {'Sector':<20s} {'Mkt Wt':<10s} {'BL Wt':<10s} {'Change':<10s}")
print("-" * 65)

for i, asset in enumerate(assets):
    # Find sector
    asset_sector = "Unknown"
    for sector, stocks in sector_dict.items():
        if asset in stocks:
            asset_sector = sector
            break
    
    change = w_optimal[i] - w_mkt[i]
    symbol = "↑" if change > 0.001 else "↓" if change < -0.001 else "→"
    print(f"{asset:<10s} {asset_sector:<20s} {w_mkt[i]:>8.2%}  {w_optimal[i]:>8.2%}  {change:>8.2%} {symbol}")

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

# Portfolio statistics
port_return_opt = portfolio_return(w_optimal, E_R)
port_vol_opt = np.sqrt(portfolio_variance(w_optimal, Sigma))
sharpe_opt = (port_return_opt - rf_rate) / port_vol_opt

port_return_mkt = portfolio_return(w_mkt, E_R)
port_vol_mkt = np.sqrt(portfolio_variance(w_mkt, Sigma))
sharpe_mkt = (port_return_mkt - rf_rate) / port_vol_mkt

print("\n" + "=" * 80)
print("PORTFOLIO STATISTICS")
print("=" * 80)
print(f"{'Metric':<25s} {'Market':<12s} {'BL Optimal':<12s} {'Improvement':<12s}")
print("-" * 65)
print(f"{'Expected Return':<25s} {port_return_mkt:>10.2%}  {port_return_opt:>10.2%}  {port_return_opt-port_return_mkt:>10.2%}")
print(f"{'Volatility':<25s} {port_vol_mkt:>10.2%}  {port_vol_opt:>10.2%}  {port_vol_opt-port_vol_mkt:>10.2%}")
print(f"{'Sharpe Ratio':<25s} {sharpe_mkt:>10.2f}  {sharpe_opt:>10.2f}  {sharpe_opt-sharpe_mkt:>10.2f}")
print(f"\nRisk-free rate: {rf_rate:.2%}")

# Save results
save_results = input("\n\nSave optimal weights to CSV? (y/n): ").lower()
if save_results == 'y':
    results_df = pd.DataFrame({
        'Asset': assets,
        'Market_Weight': w_mkt,
        'BL_Optimal_Weight': w_optimal,
        'Change': w_optimal - w_mkt,
        'Expected_Return': E_R,
        'Volatility': np.sqrt(np.diag(Sigma))
    })
    
    # Add sector column
    sector_labels = []
    for asset in assets:
        for sector, stocks in sector_dict.items():
            if asset in stocks:
                sector_labels.append(sector)
                break
        else:
            sector_labels.append("Unknown")
    results_df['Sector'] = sector_labels
    
    filename = 'bl_optimal_weights.csv'
    results_df.to_csv(filename, index=False)
    print(f"✓ Results saved to {filename}")
    
    # Save parameters used
    params_df = pd.DataFrame({
        'Parameter': ['tau', 'risk_free_rate', 'lambda_risk_aversion', 
                      'market_variance', 'n_views', 'total_weight'],
        'Value': [tau, rf_rate, lambda_risk_aversion, 
                  market_variance, n_views, w_optimal.sum()]
    })
    params_filename = 'bl_parameters.csv'
    params_df.to_csv(params_filename, index=False)
    print(f"✓ Parameters saved to {params_filename}")

print("\n" + "=" * 80)
print("BLACK-LITTERMAN OPTIMIZATION COMPLETE")
print("=" * 80)
print("\n🔧 Enhancements Applied:")
print("  ✓ Dynamic tau computation option")
print("  ✓ Improved Omega formula: diag(P*Σ*P^T) * (1-c)/c")
print("  ✓ Dynamic risk-free rate from 10-year Treasury")
print("  ✓ Flexible position bounds (including shorts)")
print("  ✓ Enhanced results comparison vs market portfolio")
print("=" * 80)