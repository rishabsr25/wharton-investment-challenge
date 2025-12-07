import numpy as np
import pandas as pd
from scipy.optimize import minimize
import json
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
# ============================================================================
# CONFIGURATION
# ============================================================================

# Modern plot styling
PLOT_TEMPLATE = "plotly_white"
PLOT_FONT = dict(family="Inter, Roboto, sans-serif", size=12)
COLOR_PALETTE = px.colors.qualitative.Set2

# ============================================================================
# LOAD PORTFOLIO CONFIGURATION
# ============================================================================

def load_portfolio_config(filename='portfolio_config.json'):
    """
    Load portfolio configuration from JSON file.
    Now includes bond_allocation as single source of truth.
    """
    with open(filename, 'r') as f:
        config = json.load(f)
    
    # Extract bond allocation from portfolio_metadata
    try:
        bond_allocation = config['portfolio_metadata']['bonds_allocation']
    except KeyError:
        raise ValueError(
            "Missing 'bonds_allocation' in portfolio_config.json under 'portfolio_metadata'. "
            "Please specify the bond allocation percentage (e.g., 0.19 for 19%)."
        )
    
    equity_allocation = 1.0 - bond_allocation
    
    sectors = config['sectors']
    sector_weights = config['sector_weights']
    holdings = config.get('holdings', {})  # NEW: Get holdings data
    
    # Flatten to get all assets
    all_assets = []
    for stocks in sectors.values():
        all_assets.extend(stocks)
    
    # Verify sector weights sum to equity allocation
    total_sector_weight = sum(sector_weights.values())
    if abs(total_sector_weight - equity_allocation) > 0.01:
        print(f"⚠️  Warning: Sector weights sum to {total_sector_weight:.2%}, "
              f"expected {equity_allocation:.2%}")
        print(f"   Scaling sector weights to match equity allocation...")
        scale_factor = equity_allocation / total_sector_weight
        sector_weights = {k: v * scale_factor for k, v in sector_weights.items()}
    
    print(f"\n✓ Portfolio loaded from {filename}")
    print(f"  Bond allocation: {bond_allocation:.1%}")
    print(f"  Equity allocation: {equity_allocation:.1%}")
    print(f"  Total assets: {len(all_assets)}")
    
    return all_assets, sectors, sector_weights, bond_allocation, holdings

# ============================================================================
# GENERATE COVARIANCE MATRIX
# ============================================================================

def generate_covariance_matrix(assets, sectors, use_historical=True, holdings=None):
    """
    Generate covariance matrix from historical data or simulation.
    Returns: Sigma (covariance matrix), volatilities (array)
    """
    n_assets = len(assets)
    
    # Try using holdings data first if provided and historical disabled
    if holdings and not use_historical:
        print("\nUsing volatilities from holdings data...")
        volatilities = np.zeros(n_assets)
        
        for sector, stocks_data in holdings.items():
            for ticker, data in stocks_data.items():
                if ticker in assets:
                    idx = assets.index(ticker)
                    volatilities[idx] = data.get('volatility', 0.22)
        
        # Build correlation matrix (assume 0.7 within-sector, 0.3 cross-sector)
        sector_indices = {}
        idx = 0
        for sector, stocks in sectors.items():
            n_stocks = len(stocks)
            sector_indices[sector] = list(range(idx, idx + n_stocks))
            idx += n_stocks
        
        corr_matrix = np.ones((n_assets, n_assets)) * 0.3  # Cross-sector
        np.fill_diagonal(corr_matrix, 1.0)
        
        for sector, indices in sector_indices.items():
            for i in indices:
                for j in indices:
                    if i != j:
                        corr_matrix[i, j] = 0.7  # Within-sector
        
        Sigma = np.outer(volatilities, volatilities) * corr_matrix
        
        print(f"✓ Covariance matrix from holdings data")
        print(f"  Volatility range: {volatilities.min():.2%} - {volatilities.max():.2%}")
        
        return Sigma, volatilities
    
    if use_historical:
        try:
            import yfinance as yf
            print("\nDownloading 5-year historical data...")
            
            data = yf.download(assets, period="5y", progress=False, auto_adjust=True)
            
            if len(assets) == 1:
                data = data[['Close']].rename(columns={'Close': assets[0]})
            else:
                data = data['Close']
            
            returns = data.pct_change().dropna()
            Sigma = returns.cov().values * 252  # Annualized
            volatilities = np.sqrt(np.diag(Sigma))
            
            print(f"✓ Historical covariance matrix calculated")
            print(f"  Average volatility: {volatilities.mean():.2%}")
            
            return Sigma, volatilities
            
        except Exception as e:
            print(f"✗ Error: {e}")
            print("  Falling back to simulation...")
    
    # Simulated covariance with realistic correlation structure
    print("Generating simulated covariance matrix...")
    np.random.seed(42)
    
    # Build sector indices
    sector_indices = {}
    idx = 0
    for sector, stocks in sectors.items():
        n_stocks = len(stocks)
        sector_indices[sector] = list(range(idx, idx + n_stocks))
        idx += n_stocks
    
    # Enhanced correlation matrix with varied correlations
    corr_matrix = np.eye(n_assets)
    
    # Within-sector correlations (varied, not uniform)
    for sector, indices in sector_indices.items():
        for i in indices:
            for j in indices:
                if i != j:
                    # Random correlation between 0.60-0.80 within sector
                    corr_matrix[i, j] = np.random.uniform(0.60, 0.80)
    
    # Cross-sector correlations (low but non-zero)
    # Group related sectors with higher cross-correlation
    related_sectors = {
        'Technology': ['Digital Infrastructure & Urban Operations'],
        'Clean Energy': ['Utilities'],
        'Construction/Infrastructure': ['Materials', 'Waste & Environmental']
    }
    
    for sector1, related_list in related_sectors.items():
        if sector1 in sector_indices:
            indices1 = sector_indices[sector1]
            for sector2 in related_list:
                if sector2 in sector_indices:
                    indices2 = sector_indices[sector2]
                    for i in indices1:
                        for j in indices2:
                            # Related sectors: 0.35-0.45 correlation
                            corr_matrix[i, j] = np.random.uniform(0.35, 0.45)
                            corr_matrix[j, i] = corr_matrix[i, j]
    
    # All other cross-sector: 0.15-0.30 correlation
    for i in range(n_assets):
        for j in range(n_assets):
            if i != j and corr_matrix[i, j] < 0.31:  # Not yet assigned
                sector_i = [s for s, idx_list in sector_indices.items() if i in idx_list][0]
                sector_j = [s for s, idx_list in sector_indices.items() if j in idx_list][0]
                if sector_i != sector_j:
                    corr_matrix[i, j] = np.random.uniform(0.15, 0.30)
                    corr_matrix[j, i] = corr_matrix[i, j]
    
    # Assign volatilities by sector with more variation
    vol_map = {
        'Technology': (0.22, 0.26),  # Range instead of fixed value
        'Construction/Infrastructure': (0.23, 0.27),
        'Waste & Environmental': (0.20, 0.24),
        'Materials': (0.18, 0.22),
        'Utilities': (0.19, 0.23),
        'Digital Infrastructure & Urban Operations': (0.26, 0.30),
        'Clean Energy': (0.28, 0.32)
    }
    
    volatilities = np.zeros(n_assets)
    for sector, indices in sector_indices.items():
        vol_range = vol_map.get(sector, (0.20, 0.24))
        for idx in indices:
            # Random volatility within sector-specific range
            volatilities[idx] = np.random.uniform(vol_range[0], vol_range[1])
    
    # Construct covariance matrix
    Sigma = np.outer(volatilities, volatilities) * corr_matrix
    
    # Ensure positive semi-definite (numerical stability)
    eigenvalues, eigenvectors = np.linalg.eigh(Sigma)
    eigenvalues = np.maximum(eigenvalues, 1e-8)  # Floor at small positive value
    Sigma = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
    
    print(f"✓ Simulated covariance matrix generated")
    print(f"  Volatility range: {volatilities.min():.2%} - {volatilities.max():.2%}")
    print(f"  Avg within-sector correlation: {np.mean([corr_matrix[i,j] for s, idx_list in sector_indices.items() for i in idx_list for j in idx_list if i<j]):.2f}")
    print(f"  Avg cross-sector correlation: {np.mean([corr_matrix[i,j] for i in range(n_assets) for j in range(i+1, n_assets) if not any(i in idx_list and j in idx_list for idx_list in sector_indices.values())]):.2f}")
    
    return Sigma, volatilities

# ============================================================================
# BLACK-LITTERMAN CORE: CORRECTED IMPLEMENTATION
# ============================================================================

def black_litterman_corrected(Pi, Sigma, P, Q, confidence_levels, tau=0.025):
    """
    CORRECTED Black-Litterman Model Implementation
    
    Mathematical Fixes:
    1. Tau: Represents uncertainty in equilibrium (standard = 0.025)
    2. Omega: Properly scaled by confidence using formula:
       Omega[k,k] = (tau * view_variance) / confidence[k]
    3. Returns BOTH posterior mean AND posterior covariance
    
    Parameters:
    -----------
    Pi : np.array
        Prior equilibrium expected returns (from reverse optimization)
    Sigma : np.array
        Prior covariance matrix
    P : np.array (n_views × n_assets)
        View pick matrix
    Q : np.array (n_views,)
        View expected returns
    confidence_levels : np.array (n_views,)
        Confidence in each view (0 to 1)
    tau : float
        Uncertainty scalar for prior (default 0.025 per He & Litterman 1999)
    
    Returns:
    --------
    E_R_post : np.array
        Posterior expected returns (combining prior + views)
    Sigma_post : np.array
        Posterior covariance matrix (accounting for view uncertainty)
    Omega : np.array
        View uncertainty matrix (for diagnostics)
    
    References:
    -----------
    He, G., & Litterman, R. (1999). The intuition behind Black-Litterman
    """
    
    n_views = len(Q)
    n_assets = len(Pi)
    
    # ==================================================
    # FIX 1: OMEGA MATRIX (CORRECTED FORMULA)
    # ==================================================
    # Standard approach: Omega[k,k] = (tau * P*Sigma*P') / confidence
    # Higher confidence → smaller Omega → views have more influence
    # Lower confidence → larger Omega → prior dominates
    
    Omega = np.zeros((n_views, n_views))
    
    for k in range(n_views):
        # View variance from projecting prior covariance onto view
        view_variance = np.dot(P[k, :], np.dot(Sigma, P[k, :]))
        
        # CORRECTED FORMULA:
        # Omega = (tau * view_variance) / confidence
        # Confidence must be > 0 to avoid division by zero
        conf = max(confidence_levels[k], 0.01)  # Floor at 1%
        
        Omega[k, k] = (tau * view_variance) / conf
    
    # ==================================================
    # FIX 2: POSTERIOR EXPECTED RETURNS
    # ==================================================
    # Black-Litterman posterior mean formula:
    # E[R] = [(τΣ)^(-1) + P'Ω^(-1)P]^(-1) × [(τΣ)^(-1)Π + P'Ω^(-1)Q]
    
    tau_Sigma_inv = np.linalg.inv(tau * Sigma)
    Omega_inv = np.linalg.inv(Omega)
    
    # Left term: posterior precision matrix inverse
    M_inv = np.linalg.inv(
        tau_Sigma_inv + np.dot(P.T, np.dot(Omega_inv, P))
    )
    
    # Right term: weighted combination of prior and views
    right_term = (
        np.dot(tau_Sigma_inv, Pi) +
        np.dot(P.T, np.dot(Omega_inv, Q))
    )
    
    # Posterior expected returns
    E_R_post = np.dot(M_inv, right_term)
    
    # ==================================================
    # FIX 3: POSTERIOR COVARIANCE (WAS MISSING!)
    # ==================================================
    # Posterior covariance accounts for reduced uncertainty after views
    # Formula: Σ_post = Σ + M^(-1)
    # where M^(-1) is the precision matrix inverse from above
    
    Sigma_post = Sigma + M_inv
    
    return E_R_post, Sigma_post, Omega

# ============================================================================
# REVERSE OPTIMIZATION FOR EQUILIBRIUM RETURNS
# ============================================================================

def compute_equilibrium_returns(w_prior, Sigma, risk_premium=0.08):
    """
    Reverse optimization to derive implied equilibrium returns.
    
    Formula: Π = λ × Σ × w
    where λ = market_risk_premium / market_variance
    
    This assumes the prior weights represent market equilibrium.
    """
    market_variance = np.dot(w_prior, np.dot(Sigma, w_prior))
    lambda_risk_aversion = risk_premium / market_variance
    
    Pi = lambda_risk_aversion * np.dot(Sigma, w_prior)
    
    print(f"\n✓ Equilibrium returns computed")
    print(f"  Risk aversion (λ): {lambda_risk_aversion:.2f}")
    print(f"  Market variance: {market_variance:.4f}")
    
    return Pi, lambda_risk_aversion

# ============================================================================
# BUILD VIEW MATRICES FROM CONFIG
# ============================================================================

def build_view_matrices(config, assets):
    """Build P, Q, confidence from views configuration in JSON."""
    views_config = config.get('views', {})
    
    if not views_config.get('enabled', False):
        print("\n⚠️  Views are disabled in config")
        return None, None, None, 0
    
    view_list = views_config.get('view_list', [])
    n_views_raw = len(view_list)
    n_assets = len(assets)
    
    if n_views_raw == 0:
        print("\n⚠️  No views found in config")
        return None, None, None, 0
    
    P = np.zeros((n_views_raw, n_assets))
    Q = np.zeros(n_views_raw)
    confidence = np.zeros(n_views_raw)
    
    valid_view_count = 0
    
    for k, view in enumerate(view_list):
        view_type = view.get('type', 'absolute')
        
        if view_type == 'absolute':
            tickers = view.get('tickers', [])
            valid_tickers = [t for t in tickers if t in assets]
            
            if not valid_tickers:
                continue
            
            for ticker in valid_tickers:
                idx = assets.index(ticker)
                P[valid_view_count, idx] = 1.0 / len(valid_tickers)
            
            Q[valid_view_count] = view.get('expected_return', 0.0)
            confidence[valid_view_count] = view.get('confidence', 50.0) / 100.0
            valid_view_count += 1
        
        elif view_type == 'relative':
            out_tickers = view.get('outperform_tickers', [])
            under_tickers = view.get('underperform_tickers', [])
            
            valid_out = [t for t in out_tickers if t in assets]
            valid_under = [t for t in under_tickers if t in assets]
            
            if not valid_out or not valid_under:
                continue
            
            for ticker in valid_out:
                idx = assets.index(ticker)
                P[valid_view_count, idx] = 1.0 / len(valid_out)
            
            for ticker in valid_under:
                idx = assets.index(ticker)
                P[valid_view_count, idx] = -1.0 / len(valid_under)
            
            Q[valid_view_count] = view.get('outperformance', 0.0)
            confidence[valid_view_count] = view.get('confidence', 50.0) / 100.0
            valid_view_count += 1
    
    # Trim to only valid views
    if valid_view_count == 0:
        print("\n⚠️  No valid views after filtering")
        return None, None, None, 0
    
    P = P[:valid_view_count]
    Q = Q[:valid_view_count]
    confidence = confidence[:valid_view_count]
    
    print(f"\n✓ Views loaded: {valid_view_count} valid views")
    print(f"  P shape: {P.shape}")
    print(f"  Q range: [{Q.min():.4f}, {Q.max():.4f}]")
    print(f"  Confidence range: [{confidence.min():.2%}, {confidence.max():.2%}]")
    
    return P, Q, confidence, valid_view_count

# ============================================================================
# PORTFOLIO OPTIMIZATION (CORRECTED)
# ============================================================================

def optimize_portfolio_max_sharpe(E_R, Sigma, rf_rate, equity_target, bounds):
    """
    CORRECTED: Maximum Sharpe Ratio Optimization
    
    Uses POSTERIOR expected returns but PRIOR covariance for optimization.
    This is standard practice: posterior Sigma includes view uncertainty
    which inflates risk estimates. Using prior Sigma is more conservative.
    
    Objective: Maximize (E[R] - rf) / σ
    Equivalent to: Minimize -Sharpe ratio
    """
    n_assets = len(E_R)
    
    def neg_sharpe_ratio(w):
        """Negative Sharpe ratio (for minimization)"""
        port_return = np.dot(w, E_R)
        port_vol = np.sqrt(np.dot(w, np.dot(Sigma, w)))  # Use PRIOR Sigma
        
        # Avoid division by zero
        if port_vol < 1e-10:
            return 1e10
        
        sharpe = (port_return - rf_rate) / port_vol
        return -sharpe  # Negative because we minimize
    
    # Constraint: weights sum to equity target
    constraints = [
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}
    ]
    
    # Initial guess: equal weight
    w0 = np.ones(n_assets) * (equity_target / n_assets)
    
    # Optimize
    result = minimize(
        neg_sharpe_ratio,
        w0,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000, 'ftol': 1e-9}
    )
    
    if not result.success:
        print(f"⚠️  Optimization warning: {result.message}")
    
    return result.x

# ============================================================================
# RISK DECOMPOSITION
# ============================================================================

def compute_risk_decomposition(weights, Sigma):
    """
    Compute risk contribution of each asset.
    
    Formula:
    - Marginal Contribution to Risk (MCR): ∂σ/∂w_i = (Σ×w) / σ
    - Risk Contribution (RC): w_i × MCR_i
    - Percentage Contribution: RC_i / σ
    """
    port_vol = np.sqrt(np.dot(weights, np.dot(Sigma, weights)))
    
    # Marginal contribution to risk
    mcr = np.dot(Sigma, weights) / port_vol
    
    # Risk contribution
    rc = weights * mcr
    
    # Percentage contribution
    pct_contrib = rc / port_vol
    
    return {
        'mcr': mcr,
        'risk_contribution': rc,
        'pct_contribution': pct_contrib,
        'port_vol': port_vol
    }

# ============================================================================
# VIEW IMPACT ANALYSIS
# ============================================================================

def analyze_view_impact(Pi, E_R_post, P, Q, assets):
    """
    Decompose how each view shifts posterior returns from prior.
    """
    n_views = len(Q)
    
    # Total shift from prior to posterior
    total_shift = E_R_post - Pi
    
    # Approximate contribution of each view
    # (Simplified: full decomposition requires recomputing BL n_views times)
    view_impacts = []
    
    for k in range(n_views):
        # Views affect returns through P matrix
        view_direction = P[k, :]
        view_strength = Q[k]
        
        # Simplified impact: direction × strength
        impact = view_direction * view_strength * 0.5  # Rough approximation
        
        view_impacts.append({
            'view_id': k + 1,
            'view_return': view_strength,
            'affected_assets': [assets[i] for i in np.where(np.abs(view_direction) > 0.01)[0]],
            'avg_impact': np.abs(impact).mean()
        })
    
    return view_impacts

# ============================================================================
# ROBUSTNESS ANALYSIS
# ============================================================================

def robustness_analysis(Pi, Sigma, P, Q, confidence_levels, w_prior, equity_target, rf_rate, bounds):
    """
    Test sensitivity to tau and confidence levels.
    """
    print("\n" + "=" * 80)
    print("ROBUSTNESS ANALYSIS")
    print("=" * 80)
    
    tau_values = [0.01, 0.025, 0.05, 0.10]
    results = []
    
    for tau in tau_values:
        E_R_post, Sigma_post, _ = black_litterman_corrected(
            Pi, Sigma, P, Q, confidence_levels, tau=tau
        )
        
        w_opt = optimize_portfolio_max_sharpe(E_R_post, Sigma, rf_rate, equity_target, bounds)
        
        port_return = np.dot(w_opt, E_R_post)
        port_vol = np.sqrt(np.dot(w_opt, np.dot(Sigma, w_opt)))
        sharpe = (port_return - rf_rate) / port_vol
        
        results.append({
            'tau': tau,
            'return': port_return,
            'volatility': port_vol,
            'sharpe': sharpe,
            'max_weight': w_opt.max(),
            'min_weight': w_opt.min()
        })
        
        print(f"  τ = {tau:.3f}: Return {port_return:.2%}, Vol {port_vol:.2%}, Sharpe {sharpe:.2f}")
    
    return pd.DataFrame(results)

# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def plot_prior_vs_posterior_returns(assets, Pi, E_R_post, sectors, sector_dict):
    """
    Plot 1: Prior vs Posterior Expected Returns
    """
    # Create sector labels
    sector_labels = []
    for asset in assets:
        for sector, stocks in sector_dict.items():
            if asset in stocks:
                sector_labels.append(sector)
                break
        else:
            sector_labels.append("Unknown")
    
    df = pd.DataFrame({
        'Asset': assets,
        'Sector': sector_labels,
        'Prior Return': Pi * 100,
        'Posterior Return': E_R_post * 100
    })
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='Prior (Equilibrium)',
        x=df['Asset'],
        y=df['Prior Return'],
        marker_color='lightblue',
        text=df['Prior Return'].round(1),
        textposition='outside',
        texttemplate='%{text}%'
    ))
    
    fig.add_trace(go.Bar(
        name='Posterior (After Views)',
        x=df['Asset'],
        y=df['Posterior Return'],
        marker_color='darkblue',
        text=df['Posterior Return'].round(1),
        textposition='outside',
        texttemplate='%{text}%'
    ))
    
    fig.update_layout(
        title=dict(
            text="<b>Prior vs Posterior Expected Returns</b><br><sub>Impact of investor views on equilibrium returns</sub>",
            font=dict(size=18)
        ),
        xaxis_title="Asset",
        yaxis_title="Expected Return (%)",
        barmode='group',
        template=PLOT_TEMPLATE,
        font=PLOT_FONT,
        hovermode='x unified',
        height=500
    )
    
    fig.show()
    return fig

def plot_allocation_comparison(assets, w_prior, w_post, w_optimal, sector_labels):
    """
    Plot 2: Allocation Comparison (Prior, Posterior, Optimized)
    """
    df = pd.DataFrame({
        'Asset': assets,
        'Sector': sector_labels,
        'Prior Weight': w_prior * 100,
        'Posterior Weight (BL)': w_post * 100,
        'Optimized Weight': w_optimal * 100
    })
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='Prior (Equal Sector)',
        x=df['Asset'],
        y=df['Prior Weight'],
        marker_color='lightgray'
    ))
    
    fig.add_trace(go.Bar(
        name='Posterior (BL)',
        x=df['Asset'],
        y=df['Posterior Weight (BL)'],
        marker_color='steelblue'
    ))
    
    fig.add_trace(go.Bar(
        name='Optimized (Max Sharpe)',
        x=df['Asset'],
        y=df['Optimized Weight'],
        marker_color='darkgreen'
    ))
    
    fig.update_layout(
        title=dict(
            text="<b>Portfolio Allocation Evolution</b><br><sub>From prior weights → BL posterior → final optimized</sub>",
            font=dict(size=18)
        ),
        xaxis_title="Asset",
        yaxis_title="Weight (%)",
        barmode='group',
        template=PLOT_TEMPLATE,
        font=PLOT_FONT,
        height=500
    )
    
    fig.show()
    return fig

def plot_efficient_frontier(E_R_post, Sigma, rf_rate, w_optimal):
    """
    Plot 3: Efficient Frontier using posterior returns and covariance
    """
    n_assets = len(E_R_post)
    n_portfolios = 50
    
    # Generate portfolios along frontier
    target_returns = np.linspace(E_R_post.min(), E_R_post.max(), n_portfolios)
    frontier_vols = []
    frontier_returns = []
    
    for target in target_returns:
        try:
            # Minimize variance for target return
            def portfolio_variance(w):
                return np.dot(w, np.dot(Sigma, w))
            
            constraints = [
                {'type': 'eq', 'fun': lambda w: np.sum(w) - equity_target},
                {'type': 'eq', 'fun': lambda w: np.dot(w, E_R_post) - target}
            ]
            
            bounds = tuple((0, 1) for _ in range(n_assets))
            w0 = np.ones(n_assets) / n_assets
            
            result = minimize(portfolio_variance, w0, method='SLSQP',
                            bounds=bounds, constraints=constraints)
            
            if result.success:
                vol = np.sqrt(portfolio_variance(result.x))
                frontier_vols.append(vol)
                frontier_returns.append(target)
        except:
            continue
    
    # Optimal portfolio stats
    opt_return = np.dot(w_optimal, E_R_post)
    opt_vol = np.sqrt(np.dot(w_optimal, np.dot(Sigma, w_optimal)))  # ✓ Must match frontier Sigma
    opt_sharpe = (opt_return - rf_rate) / opt_vol
    
    fig = go.Figure()
    
    # Frontier
    fig.add_trace(go.Scatter(
        x=np.array(frontier_vols) * 100,
        y=np.array(frontier_returns) * 100,
        mode='lines',
        name='Efficient Frontier',
        line=dict(color='blue', width=3)
    ))
    
    # Optimal portfolio
    fig.add_trace(go.Scatter(
        x=[opt_vol * 100],
        y=[opt_return * 100],
        mode='markers+text',
        name='Optimized Portfolio',
        marker=dict(size=15, color='red', symbol='star'),
        text=[f'Sharpe: {opt_sharpe:.2f}'],
        textposition='top center'
    ))
    
    fig.update_layout(
        title=dict(
            text="<b>Efficient Frontier</b><br><sub>Posterior mean-variance frontier with optimal portfolio</sub>",
            font=dict(size=18)
        ),
        xaxis_title="Volatility (%)",
        yaxis_title="Expected Return (%)",
        template=PLOT_TEMPLATE,
        font=PLOT_FONT,
        height=500
    )
    
    fig.show()
    return fig

def plot_risk_decomposition(assets, risk_data, sector_labels):
    """
    Plot 4: Risk Contribution by Asset
    """
    pct_contrib = risk_data['pct_contribution'] * 100
    
    df = pd.DataFrame({
        'Asset': assets,
        'Sector': sector_labels,
        'Risk Contribution (%)': pct_contrib
    })
    df = df.sort_values('Risk Contribution (%)', ascending=True)
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=df['Risk Contribution (%)'],
        y=df['Asset'],
        orientation='h',
        marker_color='coral',
        text=df['Risk Contribution (%)'].round(1),
        textposition='outside',
        texttemplate='%{text}%'
    ))
    
    fig.update_layout(
        title=dict(
            text="<b>Portfolio Risk Decomposition</b><br><sub>Percentage contribution to total portfolio risk</sub>",
            font=dict(size=18)
        ),
        xaxis_title="Risk Contribution (%)",
        yaxis_title="Asset",
        template=PLOT_TEMPLATE,
        font=PLOT_FONT,
        height=600
    )
    
    fig.show()
    return fig

def plot_correlation_heatmap(assets, Sigma_post):
    """
    Plot 5: Correlation Matrix from Posterior Covariance
    """
    # Convert covariance to correlation
    vols = np.sqrt(np.diag(Sigma))
    corr_matrix = Sigma_post / np.outer(vols, vols)
    
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix,
        x=assets,
        y=assets,
        colorscale='RdBu_r',
        zmid=0,
        text=np.round(corr_matrix, 2),
        texttemplate='%{text}',
        textfont=dict(size=10),
        colorbar=dict(title="Correlation")
    ))
    
    fig.update_layout(
        title=dict(
            text="<b>Asset Correlation Matrix</b><br><sub>Based on posterior covariance</sub>",
            font=dict(size=18)
        ),
        template=PLOT_TEMPLATE,
        font=PLOT_FONT,
        height=700,
        width=800
    )
    
    fig.show()
    return fig

# ============================================================================
# MAIN EXECUTION
# ============================================================================

# ============================================================================
# DASH DASHBOARD
# ============================================================================

def create_dash_app():
    """Create and configure the Dash application"""
    
    # Initialize Dash with Bootstrap theme
    app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
    
    # Load initial data
    filename = 'portfolio_config.json'
    assets, sector_dict, sector_weights, bond_allocation, holdings = load_portfolio_config(filename)
    
    with open(filename, 'r') as f:
        full_config = json.load(f)
    
    equity_target = 1.0 - bond_allocation
    n_assets = len(assets)
    
    # Build prior weights
    w_prior = np.zeros(n_assets)
    if holdings:
        for sector, stocks_data in holdings.items():
            for ticker, data in stocks_data.items():
                if ticker in assets:
                    idx = assets.index(ticker)
                    w_prior[idx] = data['weight']
    else:
        idx = 0
        for sector, stocks in sector_dict.items():
            n_stocks = len(stocks)
            weight_per_stock = sector_weights[sector] / n_stocks
            for i in range(n_stocks):
                w_prior[idx] = weight_per_stock
                idx += 1
    
    # Generate covariance matrix
    Sigma, volatilities = generate_covariance_matrix(assets, sector_dict, use_historical=True, holdings=holdings)
    
    # Compute equilibrium returns
    Pi, lambda_risk = compute_equilibrium_returns(w_prior, Sigma, risk_premium=0.08)
    
    # Get risk-free rate
    try:
        import yfinance as yf
        tnx = yf.Ticker("^TNX")
        rf_rate = tnx.history(period="1d")["Close"].iloc[-1] / 100
    except:
        rf_rate = 0.04
    
    # Build sector labels
    sector_labels = []
    for asset in assets:
        for sector, stocks in sector_dict.items():
            if asset in stocks:
                sector_labels.append(sector)
                break
        else:
            sector_labels.append("Unknown")
    
    # Store data in hidden divs for callbacks
    app.layout = dbc.Container([
        # Hidden stores
        html.Div(id='stored-data', style={'display': 'none'}, children=[
            html.Div(id='assets-store', **{'data-assets': ','.join(assets)}),
            html.Div(id='pi-store', **{'data-pi': ','.join(map(str, Pi))}),
            html.Div(id='sigma-store', **{'data-sigma': json.dumps(Sigma.tolist())}),
            html.Div(id='w-prior-store', **{'data-w-prior': ','.join(map(str, w_prior))}),
            html.Div(id='rf-store', **{'data-rf': str(rf_rate)}),
            html.Div(id='equity-target-store', **{'data-equity': str(equity_target)}),
            html.Div(id='sector-labels-store', **{'data-labels': ','.join(sector_labels)}),
            html.Div(id='volatilities-store', **{'data-vols': ','.join(map(str, volatilities))}),
        ]),
        
        # Header
        dbc.Row([
            dbc.Col([
                html.H1("Black-Litterman Portfolio Optimizer", 
                       style={'fontFamily': 'Inter, sans-serif', 'fontWeight': 'bold', 'marginTop': '20px'}),
                html.P("Bayesian portfolio optimization with investor views",
                      style={'fontFamily': 'Inter, sans-serif', 'color': '#666', 'fontSize': '16px'})
            ])
        ]),
        
        html.Hr(),
        
        # Control Panel
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H5("Configuration", style={'fontFamily': 'Inter, sans-serif', 'fontWeight': 'bold'}),
                        
                        html.Label("Tau (Prior Uncertainty)", style={'fontFamily': 'Inter, sans-serif', 'marginTop': '10px'}),
                        dcc.Dropdown(
                            id='tau-dropdown',
                            options=[
                                {'label': '0.01 (Low uncertainty)', 'value': 0.01},
                                {'label': '0.025 (Standard)', 'value': 0.025},
                                {'label': '0.05 (Medium uncertainty)', 'value': 0.05},
                                {'label': '0.10 (High uncertainty)', 'value': 0.10},
                                {'label': 'Custom', 'value': 'custom'}
                            ],
                            value=0.025,
                            style={'fontFamily': 'Inter, sans-serif'}
                        ),
                        html.Div(id='tau-custom-input', children=[
                            dcc.Input(
                                id='tau-custom-value',
                                type='number',
                                min=0.001,
                                max=0.5,
                                step=0.001,
                                placeholder='Enter tau (0.001-0.5)',
                                style={'width': '100%', 'marginTop': '5px', 'display': 'none'}
                            )
                        ], style={'marginTop': '5px'}),
                        
                        html.Label("Confidence Scaling", style={'fontFamily': 'Inter, sans-serif', 'marginTop': '15px'}),
                        dcc.Dropdown(
                            id='confidence-dropdown',
                            options=[
                                {'label': '50% (Low confidence)', 'value': 0.5},
                                {'label': '75% (Medium confidence)', 'value': 0.75},
                                {'label': '100% (Full confidence)', 'value': 1.0},
                                {'label': '125% (High confidence)', 'value': 1.25},
                                {'label': 'Custom', 'value': 'custom'}
                            ],
                            value=1.0,
                            style={'fontFamily': 'Inter, sans-serif'}
                        ),
                        html.Div(id='confidence-custom-input', children=[
                            dcc.Input(
                                id='confidence-custom-value',
                                type='number',
                                min=0.1,
                                max=2.0,
                                step=0.05,
                                placeholder='Enter confidence (0.1-2.0)',
                                style={'width': '100%', 'marginTop': '5px', 'display': 'none'}
                            )
                        ], style={'marginTop': '5px'}),
                        
                        html.Label("Position Bounds", style={'fontFamily': 'Inter, sans-serif', 'marginTop': '15px'}),
                        dcc.Dropdown(
                            id='bounds-dropdown',
                            options=[
                                {'label': 'Conservative (0-10%)', 'value': 'conservative'},
                                {'label': 'Moderate (0-15%)', 'value': 'moderate'},
                                {'label': 'Flexible (-5% to 20%)', 'value': 'flexible'},
                                {'label': 'Custom', 'value': 'custom'}
                            ],
                            value='moderate',
                            style={'fontFamily': 'Inter, sans-serif'}
                        ),
                        html.Div(id='bounds-custom-input', children=[
                            html.Label("Min Weight (%)", style={'fontFamily': 'Inter, sans-serif', 'fontSize': '11px', 'marginTop': '5px'}),
                            dcc.Input(
                                id='bounds-min-value',
                                type='number',
                                min=-50,
                                max=50,
                                step=0.01,
                                value=0,
                                placeholder='Min %',
                                style={'width': '100%', 'marginTop': '2px', 'display': 'none'}
                            ),
                            html.Label("Max Weight (%)", style={'fontFamily': 'Inter, sans-serif', 'fontSize': '11px', 'marginTop': '5px'}),
                            dcc.Input(
                                id='bounds-max-value',
                                type='number',
                                min=0,
                                max=100,
                                step=0.01,
                                value=15,
                                placeholder='Max %',
                                style={'width': '100%', 'marginTop': '2px', 'display': 'none'}
                            )
                        ], style={'marginTop': '5px'}),
                        
                        html.Label("Sectors to Include", style={'fontFamily': 'Inter, sans-serif', 'marginTop': '15px'}),
                        dcc.Checklist(
                            id='sector-checklist',
                            options=[{'label': s, 'value': s} for s in sector_dict.keys()],
                            value=list(sector_dict.keys()),
                            style={'fontFamily': 'Inter, sans-serif'},
                            labelStyle={'display': 'block', 'marginTop': '5px'}
                        ),
                    ])
                ], style={'marginBottom': '20px'})
            ], width=12, lg=3),
            
            # Left Column - Analytics
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H5("Prior vs Posterior Returns", style={'fontFamily': 'Inter, sans-serif', 'fontWeight': 'bold'}),
                        dcc.Graph(id='returns-chart')
                    ])
                ], style={'marginBottom': '20px'}),
                
                dbc.Card([
                    dbc.CardBody([
                        html.H5("Allocation Evolution", style={'fontFamily': 'Inter, sans-serif', 'fontWeight': 'bold'}),
                        dcc.Graph(id='allocation-chart')
                    ])
                ], style={'marginBottom': '20px'}),
                
                dbc.Card([
                    dbc.CardBody([
                        html.H5("Efficient Frontier", style={'fontFamily': 'Inter, sans-serif', 'fontWeight': 'bold'}),
                        dcc.Graph(id='frontier-chart')
                    ])
                ], style={'marginBottom': '20px'}),
                
                dbc.Card([
                    dbc.CardBody([
                        html.H5("Risk Decomposition", style={'fontFamily': 'Inter, sans-serif', 'fontWeight': 'bold'}),
                        dcc.Graph(id='risk-chart')
                    ])
                ], style={'marginBottom': '20px'}),
            ], width=12, lg=5),
            
            # Right Column - Diagnostics
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H5("Correlation Matrix", style={'fontFamily': 'Inter, sans-serif', 'fontWeight': 'bold'}),
                        dcc.Graph(id='correlation-chart')
                    ])
                ], style={'marginBottom': '20px'}),
                
                dbc.Card([
                    dbc.CardBody([
                        html.H5("Sector Breakdown", style={'fontFamily': 'Inter, sans-serif', 'fontWeight': 'bold'}),
                        dcc.Graph(id='sector-chart')
                    ])
                ], style={'marginBottom': '20px'}),
                
                dbc.Card([
                    dbc.CardBody([
                        html.H5("Portfolio Statistics", style={'fontFamily': 'Inter, sans-serif', 'fontWeight': 'bold'}),
                        html.Div(id='stats-table')
                    ])
                ], style={'marginBottom': '20px'}),
            ], width=12, lg=4),
        ])
    ], fluid=True, style={'backgroundColor': '#f8f9fa', 'padding': '20px'})
    
    # ============================================================================
    # CALLBACKS
    # ============================================================================
    
    # Callback to show/hide tau custom input
    @app.callback(
        Output('tau-custom-value', 'style'),
        Input('tau-dropdown', 'value')
    )
    def toggle_tau_custom(tau_value):
        if tau_value == 'custom':
            return {'width': '100%', 'marginTop': '5px', 'display': 'block'}
        return {'width': '100%', 'marginTop': '5px', 'display': 'none'}

    # Callback to show/hide confidence custom input
    @app.callback(
        Output('confidence-custom-value', 'style'),
        Input('confidence-dropdown', 'value')
    )
    def toggle_confidence_custom(conf_value):
        if conf_value == 'custom':
            return {'width': '100%', 'marginTop': '5px', 'display': 'block'}
        return {'width': '100%', 'marginTop': '5px', 'display': 'none'}

    # Callback to show/hide bounds custom inputs
    @app.callback(
        [Output('bounds-min-value', 'style'),
         Output('bounds-max-value', 'style')],
        Input('bounds-dropdown', 'value')
    )
    def toggle_bounds_custom(bounds_value):
        if bounds_value == 'custom':
            show_style = {'width': '100%', 'marginTop': '2px', 'display': 'block'}
            return show_style, show_style
        hide_style = {'width': '100%', 'marginTop': '2px', 'display': 'none'}
        return hide_style, hide_style
    
    @app.callback(
        [Output('returns-chart', 'figure'),
         Output('allocation-chart', 'figure'),
         Output('frontier-chart', 'figure'),
         Output('risk-chart', 'figure'),
         Output('correlation-chart', 'figure'),
         Output('sector-chart', 'figure'),
         Output('stats-table', 'children')],
        [Input('tau-dropdown', 'value'),
         Input('tau-custom-value', 'value'),
         Input('confidence-dropdown', 'value'),
         Input('confidence-custom-value', 'value'),
         Input('bounds-dropdown', 'value'),
         Input('bounds-min-value', 'value'),
         Input('bounds-max-value', 'value'),
         Input('sector-checklist', 'value')],
        [State('assets-store', 'data-assets'),
         State('pi-store', 'data-pi'),
         State('sigma-store', 'data-sigma'),
         State('w-prior-store', 'data-w-prior'),
         State('rf-store', 'data-rf'),
         State('equity-target-store', 'data-equity'),
         State('sector-labels-store', 'data-labels'),
         State('volatilities-store', 'data-vols')]
    )
    def update_dashboard(tau, tau_custom, conf_scale, conf_custom, bounds_choice, 
                         bounds_min, bounds_max, selected_sectors,
                        assets_str, pi_str, sigma_json, w_prior_str, 
                        rf_str, equity_str, labels_str, vols_str):
        
        # Handle custom tau
        if tau == 'custom':
            tau = tau_custom if tau_custom is not None else 0.025
        
        # Handle custom confidence
        if conf_scale == 'custom':
            conf_scale = conf_custom if conf_custom is not None else 1.0
        
        # Parse stored data
        assets_list = assets_str.split(',')
        Pi_full = np.array([float(x) for x in pi_str.split(',')])
        Sigma_full = np.array(json.loads(sigma_json))
        w_prior_full = np.array([float(x) for x in w_prior_str.split(',')])
        rf_rate = float(rf_str)
        equity_target = float(equity_str)
        sector_labels_full = labels_str.split(',')
        volatilities_full = np.array([float(x) for x in vols_str.split(',')])
        
        # Filter by selected sectors
        mask = np.array([sector_labels_full[i] in selected_sectors for i in range(len(assets_list))])
        assets_filtered = [a for i, a in enumerate(assets_list) if mask[i]]
        Pi = Pi_full[mask]
        Sigma = Sigma_full[np.ix_(mask, mask)]
        w_prior = w_prior_full[mask]
        w_prior = w_prior / w_prior.sum() # Renormalize
        sector_labels = [s for i, s in enumerate(sector_labels_full) if mask[i]]
        volatilities = volatilities_full[mask]
        
        n_assets = len(assets_filtered)
        
        # Load views from config
        with open('portfolio_config.json', 'r') as f:
            full_config = json.load(f)
        
        P, Q, confidence_base, n_views = build_view_matrices(full_config, assets_filtered)
        
        # Run Black-Litterman
        if n_views > 0 and P is not None:
            # Scale confidence by user setting
            confidence_scaled = confidence_base * conf_scale
            E_R_post, Sigma_post, Omega = black_litterman_corrected(
                Pi, Sigma, P, Q, confidence_scaled, tau=tau
            )
        else:
            # No views - use equilibrium
            print("⚠️  No valid views, using equilibrium returns")
            E_R_post = Pi.copy()
            Sigma_post = Sigma.copy()
        
        # Set bounds
        if bounds_choice == 'custom':
            bounds_min_val = bounds_min / 100 if bounds_min is not None else 0
            bounds_max_val = bounds_max / 100 if bounds_max is not None else 0.15
            bounds = tuple((bounds_min_val, bounds_max_val) for _ in range(n_assets))
        elif bounds_choice == 'conservative':
            bounds = tuple((0, 0.10) for _ in range(n_assets))
        elif bounds_choice == 'flexible':
            bounds = tuple((-0.05, 0.20) for _ in range(n_assets))
        else:
            bounds = tuple((0, 0.15) for _ in range(n_assets))
        
        # Optimize
        w_optimal = optimize_portfolio_max_sharpe(E_R_post, Sigma, rf_rate, equity_target, bounds)
        
        # Risk decomposition
        risk_data = compute_risk_decomposition(w_optimal, Sigma)
        
        # ========== FIGURE 1: Returns Chart ==========
        df_returns = pd.DataFrame({
            'Asset': assets_filtered,
            'Sector': sector_labels,
            'Prior Return': Pi * 100,
            'Posterior Return': E_R_post * 100
        })
        
        fig_returns = go.Figure()
        fig_returns.add_trace(go.Bar(
            name='Prior (Equilibrium)',
            x=df_returns['Asset'],
            y=df_returns['Prior Return'],
            marker_color='#7EB6D5',
            hovertemplate='<b>%{x}</b><br>Sector: %{customdata}<br>Prior: %{y:.2f}%<extra></extra>',
            customdata=df_returns['Sector']
        ))
        fig_returns.add_trace(go.Bar(
            name='Posterior (After Views)',
            x=df_returns['Asset'],
            y=df_returns['Posterior Return'],
            marker_color='#2E5F8A',
            hovertemplate='<b>%{x}</b><br>Sector: %{customdata}<br>Posterior: %{y:.2f}%<extra></extra>',
            customdata=df_returns['Sector']
        ))
        fig_returns.update_layout(
            barmode='group',
            template='plotly_white',
            font=dict(family='Inter, sans-serif', size=11),
            xaxis_title="Asset",
            yaxis_title="Expected Return (%)",
            hovermode='x unified',
            margin=dict(l=40, r=20, t=40, b=40),
            showlegend=True,
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
        )
        
        # ========== FIGURE 2: Allocation Chart ==========
        w_post_unopt = w_prior * (1 + (E_R_post - Pi) / Pi.mean())
        w_post_unopt = w_post_unopt / w_post_unopt.sum() * equity_target
        
        df_alloc = pd.DataFrame({
            'Asset': assets_filtered,
            'Sector': sector_labels,
            'Prior': w_prior * 100,
            'Posterior': w_post_unopt * 100,
            'Optimized': w_optimal * 100
        })
        
        fig_alloc = go.Figure()
        fig_alloc.add_trace(go.Bar(name='Prior', x=df_alloc['Asset'], y=df_alloc['Prior'], 
                                   marker_color='#B8B8B8',
                                   hovertemplate='<b>%{x}</b><br>Prior: %{y:.2f}%<extra></extra>'))
        fig_alloc.add_trace(go.Bar(name='Posterior (BL)', x=df_alloc['Asset'], y=df_alloc['Posterior'], 
                                   marker_color='#7EB6D5',
                                   hovertemplate='<b>%{x}</b><br>Posterior: %{y:.2f}%<extra></extra>'))
        fig_alloc.add_trace(go.Bar(name='Optimized', x=df_alloc['Asset'], y=df_alloc['Optimized'], 
                                   marker_color='#2E7D32',
                                   hovertemplate='<b>%{x}</b><br>Optimized: %{y:.2f}%<extra></extra>'))
        fig_alloc.update_layout(
            barmode='group',
            template='plotly_white',
            font=dict(family='Inter, sans-serif', size=11),
            xaxis_title="Asset",
            yaxis_title="Weight (%)",
            margin=dict(l=40, r=20, t=40, b=40),
            showlegend=True,
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
        )
        
        # ========== FIGURE 3: Efficient Frontier ==========
        n_portfolios = 100  # Points on the efficient frontier
        n_random = 2000  # Random inefficient portfolios
        target_returns = np.linspace(E_R_post.min(), E_R_post.max(), n_portfolios)
        frontier_vols = []
        frontier_returns = []
        frontier_sharpes = []
        
        # Generate efficient frontier
        for target in target_returns:
            try:
                def portfolio_variance(w):
                    return np.dot(w, np.dot(Sigma, w))
                
                constraints = [
                    {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
                    {'type': 'eq', 'fun': lambda w: np.dot(w, E_R_post) - target}
                ]
                
                result = minimize(portfolio_variance, w_prior, method='SLSQP',
                                bounds=tuple((0, 1) for _ in range(n_assets)), 
                                constraints=constraints, options={'maxiter': 500})
                
                if result.success:
                    vol = np.sqrt(portfolio_variance(result.x))
                    sharpe = (target - rf_rate) / vol
                    frontier_vols.append(vol)
                    frontier_returns.append(target)
                    frontier_sharpes.append(sharpe)
            except:
                continue
        
        # Generate random portfolios (MORE SPREAD OUT)
        # np.random.seed(42)  # Remove seed for true randomness
        random_vols = []
        random_returns = []
        random_sharpes = []
        
        for _ in range(n_random):
            choice = np.random.random()
            
            # Method 1: Power-law distribution (40% chance) - creates more extreme portfolios
            if choice < 0.4:
                random_weights = np.random.power(0.5, size=n_assets)  # Low power = more variety
                random_weights = random_weights / random_weights.sum()
            
            # Method 2: Concentrated portfolios (30% chance)
            elif choice < 0.7:
                random_weights = np.zeros(n_assets)
                # Pick 1-5 random assets to concentrate in
                n_concentrated = np.random.randint(1, min(6, n_assets + 1))
                selected = np.random.choice(n_assets, n_concentrated, replace=False)
                weights_temp = np.random.exponential(scale=1.5, size=n_concentrated)
                random_weights[selected] = weights_temp / weights_temp.sum()
            
            # Method 3: Dirichlet distribution (20% chance) - natural for weights
            elif choice < 0.9:
                alpha = np.random.uniform(0.3, 2.0, size=n_assets)  # Low alpha = more extreme
                random_weights = np.random.dirichlet(alpha)
            
            # Method 4: Extreme single-asset portfolios (10% chance)
            else:
                random_weights = np.zeros(n_assets)
                main_asset = np.random.randint(0, n_assets)
                random_weights[main_asset] = np.random.uniform(0.6, 1.0)
                remaining = 1.0 - random_weights[main_asset]
                if remaining > 0:
                    other_weights = np.random.random(n_assets - 1)
                    other_weights = other_weights / other_weights.sum() * remaining
                    idx = 0
                    for i in range(n_assets):
                        if i != main_asset:
                            random_weights[i] = other_weights[idx]
                            idx += 1
            
            # Calculate portfolio metrics
            port_return = np.dot(random_weights, E_R_post)
            port_vol = np.sqrt(np.dot(random_weights, np.dot(Sigma, random_weights)))
            port_sharpe = (port_return - rf_rate) / port_vol
            
            random_vols.append(port_vol)
            random_returns.append(port_return)
            random_sharpes.append(port_sharpe)
        
        opt_return = np.dot(w_optimal, E_R_post)
        opt_vol = np.sqrt(np.dot(w_optimal, np.dot(Sigma, w_optimal)))
        opt_sharpe = (opt_return - rf_rate) / opt_vol
        
        fig_frontier = go.Figure()
        
        # Add random portfolios (inefficient - shown first so they're behind)
        fig_frontier.add_trace(go.Scatter(
            x=np.array(random_vols) * 100,
            y=np.array(random_returns) * 100,
            mode='markers',
            name='Random Portfolios',
            marker=dict(
                size=6,
                color=random_sharpes,
                colorscale='Greys',
                opacity=0.4,
                showscale=False,
                line=dict(width=0)
            ),
            hovertemplate='<b>Random Portfolio</b><br>Vol: %{x:.2f}%<br>Return: %{y:.2f}%<br>Sharpe: %{marker.color:.2f}<extra></extra>',
            showlegend=True
        ))
        
        # Add efficient frontier scatter points
        fig_frontier.add_trace(go.Scatter(
            x=np.array(frontier_vols) * 100,
            y=np.array(frontier_returns) * 100,
            mode='markers',
            name='Efficient Portfolios',
            marker=dict(
                size=0,
                opacity=0,
                color=frontier_sharpes,
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(
                    title=dict(
                        text="Sharpe<br>Ratio",
                        side='right'
                    ),
                    tickmode='linear',
                    tick0=0,
                    dtick=0.5
                ),
                line=dict(width=0.5, color='white')
            ),
            hovertemplate='<b>Efficient Portfolio</b><br>Vol: %{x:.2f}%<br>Return: %{y:.2f}%<br>Sharpe: %{marker.color:.2f}<extra></extra>',
            showlegend=False
        ))
        
        # Add line connecting efficient frontier
        # Add line connecting efficient frontier (colored by Sharpe ratio using segments)
        fig_frontier.add_trace(go.Scatter(
            x=np.array(frontier_vols) * 100,
            y=np.array(frontier_returns) * 100,
            mode='markers+lines',
            name='Efficient Frontier',
            marker=dict(
                size=8,
                color=frontier_sharpes,
                colorscale='Viridis',
                showscale=False,
                line=dict(width=0)
            ),
            line=dict(width=2, color='rgba(0,0,0,0.3)'),
            hoverinfo='skip',
            showlegend=False
        ))
        
        # Add optimal portfolio star
        fig_frontier.add_trace(go.Scatter(
            x=[opt_vol * 100],
            y=[opt_return * 100],
            mode='markers',
            name=f'Optimal (Sharpe: {opt_sharpe:.2f})',
            marker=dict(size=18, color='#D32F2F', symbol='star', line=dict(width=2, color='white')),
            hovertemplate='<b>Optimal Portfolio</b><br>Vol: %{x:.2f}%<br>Return: %{y:.2f}%<br>Sharpe: ' + f'{opt_sharpe:.2f}<extra></extra>'
        ))
        
        fig_frontier.update_layout(
            template='plotly_white',
            font=dict(family='Inter, sans-serif', size=11),
            xaxis_title="Volatility (%)",
            yaxis_title="Expected Return (%)",
            margin=dict(l=40, r=20, t=40, b=40),
            showlegend=True,
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
        )
        
        # ========== FIGURE 4: Risk Decomposition ==========
        df_risk = pd.DataFrame({
            'Asset': assets_filtered,
            'Sector': sector_labels,
            'Risk Contribution': risk_data['pct_contribution'] * 100,
            'Weight': w_optimal * 100
        }).sort_values('Risk Contribution', ascending=True)
        
        fig_risk = go.Figure()
        fig_risk.add_trace(go.Bar(
            x=df_risk['Risk Contribution'],
            y=df_risk['Asset'],
            orientation='h',
            marker_color='#FF7043',
            hovertemplate='<b>%{y}</b><br>Risk Contrib: %{x:.2f}%<br>Weight: %{customdata:.2f}%<extra></extra>',
            customdata=df_risk['Weight']
        ))
        fig_risk.update_layout(
            template='plotly_white',
            font=dict(family='Inter, sans-serif', size=11),
            xaxis_title="Risk Contribution (%)",
            yaxis_title="",
            margin=dict(l=80, r=20, t=40, b=40),
            showlegend=False
        )
        
        # ========== FIGURE 5: Correlation Heatmap ==========
        vols_post = np.sqrt(np.diag(Sigma_post))
        corr_matrix = Sigma_post / np.outer(vols_post, vols_post)
        
        fig_corr = go.Figure(data=go.Heatmap(
            z=corr_matrix,
            x=assets_filtered,
            y=assets_filtered,
            colorscale='RdBu_r',
            zmid=0,
            zmin=-1,
            zmax=1,
            text=np.round(corr_matrix, 2),
            texttemplate='%{text}',
            textfont=dict(size=9),
            colorbar=dict(title=dict(text="Correlation", side='right')),
            hovertemplate='%{x} vs %{y}<br>Correlation: %{z:.3f}<extra></extra>'
        ))
        fig_corr.update_layout(
            template='plotly_white',
            font=dict(family='Inter, sans-serif', size=10),
            margin=dict(l=80, r=20, t=40, b=80),
            xaxis=dict(side='bottom'),
            height=500
        )
        
        # ========== FIGURE 6: Sector Breakdown ==========
        sector_alloc = {}
        for i, sector in enumerate(sector_labels):
            sector_alloc[sector] = sector_alloc.get(sector, 0) + w_optimal[i]
        
        df_sector = pd.DataFrame({
            'Sector': list(sector_alloc.keys()),
            'Weight': [v * 100 for v in sector_alloc.values()]
        }).sort_values('Weight', ascending=False)
        
        fig_sector = go.Figure(data=[go.Pie(
            labels=df_sector['Sector'],
            values=df_sector['Weight'],
            hole=0.4,
            marker=dict(colors=['#2E5F8A', '#7EB6D5', '#2E7D32', '#66BB6A', '#FF7043', '#FFA726', '#8E24AA']),
            texttemplate='%{label}<br>%{value:.1f}%',
            hovertemplate='<b>%{label}</b><br>Weight: %{value:.2f}%<extra></extra>'
        )])
        fig_sector.update_layout(
            template='plotly_white',
            font=dict(family='Inter, sans-serif', size=11),
            margin=dict(l=20, r=20, t=40, b=20),
            showlegend=False
        )
        
        # ========== STATS TABLE ==========
        port_return_prior = np.dot(w_prior, E_R_post)
        port_vol_prior = np.sqrt(np.dot(w_prior, np.dot(Sigma, w_prior)))
        sharpe_prior = (port_return_prior - rf_rate) / port_vol_prior
        
        stats_table = dbc.Table([
            html.Thead(html.Tr([
                html.Th("Metric", style={'fontFamily': 'Inter, sans-serif', 'fontWeight': 'bold'}),
                html.Th("Prior", style={'fontFamily': 'Inter, sans-serif'}),
                html.Th("Optimal", style={'fontFamily': 'Inter, sans-serif'}),
                html.Th("Δ", style={'fontFamily': 'Inter, sans-serif'})
            ])),
            html.Tbody([
                html.Tr([
                    html.Td("Expected Return", style={'fontFamily': 'Inter, sans-serif'}),
                    html.Td(f"{port_return_prior:.2%}", style={'fontFamily': 'Inter, sans-serif'}),
                    html.Td(f"{opt_return:.2%}", style={'fontFamily': 'Inter, sans-serif'}),
                    html.Td(f"{opt_return - port_return_prior:+.2%}", 
                           style={'fontFamily': 'Inter, sans-serif', 'color': '#2E7D32' if opt_return > port_return_prior else '#D32F2F'})
                ]),
                html.Tr([
                    html.Td("Volatility", style={'fontFamily': 'Inter, sans-serif'}),
                    html.Td(f"{port_vol_prior:.2%}", style={'fontFamily': 'Inter, sans-serif'}),
                    html.Td(f"{opt_vol:.2%}", style={'fontFamily': 'Inter, sans-serif'}),
                    html.Td(f"{opt_vol - port_vol_prior:+.2%}", 
                           style={'fontFamily': 'Inter, sans-serif', 'color': '#D32F2F' if opt_vol > port_vol_prior else '#2E7D32'})
                ]),
                html.Tr([
                    html.Td("Sharpe Ratio", style={'fontFamily': 'Inter, sans-serif'}),
                    html.Td(f"{sharpe_prior:.2f}", style={'fontFamily': 'Inter, sans-serif'}),
                    html.Td(f"{opt_sharpe:.2f}", style={'fontFamily': 'Inter, sans-serif'}),
                    html.Td(f"{opt_sharpe - sharpe_prior:+.2f}", 
                           style={'fontFamily': 'Inter, sans-serif', 'color': '#2E7D32' if opt_sharpe > sharpe_prior else '#D32F2F'})
                ]),
                html.Tr([
                    html.Td("Max Weight", style={'fontFamily': 'Inter, sans-serif'}),
                    html.Td(f"{w_prior.max():.2%}", style={'fontFamily': 'Inter, sans-serif'}),
                    html.Td(f"{w_optimal.max():.2%}", style={'fontFamily': 'Inter, sans-serif'}),
                    html.Td("—", style={'fontFamily': 'Inter, sans-serif'})
                ]),
            ])
        ], bordered=True, hover=True, size='sm', style={'fontFamily': 'Inter, sans-serif', 'fontSize': '12px'})
        
        return fig_returns, fig_alloc, fig_frontier, fig_risk, fig_corr, fig_sector, stats_table
    
    return app

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Launch the dashboard automatically"""
    print("=" * 80)
    print("LAUNCHING BLACK-LITTERMAN DASHBOARD")
    print("=" * 80)
    app = create_dash_app()
    app.run(debug=True, port=8050)

if __name__ == "__main__":
    main()