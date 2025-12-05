import numpy as np
import pandas as pd
from scipy.optimize import minimize
import json
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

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
        {'type': 'eq', 'fun': lambda w: np.sum(w) - equity_target}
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
        
        w_opt = optimize_portfolio_max_sharpe(E_R_post, Sigma, Sigma_post, rf_rate, equity_target, bounds)
        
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

def plot_efficient_frontier(E_R_post, Sigma_post, rf_rate, w_optimal):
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
                return np.dot(w, np.dot(Sigma_post, w))
            
            constraints = [
                {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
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
    opt_vol = np.sqrt(np.dot(w_optimal, np.dot(Sigma_post, w_optimal)))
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
    vols = np.sqrt(np.diag(Sigma_post))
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

def main():
    print("=" * 80)
    print("BLACK-LITTERMAN PORTFOLIO OPTIMIZER (FULLY CORRECTED)")
    print("Connor Barwin - Make the World Better Foundation")
    print("=" * 80)
    
    # Load configuration
    filename = 'portfolio_config.json'
    assets, sector_dict, sector_weights, bond_allocation, holdings = load_portfolio_config(filename)
    
    equity_target = 1.0 - bond_allocation
    n_assets = len(assets)
    
    # Build prior weights from holdings data
    w_prior = np.zeros(n_assets)
    
    if holdings:
        print("\n✓ Using actual weights from 'holdings' section")
        for sector, stocks_data in holdings.items():
            for ticker, data in stocks_data.items():
                if ticker in assets:
                    idx = assets.index(ticker)
                    w_prior[idx] = data['weight']
    else:
        print("\n⚠️  No 'holdings' found, using equal weights within sectors")
        idx = 0
        for sector, stocks in sector_dict.items():
            n_stocks = len(stocks)
            weight_per_stock = sector_weights[sector] / n_stocks
            for i in range(n_stocks):
                w_prior[idx] = weight_per_stock
                idx += 1
    
    print(f"\n✓ Prior weights calculated (sum = {w_prior.sum():.2%})")
    # Generate covariance matrix
    Sigma, volatilities = generate_covariance_matrix(assets, sector_dict, use_historical=True, holdings=holdings)
    
    # Compute equilibrium returns
    Pi, lambda_risk = compute_equilibrium_returns(w_prior, Sigma, risk_premium=0.08)
    
    # Get risk-free rate
    try:
        import yfinance as yf
        tnx = yf.Ticker("^TNX")
        rf_rate = tnx.history(period="1d")["Close"].iloc[-1] / 100
        print(f"\n✓ Risk-free rate: {rf_rate:.2%}")
    except:
        rf_rate = 0.04
        print(f"\n✓ Using default risk-free rate: {rf_rate:.2%}")
    
    # User views input
    print("\n" + "=" * 80)
    print("INVESTMENT VIEWS")
    print("=" * 80)
    
    n_views = int(input("\nHow many views? (enter 0 for no views): "))
    
    if n_views == 0:
        print("No views specified. Using equilibrium returns.")
        P = np.zeros((1, n_assets))
        Q = np.array([0.0])
        confidence_levels = np.array([0.0])
        E_R_post = Pi.copy()
        Sigma_post = Sigma.copy()
    else:
        P = np.zeros((n_views, n_assets))
        Q = np.zeros(n_views)
        confidence_levels = np.zeros(n_views)
        
        for k in range(n_views):
            print(f"\n--- View {k+1} ---")
            view_type = input("Absolute (1) or Relative (2)? ")
            
            if view_type == '1':
                tickers = input("Tickers (comma-separated): ").upper().split(',')
                tickers = [t.strip() for t in tickers]
                
                for ticker in tickers:
                    if ticker in assets:
                        idx = assets.index(ticker)
                        P[k, idx] = 1.0 / len(tickers)
                
                expected_return = float(input("Expected return (decimal): "))
                Q[k] = expected_return
            
            else:
                out_tickers = input("Outperforming tickers: ").upper().split(',')
                under_tickers = input("Underperforming tickers: ").upper().split(',')
                
                for ticker in out_tickers:
                    ticker = ticker.strip()
                    if ticker in assets:
                        P[k, assets.index(ticker)] = 1.0 / len(out_tickers)
                
                for ticker in under_tickers:
                    ticker = ticker.strip()
                    if ticker in assets:
                        P[k, assets.index(ticker)] = -1.0 / len(under_tickers)
                
                outperformance = float(input("Expected outperformance (decimal): "))
                Q[k] = outperformance
            
            conf = float(input("Confidence (0-100): "))
            confidence_levels[k] = conf / 100.0
        
        # CORRECTED Black-Litterman
        E_R_post, Sigma_post, Omega = black_litterman_corrected(
            Pi, Sigma, P, Q, confidence_levels, tau=0.025
        )
        
        print("\n✓ Black-Litterman posterior calculated")
        print(f"  Omega matrix diagonal: {np.diag(Omega)}")

    # ============================================================================
    # POSITION BOUNDS CONFIGURATION
    # ============================================================================
    
    print("\n" + "=" * 80)
    print("POSITION BOUNDS CONFIGURATION")
    print("=" * 80)
    print("Options:")
    print("  1. Conservative (0% to 10% per stock)")
    print("  2. Moderate (0% to 15% per stock)")
    print("  3. Flexible (-5% to 20% per stock, allows small shorts)")
    print("  4. Custom bounds")
    
    while True:
        bounds_choice = input("\nSelect option (1-4, default=2): ").strip()
        if bounds_choice in ['1', '2', '3', '4', '']:
            bounds_choice = bounds_choice or '2'
            break
        print("Please enter 1, 2, 3, or 4")
    
    if bounds_choice == '1':
        bounds = tuple((0, 0.10) for _ in range(n_assets))
        print("✓ Using conservative bounds: 0% to 10%")
    elif bounds_choice == '2':
        bounds = tuple((0, 0.15) for _ in range(n_assets))
        print("✓ Using moderate bounds: 0% to 15%")
    elif bounds_choice == '3':
        bounds = tuple((-0.05, 0.20) for _ in range(n_assets))
        print("✓ Using flexible bounds: -5% to 20% (small shorts allowed)")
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
    
    # CORRECTED Optimization (uses prior Sigma!)
    w_optimal = optimize_portfolio_max_sharpe(E_R_post, Sigma, Sigma_post, rf_rate, equity_target, bounds)
    
    print("\n✓ Portfolio optimized")
    
    # Risk decomposition (use prior Sigma for consistency)
    risk_data = compute_risk_decomposition(w_optimal, Sigma)
    
    # ============================================================================
    # RESULTS
    # ============================================================================
    
    print("\n" + "=" * 80)
    print("BLACK-LITTERMAN OPTIMAL WEIGHTS")
    print("=" * 80)
    print(f"{'Asset':<10s} {'Sector':<30s} {'Prior':<10s} {'BL Opt':<10s} {'Change':<10s}")
    print("-" * 80)
    
    # Build sector labels
    sector_labels = []
    for asset in assets:
        for sector, stocks in sector_dict.items():
            if asset in stocks:
                sector_labels.append(sector)
                break
        else:
            sector_labels.append("Unknown")
    
    # Print individual asset weights
    for i, asset in enumerate(assets):
        change = w_optimal[i] - w_prior[i]
        symbol = "↑" if change > 0.001 else "↓" if change < -0.001 else "→"
        print(f"{asset:<10s} {sector_labels[i]:<30s} {w_prior[i]:>8.2%}  {w_optimal[i]:>8.2%}  {change:>8.2%} {symbol}")
    
    print(f"\nTotal: {w_optimal.sum():.2%}")
    
    # Sector allocation comparison
    print("\n" + "=" * 80)
    print("SECTOR ALLOCATION")
    print("=" * 80)
    print(f"{'Sector':<30s} {'Target':<10s} {'Prior':<10s} {'BL Opt':<10s} {'Diff vs Target':<15s}")
    print("-" * 80)
    
    # Build sector indices for aggregation
    sector_indices_for_table = {}
    idx = 0
    for sector, stocks in sector_dict.items():
        n_stocks = len(stocks)
        sector_indices_for_table[sector] = list(range(idx, idx + n_stocks))
        idx += n_stocks
    
    for sector in sector_dict.keys():
        indices = sector_indices_for_table[sector]
        target = sector_weights[sector]
        prior_total = w_prior[indices].sum()
        optimal_total = w_optimal[indices].sum()
        diff = optimal_total - target
        
        symbol = "↑" if diff > 0.001 else "↓" if diff < -0.001 else "→"
        print(f"{sector:<30s} {target:>8.2%}  {prior_total:>8.2%}  {optimal_total:>8.2%}  {diff:>10.2%} {symbol}")
    
    print(f"\n{'Total Equity':<30s} {equity_target:>8.2%}  {w_prior.sum():>8.2%}  {w_optimal.sum():>8.2%}")
    print(f"{'Bonds (not optimized)':<30s} {bond_allocation:>8.2%}")
    print(f"{'Portfolio Total':<30s} {'100.00%':>8s}")
    
    # Portfolio statistics comparison
    port_return_opt = np.dot(w_optimal, E_R_post)
    port_vol_opt = risk_data['port_vol']
    sharpe_opt = (port_return_opt - rf_rate) / port_vol_opt
    
    port_return_prior = np.dot(w_prior, E_R_post)
    port_vol_prior = np.sqrt(np.dot(w_prior, np.dot(Sigma, w_prior)))
    sharpe_prior = (port_return_prior - rf_rate) / port_vol_prior
    
    print("\n" + "=" * 80)
    print("PORTFOLIO STATISTICS")
    print("=" * 80)
    print(f"{'Metric':<25s} {'Prior':<12s} {'BL Optimal':<12s} {'Improvement':<12s}")
    print("-" * 65)
    print(f"{'Expected Return':<25s} {port_return_prior:>10.2%}  {port_return_opt:>10.2%}  {port_return_opt-port_return_prior:>10.2%}")
    print(f"{'Volatility':<25s} {port_vol_prior:>10.2%}  {port_vol_opt:>10.2%}  {port_vol_opt-port_vol_prior:>10.2%}")
    print(f"{'Sharpe Ratio':<25s} {sharpe_prior:>10.2f}  {sharpe_opt:>10.2f}  {sharpe_opt-sharpe_prior:>10.2f}")
    print(f"\nRisk-free rate: {rf_rate:.2%}")
    
    print("\nTop 5 Holdings:")
    top_indices = np.argsort(w_optimal)[-5:][::-1]
    for idx in top_indices:
        print(f"  {assets[idx]:<8s} ({sector_labels[idx]:<25s}): {w_optimal[idx]:>7.2%}")
    
    print("\nLargest Changes:")
    changes = w_optimal - w_prior
    largest_changes_idx = np.argsort(np.abs(changes))[-5:][::-1]
    for idx in largest_changes_idx:
        change = changes[idx]
        symbol = "↑" if change > 0 else "↓"
        print(f"  {assets[idx]:<8s} ({sector_labels[idx]:<25s}): {change:>7.2%} {symbol}")
    
    # VISUALIZATIONS
    print("\n" + "=" * 80)
    print("GENERATING VISUALIZATIONS...")
    print("=" * 80)
    
    # Note: For posterior weight plot, we need to run BL without optimization
    # to get "posterior but not optimized" weights - for now using w_prior as proxy
    # After BL calculation, compute posterior weights (market-cap weighted with posterior returns)
    w_post_unoptimized = w_prior * (1 + (E_R_post - Pi) / Pi.mean())
    w_post_unoptimized = w_post_unoptimized / w_post_unoptimized.sum() * equity_target
    
    plot_prior_vs_posterior_returns(assets, Pi, E_R_post, sector_dict, sector_dict)
    plot_allocation_comparison(assets, w_prior, w_post_unoptimized, w_optimal, sector_labels)
    plot_efficient_frontier(E_R_post, Sigma_post, rf_rate, w_optimal)
    plot_risk_decomposition(assets, risk_data, sector_labels)
    plot_correlation_heatmap(assets, Sigma_post)
    
    # Robustness
    robustness_df = robustness_analysis(Pi, Sigma, P, Q, confidence_levels, 
                                       w_prior, equity_target, rf_rate, bounds)
    
    # Save results
    results_df = pd.DataFrame({
        'Asset': assets,
        'Sector': sector_labels,
        'Prior_Weight': w_prior,
        'Optimal_Weight': w_optimal,
        'Change': w_optimal - w_prior,
        'Prior_Return': Pi,
        'Posterior_Return': E_R_post,
        'Volatility': volatilities,
        'Risk_Contribution_%': risk_data['pct_contribution'] * 100
    })
    
    results_df.to_csv('bl_results_corrected.csv', index=False)
    print("\n✓ Results saved to bl_results_corrected.csv")
    
    # Also save sector-level summary
    sector_summary = []
    for sector in sector_dict.keys():
        indices = sector_indices_for_table[sector]
        sector_summary.append({
            'Sector': sector,
            'Target_Weight': sector_weights[sector],
            'Prior_Weight': w_prior[indices].sum(),
            'Optimal_Weight': w_optimal[indices].sum(),
            'Change': w_optimal[indices].sum() - w_prior[indices].sum(),
            'Avg_Return': E_R_post[indices].mean(),
            'Risk_Contribution': risk_data['pct_contribution'][indices].sum() * 100
        })
    
    sector_summary_df = pd.DataFrame(sector_summary)
    sector_summary_df.to_csv('bl_sector_summary.csv', index=False)
    print("✓ Sector summary saved to bl_sector_summary.csv")
    
    # Save parameters
    params_df = pd.DataFrame({
        'Parameter': ['tau', 'risk_free_rate', 'lambda_risk_aversion', 
                      'bond_allocation', 'equity_target', 'n_views', 'n_assets',
                      'expected_return', 'volatility', 'sharpe_ratio'],
        'Value': [0.025, rf_rate, lambda_risk, bond_allocation, equity_target, 
                  len(Q) if n_views > 0 else 0, n_assets,
                  port_return_opt, port_vol_opt, sharpe_opt]
    })
    params_df.to_csv('bl_parameters.csv', index=False)
    print("✓ Parameters saved to bl_parameters.csv")
    
    print("\n" + "=" * 80)
    print("BLACK-LITTERMAN OPTIMIZATION COMPLETE")
    print("=" * 80)
    
if __name__ == "__main__":
    main()