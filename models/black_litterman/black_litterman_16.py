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
    Now includes bond_allocation and views as single source of truth.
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
    holdings = config.get('holdings', {})
    views_config = config.get('views', {'enabled': False, 'view_list': []})
    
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
    
    return all_assets, sectors, sector_weights, bond_allocation, holdings, views_config

# ============================================================================
# LOAD VIEWS FROM CONFIG
# ============================================================================

def load_views_from_config(views_config, assets):
    """
    Parse views from JSON configuration and build P, Q, confidence matrices.
    
    Returns:
    --------
    P : np.array (n_views × n_assets)
        View pick matrix
    Q : np.array (n_views,)
        View expected returns
    confidence_levels : np.array (n_views,)
        Confidence in each view (0 to 1, converted from 0-100 scale)
    n_views : int
        Number of views
    """
    if not views_config.get('enabled', False):
        print("\n✓ Views disabled in config")
        return None, None, None, 0
    
    view_list = views_config.get('view_list', [])
    n_views = len(view_list)
    n_assets = len(assets)
    
    if n_views == 0:
        print("\n✓ No views specified in config")
        return None, None, None, 0
    
    print(f"\n✓ Loading {n_views} views from config")
    
    P = np.zeros((n_views, n_assets))
    Q = np.zeros(n_views)
    confidence_levels = np.zeros(n_views)
    
    for k, view in enumerate(view_list):
        view_name = view.get('name', f'View {k+1}')
        view_type = view.get('type', 'absolute')
        
        print(f"\n  {view_name} ({view_type}):")
        
        if view_type == 'absolute':
            # Absolute view: specific tickers with expected return
            tickers = view.get('tickers', [])
            expected_return = view.get('expected_return', 0.0)
            confidence = view.get('confidence', 50.0)
            
            # Validate tickers
            valid_tickers = [t for t in tickers if t in assets]
            if not valid_tickers:
                print(f"    ⚠️  Warning: No valid tickers found, skipping view")
                continue
            
            # Build P matrix (equal weight across tickers)
            for ticker in valid_tickers:
                idx = assets.index(ticker)
                P[k, idx] = 1.0 / len(valid_tickers)
            
            Q[k] = expected_return
            confidence_levels[k] = confidence / 100.0  # Convert to 0-1 scale
            
            print(f"    Tickers: {', '.join(valid_tickers)}")
            print(f"    Expected return: {expected_return:.2%}")
            print(f"    Confidence: {confidence:.1f}%")
            
        elif view_type == 'relative':
            # Relative view: outperforming vs underperforming
            out_tickers = view.get('outperforming_tickers', [])
            under_tickers = view.get('underperforming_tickers', [])
            outperformance = view.get('outperformance', 0.0)
            confidence = view.get('confidence', 50.0)
            
            # Validate tickers
            valid_out = [t for t in out_tickers if t in assets]
            valid_under = [t for t in under_tickers if t in assets]
            
            if not valid_out or not valid_under:
                print(f"    ⚠️  Warning: Invalid tickers, skipping view")
                continue
            
            # Build P matrix
            for ticker in valid_out:
                idx = assets.index(ticker)
                P[k, idx] = 1.0 / len(valid_out)
            
            for ticker in valid_under:
                idx = assets.index(ticker)
                P[k, idx] = -1.0 / len(valid_under)
            
            Q[k] = outperformance
            confidence_levels[k] = confidence / 100.0  # Convert to 0-1 scale
            
            print(f"    Outperforming: {', '.join(valid_out)}")
            print(f"    Underperforming: {', '.join(valid_under)}")
            print(f"    Outperformance: {outperformance:.2%}")
            print(f"    Confidence: {confidence:.1f}%")
        
        else:
            print(f"    ⚠️  Warning: Unknown view type '{view_type}', skipping")
            continue
    
    # Remove empty rows (skipped views)
    valid_views = np.any(np.abs(P) > 1e-10, axis=1)
    P = P[valid_views]
    Q = Q[valid_views]
    confidence_levels = confidence_levels[valid_views]
    n_views = len(Q)
    
    print(f"\n✓ Loaded {n_views} valid views")
    
    return P, Q, confidence_levels, n_views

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
        'Technology': (0.22, 0.26),
        'Construction & Infrastructure': (0.23, 0.27),
        'Waste & Environmental Services': (0.20, 0.24),
        'Materials': (0.18, 0.22),
        'Energy & Utilities': (0.19, 0.23),
        'Community & Outdoor Recreation': (0.24, 0.28),
        'Consumer Staples': (0.18, 0.22)
    }
    
    volatilities = np.zeros(n_assets)
    for sector, indices in sector_indices.items():
        vol_range = vol_map.get(sector, (0.20, 0.24))
        for idx in indices:
            volatilities[idx] = np.random.uniform(vol_range[0], vol_range[1])
    
    # Construct covariance matrix
    Sigma = np.outer(volatilities, volatilities) * corr_matrix
    
    # Ensure positive semi-definite (numerical stability)
    eigenvalues, eigenvectors = np.linalg.eigh(Sigma)
    eigenvalues = np.maximum(eigenvalues, 1e-8)
    Sigma = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
    
    print(f"✓ Simulated covariance matrix generated")
    print(f"  Volatility range: {volatilities.min():.2%} - {volatilities.max():.2%}")
    
    return Sigma, volatilities

# ============================================================================
# BLACK-LITTERMAN CORE: CORRECTED IMPLEMENTATION
# ============================================================================

def black_litterman_corrected(Pi, Sigma, P, Q, confidence_levels, tau=0.025):
    """
    CORRECTED Black-Litterman Model Implementation
    """
    n_views = len(Q)
    n_assets = len(Pi)
    
    Omega = np.zeros((n_views, n_views))
    
    for k in range(n_views):
        view_variance = np.dot(P[k, :], np.dot(Sigma, P[k, :]))
        conf = max(confidence_levels[k], 0.01)
        Omega[k, k] = (tau * view_variance) / conf
    
    tau_Sigma_inv = np.linalg.inv(tau * Sigma)
    Omega_inv = np.linalg.inv(Omega)
    
    M_inv = np.linalg.inv(
        tau_Sigma_inv + np.dot(P.T, np.dot(Omega_inv, P))
    )
    
    right_term = (
        np.dot(tau_Sigma_inv, Pi) +
        np.dot(P.T, np.dot(Omega_inv, Q))
    )
    
    E_R_post = np.dot(M_inv, right_term)
    Sigma_post = Sigma + M_inv
    
    return E_R_post, Sigma_post, Omega

# ============================================================================
# REVERSE OPTIMIZATION FOR EQUILIBRIUM RETURNS
# ============================================================================

def compute_equilibrium_returns(w_prior, Sigma, risk_premium=0.08):
    """
    Reverse optimization to derive implied equilibrium returns.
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
    """
    n_assets = len(E_R)
    
    def neg_sharpe_ratio(w):
        port_return = np.dot(w, E_R)
        port_vol = np.sqrt(np.dot(w, np.dot(Sigma, w)))
        
        if port_vol < 1e-10:
            return 1e10
        
        sharpe = (port_return - rf_rate) / port_vol
        return -sharpe
    
    constraints = [
        {'type': 'eq', 'fun': lambda w: np.sum(w) - equity_target}
    ]
    
    w0 = np.ones(n_assets) * (equity_target / n_assets)
    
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
    """
    port_vol = np.sqrt(np.dot(weights, np.dot(Sigma, weights)))
    mcr = np.dot(Sigma, weights) / port_vol
    rc = weights * mcr
    pct_contrib = rc / port_vol
    
    return {
        'mcr': mcr,
        'risk_contribution': rc,
        'pct_contribution': pct_contrib,
        'port_vol': port_vol
    }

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
    """Plot 1: Prior vs Posterior Expected Returns"""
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
    """Plot 2: Allocation Comparison"""
    df = pd.DataFrame({
        'Asset': assets,
        'Sector': sector_labels,
        'Prior Weight': w_prior * 100,
        'Posterior Weight (BL)': w_post * 100,
        'Optimized Weight': w_optimal * 100
    })
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='Prior',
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
    """Plot 3: Efficient Frontier"""
    n_assets = len(E_R_post)
    n_portfolios = 50
    
    target_returns = np.linspace(E_R_post.min(), E_R_post.max(), n_portfolios)
    frontier_vols = []
    frontier_returns = []
    
    for target in target_returns:
        try:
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
    
    opt_return = np.dot(w_optimal, E_R_post)
    opt_vol = np.sqrt(np.dot(w_optimal, np.dot(Sigma_post, w_optimal)))
    opt_sharpe = (opt_return - rf_rate) / opt_vol
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=np.array(frontier_vols) * 100,
        y=np.array(frontier_returns) * 100,
        mode='lines',
        name='Efficient Frontier',
        line=dict(color='blue', width=3)
    ))
    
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
    """Plot 4: Risk Contribution by Asset"""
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
    """Plot 5: Correlation Matrix"""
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
    print("BLACK-LITTERMAN PORTFOLIO OPTIMIZER")
    print("Connor Barwin - Make the World Better Foundation")
    print("=" * 80)
    
    # Load configuration (now includes views)
    filename = 'portfolio_config.json'
    assets, sector_dict, sector_weights, bond_allocation, holdings, views_config = load_portfolio_config(filename)
    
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
    
    # Load views from JSON configuration
    print("\n" + "=" * 80)
    print("INVESTMENT VIEWS")
    print("=" * 80)
    
    P, Q, confidence_levels, n_views = load_views_from_config(views_config, assets)
    
    if n_views == 0 or P is None:
        print("No views specified. Using equilibrium returns.")
        E_R_post = Pi.copy()
        Sigma_post = Sigma.copy()
    else:
        # CORRECTED Black-Litterman
        E_R_post, Sigma_post, Omega = black_litterman_corrected(
            Pi, Sigma, P, Q, confidence_levels, tau=0.025
        )
        
        print("\n✓ Black-Litterman posterior calculated")
        print(f"  Omega matrix diagonal (first 5): {np.diag(Omega)[:5]}")
    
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
    
    # CORRECTED Optimization
    w_optimal = optimize_portfolio_max_sharpe(E_R_post, Sigma, rf_rate, equity_target, bounds)
    
    print("\n✓ Portfolio optimized")
    
    # Risk decomposition
    risk_data = compute_risk_decomposition(w_optimal, Sigma)
    
    # ============================================================================
    # RESULTS
    # ============================================================================
    
    print("\n" + "=" * 80)
    print("BLACK-LITTERMAN OPTIMAL WEIGHTS")
    print("=" * 80)
    print(f"{'Asset':<10s} {'Sector':<35s} {'Prior':<10s} {'BL Opt':<10s} {'Change':<10s}")
    print("-" * 85)
    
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
        print(f"{asset:<10s} {sector_labels[i]:<35s} {w_prior[i]:>8.2%}  {w_optimal[i]:>8.2%}  {change:>8.2%} {symbol}")
    
    print(f"\nTotal: {w_optimal.sum():.2%}")
    
    # Sector allocation comparison
    print("\n" + "=" * 80)
    print("SECTOR ALLOCATION")
    print("=" * 80)
    print(f"{'Sector':<35s} {'Target':<10s} {'Prior':<10s} {'BL Opt':<10s} {'Diff vs Target':<15s}")
    print("-" * 85)
    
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
        print(f"{sector:<35s} {target:>8.2%}  {prior_total:>8.2%}  {optimal_total:>8.2%}  {diff:>10.2%} {symbol}")
    
    print(f"\n{'Total Equity':<35s} {equity_target:>8.2%}  {w_prior.sum():>8.2%}  {w_optimal.sum():>8.2%}")
    print(f"{'Bonds (not optimized)':<35s} {bond_allocation:>8.2%}")
    print(f"{'Portfolio Total':<35s} {'100.00%':>8s}")
    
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
        print(f"  {assets[idx]:<8s} ({sector_labels[idx]:<30s}): {w_optimal[idx]:>7.2%}")
    
    print("\nLargest Changes:")
    changes = w_optimal - w_prior
    largest_changes_idx = np.argsort(np.abs(changes))[-5:][::-1]
    for idx in largest_changes_idx:
        change = changes[idx]
        symbol = "↑" if change > 0 else "↓"
        print(f"  {assets[idx]:<8s} ({sector_labels[idx]:<30s}): {change:>7.2%} {symbol}")
    
    # VISUALIZATIONS
    print("\n" + "=" * 80)
    print("GENERATING VISUALIZATIONS...")
    print("=" * 80)
    
    # Calculate posterior weights
    w_post_unoptimized = w_prior * (1 + (E_R_post - Pi) / Pi.mean())
    w_post_unoptimized = w_post_unoptimized / w_post_unoptimized.sum() * equity_target
    
    plot_prior_vs_posterior_returns(assets, Pi, E_R_post, sector_dict, sector_dict)
    plot_allocation_comparison(assets, w_prior, w_post_unoptimized, w_optimal, sector_labels)
    plot_efficient_frontier(E_R_post, Sigma_post, rf_rate, w_optimal)
    plot_risk_decomposition(assets, risk_data, sector_labels)
    plot_correlation_heatmap(assets, Sigma_post)
    
    # Robustness
    if n_views > 0:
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
    
    # Save sector-level summary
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
                  n_views, n_assets,
                  port_return_opt, port_vol_opt, sharpe_opt]
    })
    params_df.to_csv('bl_parameters.csv', index=False)
    print("✓ Parameters saved to bl_parameters.csv")
    
    print("\n" + "=" * 80)
    print("BLACK-LITTERMAN OPTIMIZATION COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    main()