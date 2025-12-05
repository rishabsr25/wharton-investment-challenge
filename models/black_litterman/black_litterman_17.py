import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc

# ============================================================================
# CONFIGURATION & STYLING
# ============================================================================

FONT_FAMILY = "Inter, Roboto, -apple-system, sans-serif"
PRIMARY_COLOR = "#1e3a8a"  # Deep blue
SECONDARY_COLOR = "#0ea5e9"  # Sky blue
SUCCESS_COLOR = "#10b981"  # Green
WARNING_COLOR = "#f59e0b"  # Amber
DANGER_COLOR = "#ef4444"  # Red
NEUTRAL_COLOR = "#6b7280"  # Gray

CARD_STYLE = {
    'backgroundColor': '#ffffff',
    'borderRadius': '12px',
    'padding': '24px',
    'marginBottom': '24px',
    'boxShadow': '0 1px 3px rgba(0,0,0,0.12), 0 1px 2px rgba(0,0,0,0.06)'
}

HEADER_STYLE = {
    'fontFamily': FONT_FAMILY,
    'fontWeight': '700',
    'color': PRIMARY_COLOR,
    'marginBottom': '8px'
}

SUBHEADER_STYLE = {
    'fontFamily': FONT_FAMILY,
    'fontSize': '14px',
    'color': NEUTRAL_COLOR,
    'marginBottom': '24px'
}

PLOTLY_TEMPLATE = {
    'layout': {
        'font': {'family': FONT_FAMILY, 'size': 12},
        'plot_bgcolor': '#ffffff',
        'paper_bgcolor': '#ffffff',
        'hovermode': 'closest',
        'hoverlabel': {'font': {'family': FONT_FAMILY}},
        'xaxis': {'gridcolor': '#e5e7eb', 'showline': True, 'linecolor': '#d1d5db'},
        'yaxis': {'gridcolor': '#e5e7eb', 'showline': True, 'linecolor': '#d1d5db'}
    }
}

# ============================================================================
# BLACK-LITTERMAN ENGINE
# ============================================================================

def load_portfolio_data(filename='portfolio_config.json'):
    """Load portfolio configuration from JSON."""
    with open(filename, 'r') as f:
        config = json.load(f)
    return config

def build_covariance_matrix(assets, holdings, sectors):
    """Build covariance matrix from holdings data."""
    n = len(assets)
    vols = np.zeros(n)
    
    for i, ticker in enumerate(assets):
        for sector_holdings in holdings.values():
            if ticker in sector_holdings:
                vols[i] = sector_holdings[ticker]['volatility']
                break
    
    # Build correlation matrix
    sector_map = {}
    for sector, tickers in sectors.items():
        for ticker in tickers:
            sector_map[ticker] = sector
    
    corr = np.eye(n)
    for i in range(n):
        for j in range(i+1, n):
            if sector_map.get(assets[i]) == sector_map.get(assets[j]):
                corr[i,j] = corr[j,i] = np.random.uniform(0.65, 0.75)
            else:
                corr[i,j] = corr[j,i] = np.random.uniform(0.20, 0.35)
    
    Sigma = np.outer(vols, vols) * corr
    return Sigma, vols

def compute_equilibrium_returns(w_prior, Sigma, risk_premium=0.08):
    """Reverse optimization for equilibrium returns."""
    market_var = np.dot(w_prior, np.dot(Sigma, w_prior))
    lambda_risk = risk_premium / market_var
    Pi = lambda_risk * np.dot(Sigma, w_prior)
    return Pi, lambda_risk

def build_view_matrices(views_config, assets):
    """Build P, Q, confidence from views configuration."""
    if not views_config.get('enabled', False):
        return None, None, None, 0
    
    view_list = views_config.get('view_list', [])
    n_views = len(view_list)
    n_assets = len(assets)
    
    if n_views == 0:
        return None, None, None, 0
    
    P = np.zeros((n_views, n_assets))
    Q = np.zeros(n_views)
    confidence = np.zeros(n_views)
    
    for k, view in enumerate(view_list):
        view_type = view.get('type', 'absolute')
        
        if view_type == 'absolute':
            tickers = view.get('tickers', [])
            valid_tickers = [t for t in tickers if t in assets]
            
            if not valid_tickers:
                continue
            
            for ticker in valid_tickers:
                idx = assets.index(ticker)
                P[k, idx] = 1.0 / len(valid_tickers)
            
            Q[k] = view.get('expected_return', 0.0)
            confidence[k] = view.get('confidence', 50.0) / 100.0
    
    valid_views = np.any(np.abs(P) > 1e-10, axis=1)
    P = P[valid_views]
    Q = Q[valid_views]
    confidence = confidence[valid_views]
    
    return P, Q, confidence, len(Q)

def black_litterman(Pi, Sigma, P, Q, confidence, tau=0.025, confidence_scale=1.0):
    """Black-Litterman model with configurable confidence scaling."""
    n_views = len(Q)
    
    # Scale confidence
    scaled_confidence = np.clip(confidence * confidence_scale, 0.01, 1.0)
    
    # Build Omega
    Omega = np.zeros((n_views, n_views))
    for k in range(n_views):
        view_var = np.dot(P[k, :], np.dot(Sigma, P[k, :]))
        Omega[k, k] = (tau * view_var) / scaled_confidence[k]
    
    # Posterior calculation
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

def optimize_portfolio(E_R, Sigma, rf_rate, equity_target, bounds):
    """Maximum Sharpe ratio optimization."""
    n = len(E_R)
    
    def neg_sharpe(w):
        ret = np.dot(w, E_R)
        vol = np.sqrt(np.dot(w, np.dot(Sigma, w)))
        if vol < 1e-10:
            return 1e10
        return -(ret - rf_rate) / vol
    
    constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - equity_target}]
    w0 = np.ones(n) * (equity_target / n)
    
    result = minimize(neg_sharpe, w0, method='SLSQP', 
                     bounds=bounds, constraints=constraints,
                     options={'maxiter': 1000, 'ftol': 1e-9})
    
    return result.x if result.success else w0

def compute_risk_contributions(weights, Sigma):
    """Compute risk decomposition."""
    port_vol = np.sqrt(np.dot(weights, np.dot(Sigma, weights)))
    mcr = np.dot(Sigma, weights) / port_vol
    rc = weights * mcr
    pct_contrib = rc / port_vol
    
    return {
        'mcr': mcr,
        'rc': rc,
        'pct_contrib': pct_contrib,
        'port_vol': port_vol
    }

def compute_efficient_frontier(E_R, Sigma, n_points=50):
    """Generate efficient frontier."""
    n = len(E_R)
    target_returns = np.linspace(E_R.min(), E_R.max(), n_points)
    
    frontier_vols = []
    frontier_returns = []
    
    for target in target_returns:
        try:
            def portfolio_var(w):
                return np.dot(w, np.dot(Sigma, w))
            
            constraints = [
                {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
                {'type': 'eq', 'fun': lambda w: np.dot(w, E_R) - target}
            ]
            
            bounds = tuple((0, 1) for _ in range(n))
            w0 = np.ones(n) / n
            
            result = minimize(portfolio_var, w0, method='SLSQP',
                            bounds=bounds, constraints=constraints)
            
            if result.success:
                vol = np.sqrt(portfolio_var(result.x))
                frontier_vols.append(vol)
                frontier_returns.append(target)
        except:
            continue
    
    return np.array(frontier_returns), np.array(frontier_vols)

# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def make_prior_posterior_chart(assets, Pi, E_R_post, sector_labels):
    """Prior vs Posterior Returns."""
    df = pd.DataFrame({
        'Asset': assets,
        'Sector': sector_labels,
        'Prior': Pi * 100,
        'Posterior': E_R_post * 100
    })
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='Prior (Equilibrium)',
        x=df['Asset'],
        y=df['Prior'],
        marker_color=SECONDARY_COLOR,
        text=df['Prior'].round(1),
        textposition='outside',
        texttemplate='%{text}%',
        hovertemplate='<b>%{x}</b><br>Sector: %{customdata}<br>Prior: %{y:.2f}%<extra></extra>',
        customdata=df['Sector']
    ))
    
    fig.add_trace(go.Bar(
        name='Posterior (After Views)',
        x=df['Asset'],
        y=df['Posterior'],
        marker_color=PRIMARY_COLOR,
        text=df['Posterior'].round(1),
        textposition='outside',
        texttemplate='%{text}%',
        hovertemplate='<b>%{x}</b><br>Sector: %{customdata}<br>Posterior: %{y:.2f}%<extra></extra>',
        customdata=df['Sector']
    ))
    
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        barmode='group',
        xaxis_title="Asset",
        yaxis_title="Expected Return (%)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=40, b=80, l=60, r=20),
        height=450
    )
    
    return fig

def make_allocation_chart(assets, w_prior, w_post, w_optimal, sector_labels):
    """Allocation Evolution Chart."""
    df = pd.DataFrame({
        'Asset': assets,
        'Sector': sector_labels,
        'Prior': w_prior * 100,
        'Posterior': w_post * 100,
        'Optimized': w_optimal * 100
    })
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='Prior',
        x=df['Asset'],
        y=df['Prior'],
        marker_color='#9ca3af',
        hovertemplate='<b>%{x}</b><br>Prior: %{y:.2f}%<extra></extra>'
    ))
    
    fig.add_trace(go.Bar(
        name='Posterior (BL)',
        x=df['Asset'],
        y=df['Posterior'],
        marker_color=SECONDARY_COLOR,
        hovertemplate='<b>%{x}</b><br>Posterior: %{y:.2f}%<extra></extra>'
    ))
    
    fig.add_trace(go.Bar(
        name='Optimized',
        x=df['Asset'],
        y=df['Optimized'],
        marker_color=SUCCESS_COLOR,
        hovertemplate='<b>%{x}</b><br>Optimized: %{y:.2f}%<extra></extra>'
    ))
    
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        barmode='group',
        xaxis_title="Asset",
        yaxis_title="Weight (%)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=40, b=80, l=60, r=20),
        height=450
    )
    
    return fig

def make_efficient_frontier(E_R, Sigma, w_optimal, rf_rate):
    """Efficient Frontier Plot."""
    frontier_returns, frontier_vols = compute_efficient_frontier(E_R, Sigma)
    
    opt_return = np.dot(w_optimal, E_R)
    opt_vol = np.sqrt(np.dot(w_optimal, np.dot(Sigma, w_optimal)))
    opt_sharpe = (opt_return - rf_rate) / opt_vol
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=frontier_vols * 100,
        y=frontier_returns * 100,
        mode='lines',
        name='Efficient Frontier',
        line=dict(color=PRIMARY_COLOR, width=3),
        hovertemplate='Vol: %{x:.2f}%<br>Return: %{y:.2f}%<extra></extra>'
    ))
    
    fig.add_trace(go.Scatter(
        x=[opt_vol * 100],
        y=[opt_return * 100],
        mode='markers+text',
        name='Optimal Portfolio',
        marker=dict(size=16, color=DANGER_COLOR, symbol='star'),
        text=[f'Sharpe: {opt_sharpe:.2f}'],
        textposition='top center',
        textfont=dict(size=12, color=PRIMARY_COLOR),
        hovertemplate='<b>Optimal Portfolio</b><br>Return: %{y:.2f}%<br>Vol: %{x:.2f}%<br>Sharpe: ' + f'{opt_sharpe:.2f}<extra></extra>'
    ))
    
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        xaxis_title="Volatility (%)",
        yaxis_title="Expected Return (%)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=40, b=60, l=60, r=20),
        height=450
    )
    
    return fig

def make_risk_decomposition(assets, risk_data, sector_labels):
    """Risk Contribution Bar Chart."""
    pct = risk_data['pct_contrib'] * 100
    
    df = pd.DataFrame({
        'Asset': assets,
        'Sector': sector_labels,
        'Risk': pct
    }).sort_values('Risk', ascending=True)
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=df['Risk'],
        y=df['Asset'],
        orientation='h',
        marker_color=WARNING_COLOR,
        text=df['Risk'].round(1),
        textposition='outside',
        texttemplate='%{text}%',
        hovertemplate='<b>%{y}</b><br>Sector: %{customdata}<br>Risk Contribution: %{x:.2f}%<extra></extra>',
        customdata=df['Sector']
    ))
    
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        xaxis_title="Risk Contribution (%)",
        yaxis_title="",
        margin=dict(t=20, b=60, l=100, r=20),
        height=500
    )
    
    return fig

def make_correlation_heatmap(assets, Sigma):
    """Correlation Matrix Heatmap."""
    vols = np.sqrt(np.diag(Sigma))
    corr = Sigma / np.outer(vols, vols)
    
    fig = go.Figure(data=go.Heatmap(
        z=corr,
        x=assets,
        y=assets,
        colorscale='RdBu_r',
        zmid=0,
        text=np.round(corr, 2),
        texttemplate='%{text}',
        textfont=dict(size=9),
        colorbar=dict(title="Correlation"),
        hovertemplate='%{x} vs %{y}<br>Correlation: %{z:.3f}<extra></extra>'
    ))
    
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        margin=dict(t=20, b=80, l=80, r=20),
        height=550
    )
    
    return fig

def make_sector_treemap(assets, weights, sector_labels):
    """Sector Allocation Treemap."""
    df = pd.DataFrame({
        'Asset': assets,
        'Sector': sector_labels,
        'Weight': weights * 100
    })
    
    sector_totals = df.groupby('Sector')['Weight'].sum().reset_index()
    sector_totals['Asset'] = sector_totals['Sector']
    
    fig = px.treemap(
        df,
        path=[px.Constant("Portfolio"), 'Sector', 'Asset'],
        values='Weight',
        color='Weight',
        color_continuous_scale='Blues',
        hover_data={'Weight': ':.2f'}
    )
    
    fig.update_traces(
        textinfo="label+percent parent",
        hovertemplate='<b>%{label}</b><br>Weight: %{value:.2f}%<extra></extra>'
    )
    
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        margin=dict(t=20, b=20, l=20, r=20),
        height=450
    )
    
    return fig

# ============================================================================
# DASH APP LAYOUT
# ============================================================================

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "Black-Litterman Portfolio Dashboard"

app.layout = dbc.Container([
    # Header
    dbc.Row([
        dbc.Col([
            html.H1("Black-Litterman Portfolio Optimizer", 
                   style={'fontFamily': FONT_FAMILY, 'fontWeight': '800', 
                         'color': PRIMARY_COLOR, 'marginTop': '32px'}),
            html.P("Make the World Better Foundation — Community Revitalization Portfolio",
                  style={'fontFamily': FONT_FAMILY, 'color': NEUTRAL_COLOR, 
                        'fontSize': '16px', 'marginBottom': '32px'})
        ])
    ]),
    
    # Controls Row
    dbc.Row([
        dbc.Col([
            html.Div([
                html.Label("Tau (Prior Uncertainty)", 
                          style={'fontFamily': FONT_FAMILY, 'fontWeight': '600', 
                                'color': PRIMARY_COLOR, 'marginBottom': '8px'}),
                dcc.Dropdown(
                    id='tau-selector',
                    options=[
                        {'label': 'Low (0.01)', 'value': 0.01},
                        {'label': 'Standard (0.025)', 'value': 0.025},
                        {'label': 'Medium (0.05)', 'value': 0.05},
                        {'label': 'High (0.10)', 'value': 0.10}
                    ],
                    value=0.025,
                    clearable=False,
                    style={'fontFamily': FONT_FAMILY}
                )
            ], style=CARD_STYLE)
        ], md=4),
        
        dbc.Col([
            html.Div([
                html.Label("View Confidence Scaling", 
                          style={'fontFamily': FONT_FAMILY, 'fontWeight': '600', 
                                'color': PRIMARY_COLOR, 'marginBottom': '8px'}),
                dcc.Dropdown(
                    id='confidence-selector',
                    options=[
                        {'label': 'Very Low (0.5x)', 'value': 0.5},
                        {'label': 'Low (0.75x)', 'value': 0.75},
                        {'label': 'Standard (1.0x)', 'value': 1.0},
                        {'label': 'High (1.25x)', 'value': 1.25},
                        {'label': 'Very High (1.5x)', 'value': 1.5}
                    ],
                    value=1.0,
                    clearable=False,
                    style={'fontFamily': FONT_FAMILY}
                )
            ], style=CARD_STYLE)
        ], md=4),
        
        dbc.Col([
            html.Div([
                html.Label("Position Bounds", 
                          style={'fontFamily': FONT_FAMILY, 'fontWeight': '600', 
                                'color': PRIMARY_COLOR, 'marginBottom': '8px'}),
                dcc.Dropdown(
                    id='bounds-selector',
                    options=[
                        {'label': 'Conservative (0-10%)', 'value': 'conservative'},
                        {'label': 'Moderate (0-15%)', 'value': 'moderate'},
                        {'label': 'Flexible (-5% to 20%)', 'value': 'flexible'}
                    ],
                    value='moderate',
                    clearable=False,
                    style={'fontFamily': FONT_FAMILY}
                )
            ], style=CARD_STYLE)
        ], md=4)
    ]),
    
    # Main Content
    dbc.Row([
        # Left Column - Analytics
        dbc.Col([
            html.Div([
                html.H4("Prior vs Posterior Returns", style=HEADER_STYLE),
                html.P("Impact of investor views on equilibrium returns", 
                      style=SUBHEADER_STYLE),
                dcc.Graph(id='returns-chart')
            ], style=CARD_STYLE),
            
            html.Div([
                html.H4("Portfolio Allocation Evolution", style=HEADER_STYLE),
                html.P("From prior weights → BL posterior → final optimized", 
                      style=SUBHEADER_STYLE),
                dcc.Graph(id='allocation-chart')
            ], style=CARD_STYLE),
            
            html.Div([
                html.H4("Efficient Frontier", style=HEADER_STYLE),
                html.P("Posterior mean-variance frontier with optimal portfolio", 
                      style=SUBHEADER_STYLE),
                dcc.Graph(id='frontier-chart')
            ], style=CARD_STYLE),
            
            html.Div([
                html.H4("Risk Decomposition", style=HEADER_STYLE),
                html.P("Percentage contribution to total portfolio risk", 
                      style=SUBHEADER_STYLE),
                dcc.Graph(id='risk-chart')
            ], style=CARD_STYLE)
        ], md=7),
        
        # Right Column - Diagnostics
        dbc.Col([
            html.Div([
                html.H4("Asset Correlation Matrix", style=HEADER_STYLE),
                html.P("Based on posterior covariance", style=SUBHEADER_STYLE),
                dcc.Graph(id='correlation-chart')
            ], style=CARD_STYLE),
            
            html.Div([
                html.H4("Sector Allocation", style=HEADER_STYLE),
                html.P("Hierarchical view of optimized weights", style=SUBHEADER_STYLE),
                dcc.Graph(id='sector-treemap')
            ], style=CARD_STYLE),
            
            html.Div([
                html.H4("Portfolio Statistics", style=HEADER_STYLE),
                html.Div(id='stats-table', style={'fontFamily': FONT_FAMILY})
            ], style=CARD_STYLE)
        ], md=5)
    ])
], fluid=True, style={'backgroundColor': '#f9fafb', 'minHeight': '100vh', 'paddingBottom': '40px'})

# ============================================================================
# CALLBACKS
# ============================================================================

@app.callback(
    [Output('returns-chart', 'figure'),
     Output('allocation-chart', 'figure'),
     Output('frontier-chart', 'figure'),
     Output('risk-chart', 'figure'),
     Output('correlation-chart', 'figure'),
     Output('sector-treemap', 'figure'),
     Output('stats-table', 'children')],
    [Input('tau-selector', 'value'),
     Input('confidence-selector', 'value'),
     Input('bounds-selector', 'value')]
)
def update_dashboard(tau, confidence_scale, bounds_choice):
    # Load data
    config = load_portfolio_data()
    
    sectors = config['sectors']
    holdings = config['holdings']
    sector_weights = config['sector_weights']
    bond_allocation = config['portfolio_metadata']['bonds_allocation']
    views_config = config['views']
    
    # Build asset list and prior weights
    assets = []
    w_prior = []
    for sector, tickers in sectors.items():
        assets.extend(tickers)
        for ticker in tickers:
            w_prior.append(holdings[sector][ticker]['weight'])
    
    w_prior = np.array(w_prior)
    equity_target = 1.0 - bond_allocation
    n_assets = len(assets)
    
    # Build sector labels
    sector_labels = []
    for asset in assets:
        for sector, tickers in sectors.items():
            if asset in tickers:
                sector_labels.append(sector)
                break
    
    # Covariance matrix
    Sigma, vols = build_covariance_matrix(assets, holdings, sectors)
    
    # Equilibrium returns
    Pi, lambda_risk = compute_equilibrium_returns(w_prior, Sigma)
    
    # Views
    P, Q, confidence, n_views = build_view_matrices(views_config, assets)
    
    # Black-Litterman
    if n_views > 0 and P is not None:
        E_R_post, Sigma_post, Omega = black_litterman(
            Pi, Sigma, P, Q, confidence, tau=tau, confidence_scale=confidence_scale
        )
    else:
        E_R_post = Pi.copy()
        Sigma_post = Sigma.copy()
    
    # Bounds
    if bounds_choice == 'conservative':
        bounds = tuple((0, 0.10) for _ in range(n_assets))
    elif bounds_choice == 'flexible':
        bounds = tuple((-0.05, 0.20) for _ in range(n_assets))
    else:  # moderate
        bounds = tuple((0, 0.15) for _ in range(n_assets))
    
    # Optimization
    rf_rate = 0.04
    w_optimal = optimize_portfolio(E_R_post, Sigma, rf_rate, equity_target, bounds)
    
    # Posterior weights (unoptimized)
    w_post = w_prior * (1 + (E_R_post - Pi) / Pi.mean())
    w_post = w_post / w_post.sum() * equity_target
    
    # Risk decomposition
    risk_data = compute_risk_contributions(w_optimal, Sigma)
    
    # Statistics
    port_return = np.dot(w_optimal, E_R_post)
    port_vol = risk_data['port_vol']
    sharpe = (port_return - rf_rate) / port_vol
    
    port_return_prior = np.dot(w_prior, E_R_post)
    port_vol_prior = np.sqrt(np.dot(w_prior, np.dot(Sigma, w_prior)))
    sharpe_prior = (port_return_prior - rf_rate) / port_vol_prior
    
    stats_table = dbc.Table([
        html.Thead([
            html.Tr([
                html.Th("Metric", style={'fontFamily': FONT_FAMILY}),
                html.Th("Prior", style={'fontFamily': FONT_FAMILY}),
                html.Th("Optimized", style={'fontFamily': FONT_FAMILY}),
                html.Th("Change", style={'fontFamily': FONT_FAMILY})
            ])
        ]),
        html.Tbody([
            html.Tr([
                html.Td("Expected Return", style={'fontFamily': FONT_FAMILY}),
                html.Td(f"{port_return_prior:.2%}", style={'fontFamily': FONT_FAMILY}),
                html.Td(f"{port_return:.2%}", style={'fontFamily': FONT_FAMILY}),
                html.Td(f"{port_return - port_return_prior:+.2%}", 
                       style={'fontFamily': FONT_FAMILY, 'color': SUCCESS_COLOR if port_return > port_return_prior else DANGER_COLOR})
            ]),
            html.Tr([
                html.Td("Volatility", style={'fontFamily': FONT_FAMILY}),
                html.Td(f"{port_vol_prior:.2%}", style={'fontFamily': FONT_FAMILY}),
                html.Td(f"{port_vol:.2%}", style={'fontFamily': FONT_FAMILY}),
                html.Td(f"{port_vol - port_vol_prior:+.2%}", 
                       style={'fontFamily': FONT_FAMILY, 'color': SUCCESS_COLOR if port_vol < port_vol_prior else DANGER_COLOR})
            ]),
            html.Tr([
                html.Td("Sharpe Ratio", style={'fontFamily': FONT_FAMILY}),
                html.Td(f"{sharpe_prior:.2f}", style={'fontFamily': FONT_FAMILY}),
                html.Td(f"{sharpe:.2f}", style={'fontFamily': FONT_FAMILY}),
                html.Td(f"{sharpe - sharpe_prior:+.2f}", 
                       style={'fontFamily': FONT_FAMILY, 'color': SUCCESS_COLOR if sharpe > sharpe_prior else DANGER_COLOR})
            ])
        ])
    ], bordered=True, hover=True, size='sm', style={'marginTop': '16px'})
    
    # Generate all figures
    fig1 = make_prior_posterior_chart(assets, Pi, E_R_post, sector_labels)
    fig2 = make_allocation_chart(assets, w_prior, w_post, w_optimal, sector_labels)
    fig3 = make_efficient_frontier(E_R_post, Sigma_post, w_optimal, rf_rate)
    fig4 = make_risk_decomposition(assets, risk_data, sector_labels)
    fig5 = make_correlation_heatmap(assets, Sigma_post)
    fig6 = make_sector_treemap(assets, w_optimal, sector_labels)
    
    return fig1, fig2, fig3, fig4, fig5, fig6, stats_table

# ============================================================================
# RUN APP
# ============================================================================

if __name__ == '__main__':
    app.run(debug=True, port=8050)