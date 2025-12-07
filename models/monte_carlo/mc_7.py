import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')
from scipy.stats import multivariate_normal
from arch import arch_model  # pip install arch
import json

import yfinance as yf
from datetime import datetime, timedelta

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output
import dash_bootstrap_components as dbc
import webbrowser
from threading import Timer

class SimplifiedPortfolioMonteCarlo:
    
    def _flatten_holdings(self):
        """Extract all holdings into flat dict"""
        holdings = {}
        for sector, stocks in self.config['holdings'].items():
            for ticker, data in stocks.items():
                holdings[ticker] = {**data, 'sector': sector}
        return holdings
    
    def _parse_correlation_matrix(self):
        """Parse correlation matrix from JSON"""
        corr_dict = self.config['correlation_matrix']
        n = len(self.tickers)
        corr_matrix = np.zeros((n, n))
        
        for i, ticker1 in enumerate(self.tickers):
            for j, ticker2 in enumerate(self.tickers):
                if ticker1 in corr_dict and ticker2 in corr_dict[ticker1]:
                    corr_matrix[i, j] = corr_dict[ticker1][ticker2]
                elif ticker2 in corr_dict and ticker1 in corr_dict[ticker2]:
                    corr_matrix[i, j] = corr_dict[ticker2][ticker1]
        
        return corr_matrix
        
    def calculate_correlation_matrix(self):
        """Fetch historical data and calculate correlations"""
        
        if 'correlation_matrix' in self.config:
            # Use provided matrix
            return self._parse_correlation_matrix()
        
        # Otherwise fetch from yfinance
        import yfinance as yf
        from datetime import datetime, timedelta
        
        end = datetime.now()
        start = end - timedelta(days=5*365)
        
        returns_data = {}
        for ticker in self.tickers:
            try:
                data = yf.download(ticker, start=start, end=end, progress=False)
                returns_data[ticker] = data['Close'].pct_change().dropna()
            except:
                print(f"Warning: Could not fetch {ticker}")
        
        df = pd.DataFrame(returns_data).dropna()
        corr_matrix = df.corr().values
        
        # Ensure positive semi-definite
        eigenvalues, eigenvectors = np.linalg.eigh(corr_matrix)
        eigenvalues[eigenvalues < 0] = 0.01
        corr_matrix = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
        
        # Normalize diagonal
        d = np.sqrt(np.diag(corr_matrix))
        corr_matrix = corr_matrix / d[:, None] / d[None, :]
        
        return corr_matrix
        
    def fit_garch_models(self):
        """Fit GARCH(1,1) to each asset"""
        
        garch_params = {}
        
        for ticker in self.tickers:
            if 'garch_omega' in self.holdings[ticker]:
                # Use provided parameters
                garch_params[ticker] = {
                    'omega': self.holdings[ticker]['garch_omega'],
                    'alpha': self.holdings[ticker]['garch_alpha'],
                    'beta': self.holdings[ticker]['garch_beta']
                }
            else:
                # Fit from historical data
                try:
                    data = yf.download(ticker, period='5y', progress=False)
                    returns = data['Close'].pct_change().dropna() * 100
                    
                    model = arch_model(returns, vol='Garch', p=1, q=1)
                    result = model.fit(disp='off')
                    
                    garch_params[ticker] = {
                        'omega': result.params['omega'],
                        'alpha': result.params['alpha[1]'],
                        'beta': result.params['beta[1]']
                    }
                except:
                    # Default parameters
                    garch_params[ticker] = {
                        'omega': 0.00001,
                        'alpha': 0.08,
                        'beta': 0.90
                    }
        
        return garch_params
    
    def __init__(self, json_file='portfolio_config.json'):
        with open(json_file, 'r') as f:
            self.config = json.load(f)
        
        self.n_simulations = self.config['simulation_config']['n_simulations']
        self.holdings = self._flatten_holdings()
        self.tickers = list(self.holdings.keys())
        self.bonds = self.config['bond_ladder']['bonds']
        self.results = {}
    
    def _get_float_input(self, prompt, min_val=None, max_val=None):
        """Helper for validated float input"""
        while True:
            try:
                val = float(input(prompt).replace(',', '').replace('$', '').replace('%', '').strip())
                if min_val is not None and val < min_val:
                    print(f"  ❌ Must be at least {min_val}")
                    continue
                if max_val is not None and val > max_val:
                    print(f"  ❌ Must be at most {max_val}")
                    continue
                return val
            except ValueError:
                print("  ❌ Invalid number")
    
    def _get_int_input(self, prompt, min_val=None, max_val=None):
        """Helper for validated integer input"""
        while True:
            try:
                val = int(input(prompt).strip())
                if min_val is not None and val < min_val:
                    print(f"  ❌ Must be at least {min_val}")
                    continue
                if max_val is not None and val > max_val:
                    print(f"  ❌ Must be at most {max_val}")
                    continue
                return val
            except ValueError:
                print("  ❌ Invalid number")
    
    def rebalance_portfolio(self, current_values, target_weights, threshold=0.05):
        """Rebalance if drift exceeds threshold"""
        
        total_value = np.sum(current_values)
        if total_value <= 0:
            return current_values, 0.0
        
        current_weights = current_values / total_value
        weight_drift = np.abs(current_weights - target_weights)
        
        if np.any(weight_drift > threshold):
            # Rebalance to target weights
            new_values = target_weights * total_value
            
            # Calculate transaction costs (10 bps = 0.001)
            trades = np.abs(new_values - current_values)
            transaction_cost = np.sum(trades) * 0.001
            
            return new_values, transaction_cost
        
        return current_values, 0.0
    
    def run_simulation(self):
        """Run multi-asset Monte Carlo with all features"""
        
        config = self.config['portfolio_metadata']
        sim_config = self.config['simulation_config']
        
        # Setup
        years = config['time_horizon']
        trading_days = years * 252
        dt = 1/252
        
        n_assets = len(self.tickers)
        target_weights = np.array([self.holdings[t]['weight'] for t in self.tickers])
        returns = np.array([self.holdings[t]['return'] for t in self.tickers])
        volatilities = np.array([self.holdings[t]['volatility'] for t in self.tickers])
        
        # Get correlations
        corr_matrix = self.calculate_correlation_matrix()
        chol_matrix = np.linalg.cholesky(corr_matrix)
        
        # GARCH parameters
        garch_params = self.fit_garch_models()
        
        # Regime switcher
        regime_switcher = RegimeSwitcher(self.config['regime_states'])
        
        # Storage
        portfolio_values = np.zeros((self.n_simulations, trading_days + 1))
        portfolio_values[:, 0] = config['starting_value']
        
        rebalance_freq = {'quarterly': 63, 'monthly': 21, 'annual': 252}[
            sim_config['rebalancing_frequency']
        ]
        
        print(f"\n⏳ Running {self.n_simulations:,} simulations...")
        
        for sim in range(self.n_simulations):
            if sim % 5 == 0 or sim == 0:
                print(f"  Simulation {sim}/{self.n_simulations}", flush=True)
            
            # Simulate regime path
            regime_path = regime_switcher.simulate_regime_path(trading_days)
            
            # Initialize GARCH variance for each asset
            garch_variance = {t: volatilities[i]**2 for i, t in enumerate(self.tickers)}
            
            # Initialize asset values
            asset_values = target_weights * portfolio_values[sim, 0]
            
            for day in range(1, trading_days + 1):
                # Get regime multipliers
                ret_mult, vol_mult = regime_switcher.get_multipliers(regime_path[day-1])
                
                # Update GARCH variance
                for i, ticker in enumerate(self.tickers):
                    params = garch_params[ticker]
                    prev_return = returns[i] * dt  # Previous day's return
                    
                    garch_variance[ticker] = (
                        params['omega'] +
                        params['alpha'] * prev_return**2 +
                        params['beta'] * garch_variance[ticker]
                    )
                
                # Generate correlated shocks with Student's t
                z_normal = np.random.normal(0, 1, n_assets)
                chi_sq = np.random.chisquare(sim_config['df_students_t']) / sim_config['df_students_t']
                z_t = z_normal / np.sqrt(chi_sq)
                correlated_shocks = chol_matrix @ z_t
                
                # Calculate returns with regime adjustment
                daily_returns = np.zeros(n_assets)
                for i, ticker in enumerate(self.tickers):
                    mu_adjusted = returns[i] * ret_mult * dt
                    sigma_garch = np.sqrt(garch_variance[ticker]) * vol_mult * np.sqrt(dt)
                    
                    daily_returns[i] = (mu_adjusted - 0.5 * sigma_garch**2 + 
                                       sigma_garch * correlated_shocks[i])
                
                # Update asset values
                asset_values = asset_values * np.exp(daily_returns)
                
                # Rebalancing
                if day % rebalance_freq == 0:
                    asset_values, txn_cost = self.rebalance_portfolio(
                        asset_values, target_weights, sim_config['rebalancing_threshold']
                    )
                    asset_values -= txn_cost
                
                portfolio_values[sim, day] = np.sum(asset_values)
                
                # Annual withdrawal (after year 3)
                year_num = day // 252
                # Check if withdrawals are enabled and if we're past the first withdrawal year
                withdrawal_config = config.get('withdrawal_schedule', {})
                if (day % 252 == 0 and 
                    withdrawal_config.get('enabled', False) and 
                    year_num >= withdrawal_config.get('first_withdrawal_year', 999)):
                    
                    years_since_start = year_num - withdrawal_config['first_withdrawal_year']
                    withdrawal = withdrawal_config['base_amount']
                    
                    # Adjust for inflation if enabled
                    if withdrawal_config.get('adjust_for_inflation', True):
                        withdrawal *= (1 + sim_config['inflation_rate']) ** years_since_start
                    
                    # Tax on withdrawal (assume LTCG)
                    tax = withdrawal * sim_config['tax_rate_ltcg']
                    total_withdrawal = withdrawal + tax
                    
                    portfolio_values[sim, day] -= total_withdrawal
                    portfolio_values[sim, day] = max(portfolio_values[sim, day], 0)
        
        self.portfolio_values = portfolio_values
        self.final_values = portfolio_values[:, -1]
        
        # Adjust for inflation
        inflation = sim_config['inflation_rate']
        inflation_factor = (1 + inflation) ** years
        self.final_values_real = self.final_values / inflation_factor
        
        self._calculate_statistics()
        
        print("✅ Complete!\n")
        
    def bootstrap_parameters(self, n_bootstrap=1000):
        """Bootstrap historical returns to quantify parameter uncertainty"""
        
        block_size = self.config['simulation_config']['bootstrap_block_size']
        
        bootstrapped_returns = {}
        bootstrapped_vols = {}
        
        for ticker in self.tickers:
            data = yf.download(ticker, period='10y', progress=False)
            returns = data['Close'].pct_change().dropna()
            
            boot_rets = []
            boot_vols = []
            
            for _ in range(n_bootstrap):
                # Block bootstrap
                n_blocks = len(returns) // block_size
                indices = np.random.choice(n_blocks, n_blocks, replace=True)
                
                boot_sample = []
                for idx in indices:
                    boot_sample.extend(returns[idx*block_size:(idx+1)*block_size])
                
                boot_rets.append(np.mean(boot_sample) * 252)
                boot_vols.append(np.std(boot_sample) * np.sqrt(252))
            
            bootstrapped_returns[ticker] = {
                'mean': np.mean(boot_rets),
                'std': np.std(boot_rets),
                'percentile_5': np.percentile(boot_rets, 5),
                'percentile_95': np.percentile(boot_rets, 95)
            }
            
            bootstrapped_vols[ticker] = {
                'mean': np.mean(boot_vols),
                'std': np.std(boot_vols)
            }
        
        return bootstrapped_returns, bootstrapped_vols
    
    def _calculate_statistics(self):
        config = self.config['portfolio_metadata']

        # Handle both "10 years" string format and integer format
        if isinstance(config['time_horizon'], str):
            years = int(config['time_horizon'].split()[0])
        else:
            years = config['time_horizon']
        final_values = self.final_values
        
        survived = final_values > 0
        success_rate = np.mean(survived)
        
        successful_finals = final_values[survived]
        
        if len(successful_finals) > 0:
            mean_final = np.mean(successful_finals)
            median_final = np.median(successful_finals)
            std_final = np.std(successful_finals)
            
            percentiles = {
                'p1': np.percentile(successful_finals, 1),
                'p5': np.percentile(successful_finals, 5),
                'p10': np.percentile(successful_finals, 10),
                'p25': np.percentile(successful_finals, 25),
                'p50': np.percentile(successful_finals, 50),
                'p75': np.percentile(successful_finals, 75),
                'p90': np.percentile(successful_finals, 90),
                'p95': np.percentile(successful_finals, 95),
                'p99': np.percentile(successful_finals, 99),
            }
            
            mean_cagr = (mean_final / config['starting_value']) ** (1/years) - 1
            median_cagr = (median_final / config['starting_value']) ** (1/years) - 1
            
            if config.get('target_final_value', 0) > 0:
                prob_achieve_goal = np.mean(successful_finals >= config.get('target_final_value', 0))
                median_vs_goal = median_final / config.get('target_final_value', 0)
            else:
                prob_achieve_goal = None
                median_vs_goal = None
        else:
            mean_final = median_final = std_final = 0
            percentiles = {k: 0 for k in ['p1','p5','p10','p25','p50','p75','p90','p95','p99']}
            mean_cagr = median_cagr = -1
            prob_achieve_goal = 0
            median_vs_goal = 0
        
        # Risk metrics - calculate max drawdowns
        max_drawdowns = []
        for i in range(self.n_simulations):
            cummax = np.maximum.accumulate(self.portfolio_values[i])
            drawdown = (self.portfolio_values[i] - cummax) / cummax
            max_drawdowns.append(np.min(drawdown))
        
        # Get withdrawal amount from nested structure
        withdrawal_config = config.get('withdrawal_schedule', {})
        if withdrawal_config.get('enabled', False):
            withdrawal_years = years - withdrawal_config.get('first_withdrawal_year', 0)
            withdrawal_years = max(0, withdrawal_years)  # Don't count negative years
            total_withdrawn = withdrawal_config.get('base_amount', 0) * withdrawal_years
        else:
            total_withdrawn = 0
        
        net_investment = config['starting_value'] - total_withdrawn
        
        self.results = {
            'success_rate': success_rate,
            'mean_final': mean_final,
            'median_final': median_final,
            'std_final': std_final,
            **percentiles,
            'mean_cagr': mean_cagr,
            'median_cagr': median_cagr,
            'total_withdrawn': total_withdrawn,
            'net_investment': net_investment,
            'mean_max_drawdown': np.mean(max_drawdowns),
            'worst_max_drawdown': np.min(max_drawdowns),
            'median_max_drawdown': np.median(max_drawdowns),
            'prob_double': np.mean(final_values >= 2 * config['starting_value']),
            'prob_triple': np.mean(final_values >= 3 * config['starting_value']),
            'prob_preserve': np.mean(final_values >= config['starting_value']),
            'prob_achieve_goal': prob_achieve_goal,
            'median_vs_goal': median_vs_goal,
        }
        
        self.results['median_final_real'] = np.median(self.final_values_real[survived])
        self.results['mean_final_real'] = np.mean(self.final_values_real[survived])
        
        # Real CAGR
        real_cagr = (self.results['median_final_real'] / 
                     config['starting_value']) ** (1/years) - 1
        self.results['median_cagr_real'] = real_cagr
    
    def print_results(self):
        """Print comprehensive analysis report"""
        config = self.config['portfolio_metadata']  # ✅ Correct
        # Handle both string and integer format
        if isinstance(config['time_horizon'], str):
            years = int(config['time_horizon'].split()[0])
        else:
            years = config['time_horizon']
        r = self.results
        
        print("\n" + "="*70)
        print("MONTE CARLO SIMULATION RESULTS")
        print("="*70)
        
        print("\n📋 CONFIGURATION")
        print(f"  Starting Value:     ${config['starting_value']:,.0f}")
        print(f"  Time Horizon:       {years} years")
        # Get withdrawal amount from nested structure
        withdrawal_config = config.get('withdrawal_schedule', {})
        if withdrawal_config.get('enabled', False):
            print(f"  Annual Withdrawal:  ${withdrawal_config.get('base_amount', 0):,.0f} (starting year {withdrawal_config.get('first_withdrawal_year', 0)})")
        else:
            print(f"  Annual Withdrawal:  $0 (disabled)")
        if config.get('target_final_value', 0) > 0:
            print(f"  Target Goal:        ${config.get('target_final_value', 0):,.0f}")
        print(f"  Simulations:        {self.n_simulations:,}")
        
        print("\n🎯 GOAL ANALYSIS")
        if config.get('target_final_value', 0) > 0:
            print(f"  Target:             ${config.get('target_final_value', 0):,.0f}")
            print(f"  Probability:        {r['prob_achieve_goal']*100:.1f}%")
            print(f"  Median vs Goal:     {r['median_vs_goal']*100:.0f}%")
            
            if r['prob_achieve_goal'] >= 0.80:
                print(f"  Assessment:         ✅ HIGH probability of success")
            elif r['prob_achieve_goal'] >= 0.60:
                print(f"  Assessment:         ✅ GOOD probability of success")
            elif r['prob_achieve_goal'] >= 0.40:
                print(f"  Assessment:         ⚠️  MODERATE probability")
            else:
                print(f"  Assessment:         ❌ LOW probability - adjust strategy")
        
        print("\n📊 SUCCESS METRICS")
        print(f"  Portfolio Survival:  {r['success_rate']*100:.2f}%")
        print(f"  Preserve Capital:    {r['prob_preserve']*100:.2f}%")
        print(f"  Double Capital:      {r['prob_double']*100:.2f}%")
        print(f"  Triple Capital:      {r['prob_triple']*100:.2f}%")
        
        print("\n💰 FINAL PORTFOLIO VALUE")
        print(f"  Mean:                ${r['mean_final']:,.0f}")
        print(f"  Median:              ${r['median_final']:,.0f}")
        print(f"  Std Dev:             ${r['std_final']:,.0f}")
        
        print("\n📈 KEY PERCENTILES")
        print(f"  99th (best 1%):      ${r['p99']:,.0f}")
        print(f"  95th:                ${r['p95']:,.0f}")
        print(f"  90th:                ${r['p90']:,.0f}")
        print(f"  75th:                ${r['p75']:,.0f}")
        print(f"  50th (median):       ${r['p50']:,.0f}")
        print(f"  25th:                ${r['p25']:,.0f}")
        print(f"  10th:                ${r['p10']:,.0f}")
        print(f"  5th:                 ${r['p5']:,.0f}")
        print(f"  1st (worst 1%):      ${r['p1']:,.0f}")
        
        print("\n📊 ANNUAL RETURNS (CAGR)")
        print(f"  Mean:                {r['mean_cagr']*100:.2f}%")
        print(f"  Median:              {r['median_cagr']*100:.2f}%")
        
        print("\n⚠️  RISK ANALYSIS")
        print(f"  Avg Max Drawdown:    {r['mean_max_drawdown']*100:.2f}%")
        print(f"  Median Max Drawdown: {r['median_max_drawdown']*100:.2f}%")
        print(f"  Worst Drawdown:      {r['worst_max_drawdown']*100:.2f}%")
        
        print("\n" + "="*70)
    
    def plot_results(self):
        """Create interactive Plotly + Dash visualizations"""
        
        config = self.config['portfolio_metadata']
        # Handle both string and integer format for time_horizon
        if isinstance(config['time_horizon'], str):
            years = int(config['time_horizon'].split()[0])
        else:
            years = config['time_horizon']
        r = self.results
        
        print("\n🚀 Launching interactive dashboard...")
        print("   Dashboard will open in your browser automatically")
        print("   Press Ctrl+C in terminal to stop server\n")
        
        # Create Dash app
        app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
        
        # Time series data
        time_years = np.arange(self.portfolio_values.shape[1]) / 252
        
        # Prepare data
        percentiles_plot = [1, 5, 10, 25, 50, 75, 90, 95, 99]
        bands = np.percentile(self.portfolio_values, percentiles_plot, axis=0)
        successful = self.final_values[self.final_values > 0]
        returns_cagr = ((successful / config['starting_value']) ** (1/years) - 1) * 100
        
        # Drawdowns
        drawdowns = []
        for i in range(self.n_simulations):
            cummax = np.maximum.accumulate(self.portfolio_values[i])
            dd = (self.portfolio_values[i] - cummax) / cummax
            drawdowns.append(np.min(dd) * 100)
        
        # 1. Fan Chart - Individual simulation paths
        fig1 = go.Figure()
        
        # Sample 50-100 individual paths
        n_paths_to_show = min(100, self.n_simulations)
        path_indices = np.random.choice(self.n_simulations, n_paths_to_show, replace=False)
        
        for idx in path_indices:
            fig1.add_trace(go.Scatter(
                x=time_years,
                y=self.portfolio_values[idx],
                mode='lines',
                line=dict(width=0.5, color='rgba(0, 128, 128, 0.3)'),
                showlegend=False,
                hoverinfo='skip'
            ))
        
        # Add mean line (manually smoothed)
        mean_path = np.mean(self.portfolio_values, axis=0)
        
        # Apply moving average smoothing
        from scipy.ndimage import gaussian_filter1d
        smoothed_mean = gaussian_filter1d(mean_path, sigma=25)
        
        fig1.add_trace(go.Scatter(
            x=time_years,
            y=smoothed_mean,
            mode='lines',
            name='Mean',
            line=dict(color='blue', width=3),
            hovertemplate='Year %{x:.1f}<br>Mean: $%{y:,.0f}<extra></extra>'
        ))
        
        # Target line
        if config.get('target_final_value', 0) > 0:
            fig1.add_hline(y=config.get('target_final_value', 0), 
                          line_dash="dash", line_color="red",
                          annotation_text=f"Goal: ${config.get('target_final_value', 0):,.0f}",
                          annotation_position="right")
        
        fig1.update_layout(
            title=dict(text=f"<b>Monte Carlo Simulation - {self.n_simulations:,} Simulations</b>", font=dict(size=25)),
            xaxis_title="<b>Years</b>",
            yaxis_title="<b>Portfolio Value ($)</b>",
            hovermode='x unified',
            template='plotly_white',
            height=500,
            xaxis=dict(
                title=dict(font=dict(size=15)),
                tickfont=dict(size=13)  # ADD THIS - controls the numbers on axis
            ),
            yaxis=dict(
                title=dict(font=dict(size=15)),
                tickfont=dict(size=13)  # ADD THIS - controls the numbers on axis
            )
        )
        
        # 2. Final Value Distribution
        fig2 = go.Figure()
        
        fig2.add_trace(go.Histogram(
            x=successful,
            nbinsx=50,
            name='Final Values',
            marker_color='skyblue',
            marker_line_color='black',
            marker_line_width=1,
            hovertemplate='Value: $%{x:,.0f}<br>Count: %{y}<extra></extra>'
        ))
        
        fig2.add_vline(x=np.mean(successful), line_dash="dash", line_color="red",
              annotation_text=f"Mean: ${np.mean(successful):,.0f}",
              annotation_position="top right", annotation=dict(xshift=-10))
        fig2.add_vline(x=np.median(successful), line_dash="dash", line_color="darkgreen",
                      annotation_text=f"Median: ${np.median(successful):,.0f}",
                      annotation_position="top left", annotation=dict(xshift=10))  # Changed from "top left"
        
        if config.get('target_final_value', 0) > 0:
            fig2.add_vline(x=config.get('target_final_value', 0), line_dash="dot", line_color="orange",
                          annotation_text=f"Goal: ${config.get('target_final_value', 0):,.0f}",
                          annotation_position="top left", annotation=dict(xshift=5))
        
        fig2.update_layout(
            title=dict(text="<b>Final Value Distribution</b>", font=dict(size=25)),
            xaxis_title="Final Value ($)",
            yaxis_title="Frequency",
            template='plotly_white',
            height=400
        )
        
        # 3. Percentiles Bar Chart
        fig3 = go.Figure()
        
        percentile_labels = ['1st', '5th', '10th', '25th', '50th', '75th', '90th', '95th', '99th']
        percentile_values = [r['p1'], r['p5'], r['p10'], r['p25'], r['p50'], 
                            r['p75'], r['p90'], r['p95'], r['p99']]
        
        colors_bar = px.colors.sequential.Plasma
        
        fig3.add_trace(go.Bar(
            y=percentile_labels,
            x=percentile_values,
            orientation='h',
            marker_color=colors_bar,
            marker_line_color='black',
            marker_line_width=1,
            text=[f'${v:,.0f}' for v in percentile_values],
            textposition='outside',
            hovertemplate='%{y}: $%{x:,.0f}<extra></extra>'
        ))
        
        if config.get('target_final_value', 0) > 0:
            fig3.add_vline(x=config.get('target_final_value', 0), line_dash="dash", line_color="orange", annotation_text="Goal", annotation_position="top left")
        
        fig3.update_layout(
            title=dict(text="<b>Outcome Percentiles</b>", font=dict(size=25)),
            xaxis_title="Final Value ($)",
            template='plotly_white',
            height=400,
            xaxis=dict(
                title=dict(font=dict(size=15)),
                tickfont=dict(size=13)  # ADD THIS - controls the numbers on axis
            )
        )
        
        # 4. Success Metrics - Gauge Charts
        fig4 = make_subplots(
            rows=1, cols=5 if config.get('target_final_value', 0) > 0 else 4,
            specs=[[{'type': 'indicator'}] * (5 if config.get('target_final_value', 0) > 0 else 4)],
            subplot_titles=['Survive', 'Preserve', 'Double', 'Triple', 'Goal'] if config.get('target_final_value', 0) > 0 else ['Survive', 'Preserve', 'Double', 'Triple'],
            horizontal_spacing=0.075
        )
                
        metrics = [
            ('Survive', r['success_rate'] * 100),
            ('Preserve', r['prob_preserve'] * 100),
            ('Double', r['prob_double'] * 100),
            ('Triple', r['prob_triple'] * 100),
        ]
        
        if config.get('target_final_value', 0) > 0:
            metrics.append(('Goal', r['prob_achieve_goal'] * 100))
        
        for idx, (name, value) in enumerate(metrics, 1):
            fig4.add_trace(go.Indicator(
                mode="gauge+number",
                value=value,
                number={'suffix': "%", 'font': {'size': 20}},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "rgba(0,0,0,0)"},  # Transparent bar
                    'steps': [
                        {'range': [0, 40], 'color': "lightcoral"},
                        {'range': [40, 70], 'color': "lightyellow"},
                        {'range': [70, 100], 'color': "lightgreen"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 1,
                        'value': value  # Use the actual value instead of fixed 50
                    }
                }
            ), row=1, col=idx)
        
        fig4.update_layout(
            title=dict(text="<b>Success Probabilities</b>", font=dict(size=25)),
            template='plotly_white',
            height=400
        )
        
        # 5. Return Distribution
        fig5 = go.Figure()
        
        fig5.add_trace(go.Histogram(
            x=returns_cagr,
            nbinsx=50,
            marker_color='lightcoral',
            marker_line_color='black',
            marker_line_width=1,
            hovertemplate='CAGR: %{x:.1f}%<br>Count: %{y}<extra></extra>'
        ))
        
        fig5.add_vline(x=np.mean(returns_cagr), line_dash="dash", line_color="darkred",
                      annotation_text=f"Mean: {np.mean(returns_cagr):.1f}%",
                          annotation_position="top right", annotation=dict(xshift=-10))
        fig5.add_vline(x=np.median(returns_cagr), line_dash="dash", line_color="darkgreen",
                      annotation_text=f"Median: {np.median(returns_cagr):.1f}%",
                          annotation_position="top left", annotation=dict(xshift=10))
        
        fig5.update_layout(
            title=dict(text="<b>Compound Annual Growth Rate (CAGR) Distribution</b>", font=dict(size=25)),
            xaxis_title="CAGR (%)",
            yaxis_title="Frequency",
            template='plotly_white',
            height=400,
            xaxis=dict(
                title=dict(font=dict(size=15)),
                tickfont=dict(size=13)  # ADD THIS - controls the numbers on axis
            )
        )
        
        # 6. Drawdown Distribution
        fig6 = go.Figure()
        
        fig6.add_trace(go.Histogram(
            x=drawdowns,
            nbinsx=50,
            marker_color='orange',
            marker_line_color='black',
            marker_line_width=1,
            hovertemplate='Drawdown: %{x:.1f}%<br>Count: %{y}<extra></extra>'
        ))
        
        fig6.add_vline(x=np.mean(drawdowns), line_dash="dash", line_color="red",
                      annotation_text=f"Mean: {np.mean(drawdowns):.1f}%",
                          annotation_position="top right", annotation=dict(xshift=-20))
        fig6.add_vline(x=np.median(drawdowns), line_dash="dash", line_color="darkred",
                      annotation_text=f"Median: {np.median(drawdowns):.1f}%",
                          annotation_position="top left", annotation=dict(xshift=20))
        
        fig6.update_layout(
            title=dict(text="<b>Maximum Drawdown Distribution</b>", font=dict(size=25)),
            xaxis_title="Max Drawdown (%)",
            yaxis_title="Frequency",
            template='plotly_white',
            height=400,
            xaxis=dict(
                title=dict(font=dict(size=15)),
                tickfont=dict(size=13)  # ADD THIS - controls the numbers on axis
            ),
            yaxis=dict(
                title=dict(font=dict(size=15)),
                tickfont=dict(size=13)  # ADD THIS - controls the numbers on axis
            )
        )
        
        # 7. Asset Allocation Pie
        fig7 = go.Figure()
        
        weights = np.array([self.holdings[t]['weight'] for t in self.tickers])
        
        fig7.add_trace(go.Pie(
            labels=self.tickers,
            values=weights,
            hole=0.3,
            textposition='auto',
            textinfo='label+percent',
            hovertemplate='%{label}<br>%{percent}<extra></extra>'
        ))
        
        fig7.update_layout(
            title=dict(text="<b>Asset Allocation</b>", font=dict(size=25)),
            template='plotly_white',
            height=400
        )
        
        # 8. Goal Achievement or Value Progression
        if config.get('target_final_value', 0) > 0:
            fig8 = go.Figure()
            
            goal_ratios = successful / config.get('target_final_value', 0)
            
            fig8.add_trace(go.Histogram(
                x=goal_ratios,
                nbinsx=50,
                marker_color='mediumseagreen',
                marker_line_color='black',
                marker_line_width=1,
                hovertemplate='Ratio: %{x:.2f}<br>Count: %{y}<extra></extra>'
            ))
            
            fig8.add_vline(x=1.0, line_dash="dash", line_color="red", line_width=3,
                          annotation_text="Goal: 1.0")
            fig8.add_vline(x=np.median(goal_ratios), line_dash="dash", line_color="darkgreen",
                          annotation_text=f"Median: {np.median(goal_ratios):.2f}")
            
            fig8.update_layout(
                title=dict(text="<b>Goal Achievement Ratio</b>", font=dict(size=25)),
                xaxis_title="Final Value / Goal",
                yaxis_title="Frequency",
                template='plotly_white',
                height=400,
                xaxis=dict(
                    title=dict(font=dict(size=15)),
                    tickfont=dict(size=13)  # ADD THIS - controls the numbers on axis
                ),
                yaxis=dict(
                    title=dict(font=dict(size=15)),
                    tickfont=dict(size=13)  # ADD THIS - controls the numbers on axis
                )
            )
        else:
            fig8 = go.Figure()
            
            p10 = np.percentile(self.portfolio_values, 10, axis=0)
            p50 = np.percentile(self.portfolio_values, 50, axis=0)
            p90 = np.percentile(self.portfolio_values, 90, axis=0)
            
            fig8.add_trace(go.Scatter(x=time_years, y=p10, name='10th', 
                                     line=dict(color='red', width=2)))
            fig8.add_trace(go.Scatter(x=time_years, y=p50, name='Median', 
                                     line=dict(color='green', width=3)))
            fig8.add_trace(go.Scatter(x=time_years, y=p90, name='90th', 
                                     line=dict(color='blue', width=2)))
            
            fig8.update_layout(
                title=dict(text="<b>Value Progression by Percentile</b>", font=dict(size=25)),
                xaxis_title="Years",
                yaxis_title="Portfolio Value ($)",
                template='plotly_white',
                height=400,
                hovermode='x unified'
            )
        
        # Dashboard Layout
        # Dashboard Layout
        content = dbc.Container([
            # Header
            dbc.Row([
                dbc.Col([
                    html.H1("Portfolio Monte Carlo Analysis Dashboard", 
                            style={'textAlign': 'center', 'color': '#2c3e50', 'marginBottom': 10,
                                  'fontFamily': 'Albert Sans, sans-serif', 'fontWeight': 'bold'}),
                    html.H3(f"✨ {years}-Year Analysis | {self.n_simulations:,} Simulations", 
                           style={'textAlign': 'center', 'color': '#16a085',
                                 'fontFamily': 'Albert Sans, sans-serif'})
                ])
            ], className="mb-4"),
            
            # Summary stats cards
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("Starting Value", style={'fontFamily': 'Albert Sans, sans-serif', 
                                   'fontWeight': 'bold', 'color': '#2E86AB', 'fontSize': '16px'}),
                            html.H2(f"${config['starting_value']:,.0f}", 
                                   style={'fontFamily': 'Albert Sans, sans-serif', 'fontWeight': 'bold'})
                        ])
                    ], className="mb-3", style={'backgroundColor': '#F8F9FA', 'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'})
                ], width=3),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("Median Final", style={'fontFamily': 'Albert Sans, sans-serif', 
                                   'fontWeight': 'bold', 'color': '#06A77D', 'fontSize': '16px'}),
                            html.H2(f"${r['median_final']:,.0f}", 
                                   style={'fontFamily': 'Albert Sans, sans-serif', 'fontWeight': 'bold'})
                        ])
                    ], className="mb-3", style={'backgroundColor': '#F8F9FA', 'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'})
                ], width=3),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("Goal Achievement", style={'fontFamily': 'Albert Sans, sans-serif', 
                                   'fontWeight': 'bold', 'color': '#F18F01', 'fontSize': '16px'}),
                            html.H2(f"{r['prob_achieve_goal']*100:.1f}%" if r['prob_achieve_goal'] is not None else "N/A", 
                                   style={'fontFamily': 'Albert Sans, sans-serif', 'fontWeight': 'bold'})
                        ])
                    ], className="mb-3", style={'backgroundColor': '#F8F9FA', 'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'})
                ], width=3),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("Median CAGR", style={'fontFamily': 'Albert Sans, sans-serif', 
                                   'fontWeight': 'bold', 'color': '#A23B72', 'fontSize': '16px'}),
                            html.H2(f"{r['median_cagr']*100:.2f}%", 
                                   style={'fontFamily': 'Albert Sans, sans-serif', 'fontWeight': 'bold'})
                        ])
                    ], className="mb-3", style={'backgroundColor': '#F8F9FA', 'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'})
                ], width=3)
            ], className="mb-4"),
            
            # Row 1: Fan chart (full width)
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            dcc.Graph(figure=fig1, config={'displayModeBar': False})
                        ])
                    ], style={'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'})
                ], width=12)
            ], className="mb-4"),
            
            # Row 2: Final value + Percentiles
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            dcc.Graph(figure=fig2, config={'displayModeBar': False})
                        ])
                    ], style={'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'})
                ], width=6),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            dcc.Graph(figure=fig3, config={'displayModeBar': False})
                        ])
                    ], style={'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'})
                ], width=6)
            ], className="mb-4"),
            
            # Row 3: Success metrics + Returns
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            dcc.Graph(figure=fig4, config={'displayModeBar': False})
                        ])
                    ], style={'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'})
                ], width=6),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            dcc.Graph(figure=fig5, config={'displayModeBar': False})
                        ])
                    ], style={'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'})
                ], width=6)
            ], className="mb-4"),
            
            # Row 4: Drawdowns + Allocation
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            dcc.Graph(figure=fig6, config={'displayModeBar': False})
                        ])
                    ], style={'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'})
                ], width=6),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            dcc.Graph(figure=fig7, config={'displayModeBar': False})
                        ])
                    ], style={'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'})
                ], width=6)
            ], className="mb-4"),
            
            # Row 5: Goal/Progression (full width)
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            dcc.Graph(figure=fig8, config={'displayModeBar': False})
                        ])
                    ], style={'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'})
                ], width=12)
            ], className="mb-4"),
            
            # Footer
            html.Div([
                html.P("🎯 Interactive Dashboard | Hover for details | Click legend to toggle",
                      style={'textAlign': 'center', 'color': '#7f8c8d', 'fontSize': 12,
                            'fontFamily': 'Albert Sans, sans-serif'})
            ])
            
        ], fluid=True, style={'backgroundColor': '#FFFFFF', 'padding': '30px'})
        
        app.layout = html.Div([content])
        
        # Auto-open browser
        def open_browser():
            webbrowser.open_new("http://127.0.0.1:8050/")
        
        Timer(1, open_browser).start()
        
        # Run server
        app.run(debug=False, port=8050)
    
    def export_results(self, filename='portfolio_analysis.csv'):
        config = self.config['portfolio_metadata']
        # Handle both string and integer format
        if isinstance(config['time_horizon'], str):
            years = int(config['time_horizon'].split()[0])
        else:
            years = config['time_horizon']
        
        df = pd.DataFrame({
            'simulation': range(self.n_simulations),
            'final_value': self.final_values,
            'cagr_pct': ((self.final_values / config['starting_value']) ** 
                        (1/years) - 1) * 100,
        })
        df.to_csv(filename, index=False)
        print(f"✅ Results exported to {filename}")
        
class RegimeSwitcher:
    """Markov regime switching model"""
    
    def __init__(self, regime_config):
        self.regimes = regime_config
        self.states = list(regime_config.keys())
        self.n_states = len(self.states)
        
        # Build transition matrix
        self.transition_matrix = np.zeros((self.n_states, self.n_states))
        for i, state in enumerate(self.states):
            probs = regime_config[state]['transition_probs']
            for j, next_state in enumerate(self.states):
                self.transition_matrix[i, j] = probs[next_state]
    
    def simulate_regime_path(self, n_days, initial_state='normal'):
        """Generate regime path for simulation"""
        
        state_idx = self.states.index(initial_state)
        regime_path = np.zeros(n_days, dtype=int)
        regime_path[0] = state_idx
        
        for day in range(1, n_days):
            # Sample next state from transition probabilities
            regime_path[day] = np.random.choice(
                self.n_states,
                p=self.transition_matrix[regime_path[day-1]]
            )
        
        return regime_path
    
    def get_multipliers(self, regime_idx):
        """Get return and volatility multipliers for regime"""
        state = self.states[regime_idx]
        return (
            self.regimes[state]['return_multiplier'],
            self.regimes[state]['volatility_multiplier']
        )

def main():
    """Main execution"""
    print("\n" + "="*70)
    print("PROFESSIONAL PORTFOLIO MONTE CARLO SIMULATOR")
    print("="*70)
    
    simulator = SimplifiedPortfolioMonteCarlo('mc_config.json')
    
    input("Press Enter to run simulation...")
    
    simulator.run_simulation()
    simulator.print_results()
    
    show_plots = input("Launch interactive dashboard? (yes/no): ").strip().lower()
    if show_plots in ['yes', 'y']:
        try:
            print("\n" + "="*70)
            print("Starting Dash server...")
            print("Dashboard will open automatically in your browser")
            print("Press Ctrl+C to stop the server when done")
            print("="*70 + "\n")
            simulator.plot_results()
        except KeyboardInterrupt:
            print("\n✅ Dashboard closed")
        except Exception as e:
            print(f"⚠️  Dashboard error: {e}")
    
    export = input("\nExport results? (yes/no): ").strip().lower()
    if export in ['yes', 'y']:
        filename = input("Filename (default: portfolio_analysis.csv): ").strip()
        if not filename:
            filename = "portfolio_analysis.csv"
        simulator.export_results(filename)
    
    print("\n✅ Analysis complete!\n")


if __name__ == "__main__":
    main()