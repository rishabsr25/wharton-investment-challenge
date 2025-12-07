import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import warnings
warnings.filterwarnings('ignore')
from scipy.stats import multivariate_normal
from arch import arch_model  # pip install arch
import json

import yfinance as yf
from datetime import datetime, timedelta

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
        
    def adjust_for_mean_reversion(self, returns, volatilities, tickers):
        """Apply mean reversion to extreme parameters"""
        adjusted_returns = []
        adjusted_vols = []
        
        print("\n⚠️  MEAN REVERSION ADJUSTMENTS")
        print("-" * 70)
        
        for ret, vol, ticker in zip(returns, volatilities, tickers):  # ← Add ticker here
            # Return adjustment
            if ret > 0.25:
                shrinkage = min(0.5, (ret - 0.25) / 0.15)
                adj_ret = ret * (1 - shrinkage) + 0.12 * shrinkage
                print(f"  {ticker:8s} Return: {ret*100:5.1f}% → {adj_ret*100:5.1f}%")
            else:
                adj_ret = ret
            
            # Volatility adjustment
            if vol > 0.45:
                shrinkage = min(0.4, (vol - 0.45) / 0.15)
                adj_vol = vol * (1 - shrinkage) + 0.35 * shrinkage
                print(f"  {ticker:8s} Vol:    {vol*100:5.1f}% → {adj_vol*100:5.1f}%")
            else:
                adj_vol = vol
            
            # Hard cap
            if adj_vol > 0.55:
                adj_vol = 0.55
                print(f"  {ticker:8s} Vol:    {vol*100:5.1f}% → 55.0% (CAPPED)")
            
            adjusted_returns.append(adj_ret)
            adjusted_vols.append(adj_vol)
        
        print("-" * 70)
        return np.array(adjusted_returns), np.array(adjusted_vols)
        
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
        
        returns, volatilities = self.adjust_for_mean_reversion(returns, volatilities, self.tickers)
        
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
        config = self.config['portfolio_metadata']
        # Handle both string and integer format
        if isinstance(config['time_horizon'], str):
            years = int(config['time_horizon'].split()[0])
        else:
            years = config['time_horizon']
        r = self.results
        
            # Calculate portfolio expected return
        weights = np.array([self.holdings[t]['weight'] for t in self.tickers])
        returns = np.array([self.holdings[t]['return'] for t in self.tickers])
        portfolio_return = np.sum(weights * returns)
        
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
        
        time_years = np.arange(self.portfolio_values.shape[1]) / 252
        
        # 1. Fan chart
        ax1 = fig.add_subplot(gs[0, :2])
        percentiles = [5, 10, 25, 50, 75, 90, 95]
        bands = np.percentile(self.portfolio_values, percentiles, axis=0)
        
        ax1.fill_between(time_years, bands[0], bands[-1], alpha=0.15, color='blue', label='5th-95th percentile')
        ax1.fill_between(time_years, bands[1], bands[-2], alpha=0.25, color='blue', label='10th-90th percentile')
        ax1.fill_between(time_years, bands[2], bands[-3], alpha=0.35, color='blue', label='25th-75th percentile')
        ax1.plot(time_years, bands[3], 'b-', linewidth=3, label='Median')
        
        if config.get('target_final_value', 0) > 0:
            ax1.axhline(config.get('target_final_value', 0), color='green', linestyle='--', linewidth=2, label='Goal')
        
        ax1.set_xlabel('Years', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Portfolio Value ($)', fontsize=12, fontweight='bold')
        ax1.set_title('Portfolio Projections', fontsize=14, fontweight='bold')
        ax1.legend(loc='upper left')
        ax1.grid(True, alpha=0.3)
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
        
        # 2. Final value distribution
        ax2 = fig.add_subplot(gs[0, 2])
        successful = self.final_values[self.final_values > 0]
        ax2.hist(successful, bins=50, edgecolor='black', alpha=0.7, color='skyblue')
        ax2.axvline(np.median(successful), color='red', linestyle='--', linewidth=2, label='Median')
        if config.get('target_final_value', 0) > 0:
            ax2.axvline(config.get('target_final_value', 0), color='green', linestyle='--', linewidth=2, label='Goal')
        ax2.set_xlabel('Final Value ($)', fontsize=10)
        ax2.set_ylabel('Frequency', fontsize=10)
        ax2.set_title('Final Value Distribution', fontsize=12, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3, axis='y')
        ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1e6:.1f}M'))
        
        # 3. Returns distribution
        ax3 = fig.add_subplot(gs[1, 0])
        returns_cagr = ((successful / config['starting_value']) ** (1/years) - 1) * 100
        ax3.hist(returns_cagr, bins=50, edgecolor='black', alpha=0.7, color='lightcoral')
        ax3.axvline(np.median(returns_cagr), color='darkgreen', linestyle='--', linewidth=2, label='Median')
        ax3.axvline(portfolio_return*100, color='blue', linestyle=':', linewidth=2, label='Expected')
        ax3.set_xlabel('Annual Return (CAGR %)', fontsize=10)
        ax3.set_ylabel('Frequency', fontsize=10)
        ax3.set_title('Return Distribution', fontsize=12, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3, axis='y')
        
        # 4. Success probabilities
        ax4 = fig.add_subplot(gs[1, 1])
        metrics = {
            'Survive': r['success_rate'] * 100,
            'Preserve\nCapital': r['prob_preserve'] * 100,
            'Double': r['prob_double'] * 100,
        }
        if config.get('target_final_value', 0) > 0:
            metrics['Reach\nGoal'] = r['prob_achieve_goal'] * 100
        
        colors = ['green' if v >= 70 else 'orange' if v >= 40 else 'red' for v in metrics.values()]
        bars = ax4.bar(metrics.keys(), metrics.values(), color=colors, alpha=0.7, edgecolor='black')
        ax4.set_ylabel('Probability (%)', fontsize=10)
        ax4.set_title('Success Probabilities', fontsize=12, fontweight='bold')
        ax4.set_ylim(0, 105)
        ax4.grid(True, alpha=0.3, axis='y')
        
        for bar, val in zip(bars, metrics.values()):
            ax4.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 2,
                    f'{val:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # 5. Drawdown distribution
        ax5 = fig.add_subplot(gs[1, 2])
        max_drawdowns = []
        for i in range(min(1000, self.n_simulations)):  # Sample for speed
            cummax = np.maximum.accumulate(self.portfolio_values[i])
            drawdown = (self.portfolio_values[i] - cummax) / cummax
            max_drawdowns.append(np.min(drawdown) * 100)
        
        ax5.hist(max_drawdowns, bins=50, edgecolor='black', alpha=0.7, color='salmon')
        ax5.axvline(np.median(max_drawdowns), color='darkred', linestyle='--', linewidth=2, label='Median')
        ax5.set_xlabel('Max Drawdown (%)', fontsize=10)
        ax5.set_ylabel('Frequency', fontsize=10)
        ax5.set_title('Drawdown Distribution', fontsize=12, fontweight='bold')
        ax5.legend()
        ax5.grid(True, alpha=0.3, axis='y')
        
        plt.suptitle(f'Monte Carlo Portfolio Analysis - {years} Years', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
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
    
    show_plots = input("\nShow visualizations? (yes/no): ").strip().lower()
    if show_plots in ['yes', 'y']:
        simulator.plot_results()
    
    export = input("\nExport results? (yes/no): ").strip().lower()
    if export in ['yes', 'y']:
        filename = input("Filename (default: portfolio_analysis.csv): ").strip()
        if not filename:
            filename = "portfolio_analysis.csv"
        simulator.export_results(filename)
    
    print("\n✅ Analysis complete!\n")

if __name__ == "__main__":
    main()
    
    

    