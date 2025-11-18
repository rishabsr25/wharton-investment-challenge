"""
Professional Portfolio Monte Carlo Simulator
Windows Edition with Short-Term Bond Premium
Compatible with Windows 10/11 and Python 3.8+
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats
import yfinance as yf
from datetime import datetime, timedelta
import warnings
import sys
import os

warnings.filterwarnings('ignore')

# Windows compatibility check
def check_windows_setup():
    """Verify Windows environment and dependencies"""
    print("\n" + "="*70)
    print("CHECKING WINDOWS ENVIRONMENT")
    print("="*70)
    
    # Check Python version
    py_version = sys.version_info
    print(f"✓ Python {py_version.major}.{py_version.minor}.{py_version.micro}")
    
    if py_version.major < 3 or (py_version.major == 3 and py_version.minor < 8):
        print("❌ ERROR: Python 3.8+ required")
        print("   Download from: https://www.python.org/downloads/")
        input("Press Enter to exit...")
        sys.exit(1)
    
    # Check required packages
    required = {
        'numpy': 'NumPy',
        'matplotlib': 'Matplotlib', 
        'pandas': 'Pandas',
        'scipy': 'SciPy',
        'yfinance': 'yfinance'
    }
    
    missing = []
    for module, name in required.items():
        try:
            __import__(module)
            print(f"✓ {name}")
        except ImportError:
            print(f"❌ {name} not installed")
            missing.append(module)
    
    if missing:
        print("\n" + "="*70)
        print("MISSING PACKAGES - INSTALLATION REQUIRED")
        print("="*70)
        print("\nOpen Command Prompt (cmd) or PowerShell and run:")
        print(f"\n  pip install {' '.join(missing)}")
        print("\nOr install all at once:")
        print("\n  pip install numpy matplotlib pandas scipy yfinance")
        print("\n" + "="*70)
        input("\nPress Enter to exit...")
        sys.exit(1)
    
    print("\n✅ All requirements satisfied!")
    print("="*70)
    return True


class ProfessionalPortfolioMonteCarlo:
    """
    Professional-grade Monte Carlo simulation for investment portfolios
    
    Features:
    - Geometric Brownian Motion with drift correction
    - Fat-tailed distributions (Student's t)
    - Mean reversion adjustment
    - Volatility adjustment for extreme values
    - Historical correlation modeling
    - SHORT-TERM BOND PREMIUM (1-3 years)
    """
    
    def __init__(self):
        self.n_simulations = 10000
        self.portfolio_config = {}
        self.results = {}
        self.historical_data = {}
        
    def get_ticker_data(self, ticker, years_history=10):
        """Fetch and validate historical data"""
        try:
            print(f"  Fetching {ticker}...", end=" ", flush=True)
            
            end_date = datetime.now()
            start_date = end_date - timedelta(days=years_history*365)
            hist = yf.download(ticker, start=start_date, end=end_date, 
                             progress=False, auto_adjust=True)
            
            if hist.empty:
                print("❌ No data")
                return None
            
            # Handle column structure
            if 'Close' in hist.columns:
                close_prices = hist['Close']
            elif isinstance(hist.columns, pd.MultiIndex):
                close_prices = hist['Close'].iloc[:, 0]
            else:
                close_prices = hist.iloc[:, 0]
            
            # Require minimum data
            if len(hist) < 252:
                print(f"❌ Insufficient ({len(hist)} days)")
                return None
            
            # Calculate returns
            daily_returns = close_prices.pct_change().dropna()
            
            # Remove extreme outliers (>50% daily moves)
            daily_returns = daily_returns[(daily_returns > -0.5) & (daily_returns < 0.5)]
            
            if len(daily_returns) < 200:
                print("❌ Insufficient clean data")
                return None
            
            # Calculate statistics
            mean_return = float(daily_returns.mean())
            std_return = float(daily_returns.std())
            
            # Annualize
            annual_return = (1 + mean_return) ** 252 - 1
            annual_volatility = std_return * np.sqrt(252)
            
            # Sharpe ratio
            sharpe = (annual_return - 0.03) / annual_volatility if annual_volatility > 0 else 0
            
            # Mean reversion adjustment
            adjusted_return = annual_return
            if annual_return > 0.30:
                shrinkage_factor = min(0.5, (annual_return - 0.30) / 0.20)
                adjusted_return = annual_return * (1 - shrinkage_factor) + 0.10 * shrinkage_factor
                print(f"✅ {annual_return*100:.1f}% → {adjusted_return*100:.1f}% (reversion)")
            else:
                print(f"✅ Ret: {annual_return*100:.1f}%, Vol: {annual_volatility*100:.1f}%")
            
            # Volatility adjustment
            original_volatility = annual_volatility
            
            if annual_volatility > 0.50:
                shrinkage = min(0.6, (annual_volatility - 0.50) / 0.30)
                annual_volatility = annual_volatility * (1 - shrinkage) + 0.40 * shrinkage
                print(f"  ⚠️  Vol adjusted: {original_volatility*100:.1f}% → {annual_volatility*100:.1f}%")
            elif annual_volatility > 0.40:
                shrinkage = (annual_volatility - 0.40) / 0.10 * 0.3
                annual_volatility = annual_volatility * (1 - shrinkage) + 0.35 * shrinkage
                print(f"  ⚠️  Vol adjusted: {original_volatility*100:.1f}% → {annual_volatility*100:.1f}%")
            
            if annual_volatility > 0.60:
                annual_volatility = 0.60
                print(f"  ⚠️  Vol capped at 60%")
            
            return {
                'ticker': ticker,
                'return': adjusted_return,
                'original_return': annual_return,
                'volatility': annual_volatility,
                'original_volatility': original_volatility,
                'sharpe': sharpe,
                'daily_returns': daily_returns,
                'data_points': len(daily_returns)
            }
            
        except Exception as e:
            print(f"❌ Error: {str(e)[:40]}")
            return None
    
    def calculate_correlation_matrix(self, tickers_data):
        """Calculate correlation matrix from historical returns"""
        
        if len(tickers_data) < 2:
            return np.array([[1.0]])
        
        returns_dict = {}
        for ticker, data in tickers_data.items():
            if 'daily_returns' in data and isinstance(data['daily_returns'], pd.Series):
                returns_dict[ticker] = data['daily_returns']
        
        if len(returns_dict) < 2:
            n = len(tickers_data)
            corr_matrix = np.eye(n) * 0.4 + 0.6 * np.ones((n, n))
            np.fill_diagonal(corr_matrix, 1.0)
            return corr_matrix
        
        try:
            df = pd.DataFrame(returns_dict)
            df = df.dropna()
            
            if df.empty or len(df) < 50:
                n = len(tickers_data)
                corr_matrix = np.eye(n) * 0.35 + 0.65 * np.ones((n, n))
                np.fill_diagonal(corr_matrix, 1.0)
                return corr_matrix
            
            corr_matrix = df.corr().values
        except Exception:
            print(f"  ⚠️  Using default correlations")
            n = len(tickers_data)
            corr_matrix = np.eye(n) * 0.35 + 0.65 * np.ones((n, n))
            np.fill_diagonal(corr_matrix, 1.0)
            return corr_matrix
        
        # Handle NaN and ensure positive semi-definite
        corr_matrix = np.nan_to_num(corr_matrix, nan=0.5)
        eigenvalues, eigenvectors = np.linalg.eigh(corr_matrix)
        eigenvalues[eigenvalues < 0] = 0.01
        corr_matrix = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
        
        # Restore unit diagonal
        d = np.sqrt(np.diag(corr_matrix))
        corr_matrix = corr_matrix / d[:, None] / d[None, :]
        
        return corr_matrix
    
    def calculate_bond_metrics(self, maturity, base_return):
        """Calculate bond metrics with SHORT-TERM PREMIUM"""
        
        base_volatility = 0.015 + (maturity * 0.004)
        
        # SHORT-TERM BOND PREMIUM
        if maturity <= 3:
            premium_factor = (4 - maturity) / 3
            return_premium = 0.01 * premium_factor  # Up to 1%
            adjusted_return = base_return + return_premium
            
            volatility_reduction = 0.3 * premium_factor
            adjusted_volatility = base_volatility * (1 - volatility_reduction)
            
            print(f"  ✨ SHORT-TERM: +{return_premium*100:.2f}% return, -{volatility_reduction*100:.0f}% vol")
            
        elif maturity <= 7:
            premium_factor = (8 - maturity) / 4
            return_premium = 0.003 * premium_factor
            adjusted_return = base_return + return_premium
            adjusted_volatility = base_volatility
            
            if return_premium > 0.001:
                print(f"  ✨ Medium-term: +{return_premium*100:.2f}% return")
            
        else:
            duration_penalty = min(0.002, (maturity - 7) * 0.0002)
            adjusted_return = base_return - duration_penalty
            adjusted_volatility = base_volatility * 1.1
            
            if duration_penalty > 0.0001:
                print(f"  ⚠️  Long-term: -{duration_penalty*100:.2f}% penalty")
        
        return adjusted_return, adjusted_volatility
    
    def get_user_inputs(self):
        """Interactive input collection"""
        
        print("\n" + "="*70)
        print("PROFESSIONAL MONTE CARLO PORTFOLIO SIMULATOR")
        print("✨ SHORT-TERM BOND PREFERENCE EDITION ✨")
        print("="*70)
        print("\n🌟 SHORT-TERM BONDS (1-3 years):")
        print("  • +0.5-1.0% return premium")
        print("  • -30% volatility for 1Y bonds")
        print("  • Better risk-adjusted performance")
        print("="*70)
        
        print("\n📊 PORTFOLIO CONFIGURATION")
        print("-" * 70)
        
        starting_value = self._get_float_input("Starting portfolio value ($): ", min_val=1)
        years = self._get_int_input("Time horizon (years): ", min_val=1, max_val=50)
        annual_withdrawal = self._get_float_input("Annual withdrawal ($, 0 for none): ", min_val=0)
        target_value = self._get_float_input("Target goal ($, 0 for none): ", min_val=0)
        
        if target_value > 0:
            required = (target_value / starting_value) ** (1/years) - 1
            print(f"  → Requires {required*100:.2f}% annual return")
        
        # Stocks/ETFs
        print("\n📈 STOCK/ETF ALLOCATION")
        print("-" * 70)
        print("Examples: VTI, VOO, QQQ, AAPL, MSFT")
        print("Type 'done' when finished\n")
        
        tickers = {}
        total_allocation = 0
        
        while True:
            ticker = input(f"Ticker (remaining {100-total_allocation:.1f}%, or 'done'): ").strip().upper()
            
            if ticker == 'DONE':
                if total_allocation == 0:
                    print("  ❌ Add at least one asset")
                    continue
                break
            
            if not ticker or len(ticker) > 10:
                print("  ❌ Invalid ticker")
                continue
            
            allocation = self._get_float_input(
                f"  Allocation for {ticker} (%): ",
                min_val=0.01,
                max_val=100-total_allocation
            )
            
            ticker_data = self.get_ticker_data(ticker)
            if ticker_data:
                tickers[ticker] = {
                    'allocation': allocation / 100,
                    'data': ticker_data
                }
                total_allocation += allocation
                
                if total_allocation >= 99.9:
                    print("  ✅ Portfolio fully allocated!")
                    break
            else:
                print(f"  ⚠️  Skipping {ticker}")
        
        # Bonds
        print("\n💰 BOND ALLOCATION")
        print("-" * 70)
        print("✨ TIP: Short-term bonds (1-3Y) get premium returns!")
        
        bonds = []
        while total_allocation < 99.9:
            add_bond = input(f"\nAdd bond? (remaining {100-total_allocation:.1f}%, yes/done): ").strip().lower()
            
            if add_bond in ['done', 'no', 'n']:
                break
            
            if add_bond not in ['yes', 'y']:
                continue
            
            allocation = self._get_float_input(
                f"  Bond allocation (%): ",
                min_val=0.01,
                max_val=100-total_allocation
            )
            
            maturity = self._get_int_input("  Maturity (years): ", min_val=1, max_val=30)
            base_return = self._get_float_input("  Base expected return (%): ", min_val=0, max_val=20) / 100
            
            adjusted_return, adjusted_volatility = self.calculate_bond_metrics(maturity, base_return)
            
            bonds.append({
                'allocation': allocation / 100,
                'return': adjusted_return,
                'base_return': base_return,
                'volatility': adjusted_volatility,
                'maturity': maturity
            })
            
            total_allocation += allocation
            print(f"  ✅ {maturity}Y Bond: {allocation}%, Return: {adjusted_return*100:.2f}%, Vol: {adjusted_volatility*100:.2f}%")
            
            if total_allocation >= 99.9:
                break
        
        cash_allocation = max(0, (100 - total_allocation) / 100) if total_allocation < 99.9 else 0
        if cash_allocation > 0.001:
            print(f"\n💵 Cash: {cash_allocation*100:.2f}% (0% return)")
        
        self.portfolio_config = {
            'starting_value': starting_value,
            'years': years,
            'annual_withdrawal': annual_withdrawal,
            'target_value': target_value,
            'tickers': tickers,
            'bonds': bonds,
            'cash_allocation': cash_allocation,
            'total_allocation': total_allocation
        }
        
        return self.portfolio_config
    
    def _get_float_input(self, prompt, min_val=None, max_val=None):
        """Validated float input"""
        while True:
            try:
                val = float(input(prompt).replace(',', '').replace('$', '').strip())
                if min_val is not None and val < min_val:
                    print(f"  ❌ Must be >= {min_val}")
                    continue
                if max_val is not None and val > max_val:
                    print(f"  ❌ Must be <= {max_val}")
                    continue
                return val
            except ValueError:
                print("  ❌ Invalid number")
    
    def _get_int_input(self, prompt, min_val=None, max_val=None):
        """Validated integer input"""
        while True:
            try:
                val = int(input(prompt).strip())
                if min_val is not None and val < min_val:
                    print(f"  ❌ Must be >= {min_val}")
                    continue
                if max_val is not None and val > max_val:
                    print(f"  ❌ Must be <= {max_val}")
                    continue
                return val
            except ValueError:
                print("  ❌ Invalid number")
    
    def run_simulation(self):
        """Run Monte Carlo simulation with GBM and Student's t"""
        
        config = self.portfolio_config
        
        print("\n" + "="*70)
        print(f"RUNNING {self.n_simulations:,} MONTE CARLO SIMULATIONS")
        print("✨ WITH SHORT-TERM BOND PREMIUM ✨")
        print("="*70)
        
        # Build asset lists
        assets = []
        weights = []
        returns = []
        volatilities = []
        
        tickers_data = {}
        for ticker, info in config['tickers'].items():
            assets.append(ticker)
            weights.append(info['allocation'])
            returns.append(info['data']['return'])
            volatilities.append(info['data']['volatility'])
            tickers_data[ticker] = info['data']
        
        for i, bond in enumerate(config['bonds']):
            bond_label = f"{bond['maturity']}Y Bond"
            if bond['maturity'] <= 3:
                bond_label += " ✨"
            assets.append(bond_label)
            weights.append(bond['allocation'])
            returns.append(bond['return'])
            volatilities.append(bond['volatility'])
        
        if config['cash_allocation'] > 0.001:
            assets.append('Cash')
            weights.append(config['cash_allocation'])
            returns.append(0.0)
            volatilities.append(0.0001)
        
        weights = np.array(weights)
        returns = np.array(returns)
        volatilities = np.array(volatilities)
        n_assets = len(assets)
        
        # Correlation matrix
        print("\n📊 Calculating correlations...")
        
        n_stocks = len(config['tickers'])
        if n_stocks > 1:
            stock_corr = self.calculate_correlation_matrix(tickers_data)
        else:
            stock_corr = np.array([[1.0]])
        
        corr_matrix = np.eye(n_assets)
        corr_matrix[:n_stocks, :n_stocks] = stock_corr
        
        # Bond correlations
        for i in range(n_stocks, n_stocks + len(config['bonds'])):
            bond_idx = i - n_stocks
            maturity = config['bonds'][bond_idx]['maturity']
            
            if maturity <= 3:
                stock_bond_corr = 0.05
            elif maturity <= 7:
                stock_bond_corr = -0.05
            else:
                stock_bond_corr = -0.15
            
            for j in range(n_stocks):
                corr_matrix[i, j] = corr_matrix[j, i] = stock_bond_corr
            
            for j in range(n_stocks, n_assets):
                if i != j and j < n_stocks + len(config['bonds']):
                    corr_matrix[i, j] = corr_matrix[j, i] = 0.50
        
        # Cholesky decomposition
        try:
            chol_matrix = np.linalg.cholesky(corr_matrix)
        except np.linalg.LinAlgError:
            print("  ⚠️  Using approximate correlation")
            corr_matrix = np.eye(n_assets) * 0.5 + 0.5 * np.ones((n_assets, n_assets))
            np.fill_diagonal(corr_matrix, 1.0)
            chol_matrix = np.linalg.cholesky(corr_matrix)
        
        # Portfolio summary
        print("\n📋 PORTFOLIO SUMMARY")
        print("-" * 70)
        portfolio_return = np.sum(returns * weights)
        
        cov_matrix = np.outer(volatilities, volatilities) * corr_matrix
        portfolio_vol = np.sqrt(weights @ cov_matrix @ weights)
        
        for asset, weight, ret, vol in zip(assets, weights, returns, volatilities):
            print(f"  {asset:20s} {weight*100:5.2f}%  |  Ret: {ret*100:6.2f}%  |  Vol: {vol*100:5.1f}%")
        
        print(f"\n  Portfolio Return:    {portfolio_return*100:6.2f}% ✨")
        print(f"  Portfolio Volatility: {portfolio_vol*100:5.2f}%")
        
        # Simulation
        trading_days = config['years'] * 252
        dt = 1/252
        
        daily_drift = returns * dt - 0.5 * (volatilities ** 2) * dt
        daily_vol = volatilities * np.sqrt(dt)
        
        portfolio_values = np.zeros((self.n_simulations, trading_days + 1))
        portfolio_values[:, 0] = config['starting_value']
        
        print(f"\n⏳ Simulating...")
        
        df_students_t = 5
        
        for day in range(1, trading_days + 1):
            z_normal = np.random.normal(0, 1, (self.n_simulations, n_assets))
            chi_sq = np.random.chisquare(df_students_t, self.n_simulations) / df_students_t
            z_student_t = z_normal / np.sqrt(chi_sq[:, np.newaxis])
            
            correlated_shocks = z_student_t @ chol_matrix.T
            asset_returns = daily_drift + daily_vol * correlated_shocks
            portfolio_return = np.sum(asset_returns * weights, axis=1)
            
            portfolio_values[:, day] = portfolio_values[:, day-1] * np.exp(portfolio_return)
            
            if day % 252 == 0 and config['annual_withdrawal'] > 0:
                portfolio_values[:, day] -= config['annual_withdrawal']
                portfolio_values[:, day] = np.maximum(portfolio_values[:, day], 0)
        
        self.portfolio_values = portfolio_values
        self.final_values = portfolio_values[:, -1]
        self.assets = assets
        self.weights = weights
        
        self._calculate_statistics()
        
        print("✅ Complete!\n")
        
        return self.results
    
    def _calculate_statistics(self):
        """Calculate comprehensive statistics"""
        
        config = self.portfolio_config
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
            
            mean_cagr = (mean_final / config['starting_value']) ** (1/config['years']) - 1
            median_cagr = (median_final / config['starting_value']) ** (1/config['years']) - 1
            
            if config['target_value'] > 0:
                prob_achieve_goal = np.mean(successful_finals >= config['target_value'])
                median_vs_goal = median_final / config['target_value']
            else:
                prob_achieve_goal = None
                median_vs_goal = None
        else:
            mean_final = median_final = std_final = 0
            percentiles = {k: 0 for k in ['p1','p5','p10','p25','p50','p75','p90','p95','p99']}
            mean_cagr = median_cagr = -1
            prob_achieve_goal = 0
            median_vs_goal = 0
        
        # Risk metrics
        max_drawdowns = []
        for i in range(self.n_simulations):
            cummax = np.maximum.accumulate(self.portfolio_values[i])
            drawdown = (self.portfolio_values[i] - cummax) / cummax
            max_drawdowns.append(np.min(drawdown))
        
        total_withdrawn = config['annual_withdrawal'] * config['years']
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
    
    def print_results(self):
        """Print comprehensive analysis"""
        
        config = self.portfolio_config
        r = self.results
        
        print("\n" + "="*70)
        print("RESULTS ✨ SHORT-TERM BOND PREMIUM")
        print("="*70)
        
        print("\n📋 CONFIGURATION")
        print(f"  Starting:       ${config['starting_value']:,.0f}")
        print(f"  Years:          {config['years']}")
        print(f"  Withdrawal:     ${config['annual_withdrawal']:,.0f}/year")
        if config['target_value'] > 0:
            print(f"  Target:         ${config['target_value']:,.0f}")
        
        short_term = sum(b['allocation'] for b in config['bonds'] if b['maturity'] <= 3)
        if short_term > 0:
            print(f"\n✨ SHORT-TERM BONDS: {short_term*100:.1f}%")
        
        print("\n🎯 GOAL ANALYSIS")
        if config['target_value'] > 0:
            print(f"  Target:         ${config['target_value']:,.0f}")
            print(f"  Probability:    {r['prob_achieve_goal']*100:.1f}%")
            print(f"  Median vs Goal: {r['median_vs_goal']*100:.0f}%")
            
            if r['prob_achieve_goal'] >= 0.80:
                print(f"  ✅ HIGH probability")
            elif r['prob_achieve_goal'] >= 0.60:
                print(f"  ✅ GOOD probability")
            elif r['prob_achieve_goal'] >= 0.40:
                print(f"  ⚠️  MODERATE")
            else:
                print(f"  ❌ LOW - adjust strategy")
        
        print("\n📊 SUCCESS METRICS")
        print(f"  Survival:       {r['success_rate']*100:.2f}%")
        print(f"  Preserve:       {r['prob_preserve']*100:.2f}%")
        print(f"  Double:         {r['prob_double']*100:.2f}%")
        print(f"  Triple:         {r['prob_triple']*100:.2f}%")
        
        print("\n💰 FINAL VALUES")
        print(f"  Mean:           ${r['mean_final']:,.0f}")
        print(f"  Median:         ${r['median_final']:,.0f}")
        
        print("\n📈 PERCENTILES")
        print(f"  99th (best):    ${r['p99']:,.0f}")
        print(f"  90th:           ${r['p90']:,.0f}")
        print(f"  75th:           ${r['p75']:,.0f}")
        print(f"  50th (median):  ${r['p50']:,.0f}")
        print(f"  25th:           ${r['p25']:,.0f}")
        print(f"  10th:           ${r['p10']:,.0f}")
        print(f"  1st (worst):    ${r['p1']:,.0f}")
        
        print("\n📊 RETURNS (CAGR)")
        print(f"  Mean:           {r['mean_cagr']*100:.2f}%")
        print(f"  Median:         {r['median_cagr']*100:.2f}%")
        
        print("\n⚠️  RISK")
        print(f"  Avg Drawdown:   {r['mean_max_drawdown']*100:.2f}%")
        print(f"  Med Drawdown:   {r['median_max_drawdown']*100:.2f}%")
        print(f"  Worst:          {r['worst_max_drawdown']*100:.2f}%")
        
        print("\n" + "="*70)
        print("ASSESSMENT")
        print("="*70)
        
        score = 0
        
        if r['success_rate'] >= 0.95:
            print("✅ Excellent survival (>95%)")
            score += 2
        elif r['success_rate'] >= 0.85:
            print("✅ Good survival (>85%)")
            score += 1
        elif r['success_rate'] >= 0.70:
            print("⚠️  Moderate survival")
        else:
            print("❌ Low survival")
            score -= 1
        
        if r['median_cagr'] >= 0.08 and r['median_cagr'] <= 0.15:
            print("✅ Realistic returns (8-15%)")
            score += 2
        elif r['median_cagr'] > 0.15:
            print("⚠️  High return expectations")
        else:
            print("⚠️  Low returns")
        
        if abs(r['median_max_drawdown']) < 0.25:
            print("✅ Manageable risk (<25%)")
            score += 1
        elif abs(r['median_max_drawdown']) < 0.40:
            print("⚠️  Moderate risk (25-40%)")
        else:
            print("❌ High risk (>40%)")
            score -= 1
        
        if short_term >= 0.10:
            print(f"✨ Short-term bonds: {short_term*100:.1f}%")
            score += 1
        
        print("\n" + "-" * 70)
        if score >= 4:
            print("🌟 EXCELLENT - Well-balanced")
        elif score >= 2:
            print("✅ GOOD - Reasonable")
        elif score >= 0:
            print("⚠️  MODERATE - Review allocation")
        else:
            print("❌ RISKY - Consider adjustments")
        
        print("="*70 + "\n")
    
    def plot_results(self):
        """Create visualizations (Windows compatible)"""
        
        config = self.portfolio_config
        r = self.results
        
        # Configure matplotlib for Windows
        plt.style.use('default')
        
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 3, hspace=0.4, wspace=0.4)
        
        time_years = np.arange(self.portfolio_values.shape[1]) / 252
        
        # 1. Fan chart
        ax1 = fig.add_subplot(gs[0, :2])
        
        percentiles_plot = [1, 5, 10, 25, 50, 75, 90, 95, 99]
        bands = np.percentile(self.portfolio_values, percentiles_plot, axis=0)
        
        colors = plt.cm.RdYlGn(np.linspace(0.1, 0.9, len(percentiles_plot)))
        
        for i in range(len(percentiles_plot)//2):
            lower = bands[i]
            upper = bands[-(i+1)]
            ax1.fill_between(time_years, lower, upper, alpha=0.15, color=colors[i])
        
        ax1.plot(time_years, bands[len(percentiles_plot)//2], 'b-', 
                linewidth=3, label='Median', alpha=0.8)
        
        if config['target_value'] > 0:
            ax1.axhline(config['target_value'], color='green', linestyle='--', 
                       linewidth=2, label=f'Goal: ${config["target_value"]/1000:.0f}K', alpha=0.7)
        
        ax1.set_xlabel('Years', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Portfolio Value ($)', fontsize=11, fontweight='bold')
        ax1.set_title(f'Monte Carlo Fan Chart (n={self.n_simulations:,})', 
                     fontsize=13, fontweight='bold')
        ax1.legend(loc='upper left', fontsize=9)
        ax1.grid(True, alpha=0.3)
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
        
        # 2. Final value distribution
        ax2 = fig.add_subplot(gs[0, 2])
        successful = self.final_values[self.final_values > 0]
        
        ax2.hist(successful, bins=50, edgecolor='black', alpha=0.7, 
                color='skyblue', linewidth=0.5)
        ax2.axvline(np.mean(successful), color='red', linestyle='--', 
                   linewidth=2, label='Mean', alpha=0.8)
        ax2.axvline(np.median(successful), color='darkgreen', linestyle='--', 
                   linewidth=2, label='Median', alpha=0.8)
        
        if config['target_value'] > 0:
            ax2.axvline(config['target_value'], color='orange', linestyle='--', 
                       linewidth=2, label='Goal', alpha=0.8)
        
        ax2.set_xlabel('Final Value ($)', fontsize=10, fontweight='bold')
        ax2.set_ylabel('Frequency', fontsize=10, fontweight='bold')
        ax2.set_title('Final Value Distribution', fontsize=11, fontweight='bold')
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3, axis='y')
        ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
        
        # 3. Percentiles
        ax3 = fig.add_subplot(gs[1, 0])
        percentile_labels = ['1st', '5th', '10th', '25th', '50th', '75th', '90th', '95th', '99th']
        percentile_values = [r['p1'], r['p5'], r['p10'], r['p25'], r['p50'], 
                            r['p75'], r['p90'], r['p95'], r['p99']]
        
        colors_bar = plt.cm.RdYlGn(np.linspace(0.2, 0.95, len(percentile_labels)))
        
        bars = ax3.barh(percentile_labels, percentile_values, color=colors_bar, 
                       edgecolor='black', linewidth=1)
        
        if config['target_value'] > 0:
            ax3.axvline(config['target_value'], color='orange', linestyle='--', 
                       linewidth=2, label='Goal', alpha=0.8)
            ax3.legend(fontsize=8)
        
        ax3.set_xlabel('Final Value ($)', fontsize=10, fontweight='bold')
        ax3.set_title('Percentiles', fontsize=11, fontweight='bold')
        ax3.grid(True, alpha=0.3, axis='x')
        ax3.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
        
        # 4. Success probabilities
        ax4 = fig.add_subplot(gs[1, 1])
        
        metrics = {
            'Survive': r['success_rate'] * 100,
            'Preserve': r['prob_preserve'] * 100,
            'Double': r['prob_double'] * 100,
            'Triple': r['prob_triple'] * 100,
        }
        
        if config['target_value'] > 0:
            metrics['Goal'] = r['prob_achieve_goal'] * 100
        
        colors_prob = ['#1a9850' if v >= 70 else '#fee08b' if v >= 40 else '#d73027' 
                      for v in metrics.values()]
        
        bars = ax4.bar(metrics.keys(), metrics.values(), color=colors_prob, 
                      edgecolor='black', alpha=0.8, linewidth=1)
        
        ax4.set_ylabel('Probability (%)', fontsize=10, fontweight='bold')
        ax4.set_title('Success Metrics', fontsize=11, fontweight='bold')
        ax4.set_ylim(0, 105)
        ax4.grid(True, alpha=0.3, axis='y')
        ax4.axhline(50, color='gray', linestyle=':', alpha=0.5)
        
        for bar, val in zip(bars, metrics.values()):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 2,
                    f'{val:.1f}%', ha='center', va='bottom', 
                    fontsize=9, fontweight='bold')
        
        # 5. Return distribution
        ax5 = fig.add_subplot(gs[1, 2])
        returns_cagr = ((successful / config['starting_value']) ** 
                       (1/config['years']) - 1) * 100
        
        ax5.hist(returns_cagr, bins=50, edgecolor='black', alpha=0.7, 
                color='lightcoral', linewidth=0.5)
        ax5.axvline(np.mean(returns_cagr), color='darkred', linestyle='--', 
                   linewidth=2, label='Mean', alpha=0.8)
        ax5.axvline(np.median(returns_cagr), color='darkgreen', linestyle='--', 
                   linewidth=2, label='Median', alpha=0.8)
        
        ax5.set_xlabel('CAGR (%)', fontsize=10, fontweight='bold')
        ax5.set_ylabel('Frequency', fontsize=10, fontweight='bold')
        ax5.set_title('Return Distribution', fontsize=11, fontweight='bold')
        ax5.legend(fontsize=8)
        ax5.grid(True, alpha=0.3, axis='y')
        
        # 6. Drawdown distribution
        ax6 = fig.add_subplot(gs[2, 0])
        drawdowns = []
        for i in range(self.n_simulations):
            cummax = np.maximum.accumulate(self.portfolio_values[i])
            dd = (self.portfolio_values[i] - cummax) / cummax
            drawdowns.append(np.min(dd) * 100)
        
        ax6.hist(drawdowns, bins=50, edgecolor='black', alpha=0.7, 
                color='orange', linewidth=0.5)
        ax6.axvline(np.mean(drawdowns), color='red', linestyle='--', 
                   linewidth=2, label='Mean', alpha=0.8)
        ax6.axvline(np.median(drawdowns), color='darkred', linestyle='--', 
                   linewidth=2, label='Median', alpha=0.8)
        
        ax6.set_xlabel('Max Drawdown (%)', fontsize=10, fontweight='bold')
        ax6.set_ylabel('Frequency', fontsize=10, fontweight='bold')
        ax6.set_title('Drawdown Distribution', fontsize=11, fontweight='bold')
        ax6.legend(fontsize=8)
        ax6.grid(True, alpha=0.3, axis='y')
        
        # 7. Asset allocation
        ax7 = fig.add_subplot(gs[2, 1])
        
        colors_pie = plt.cm.Set3(np.linspace(0, 1, len(self.assets)))
        wedges, texts, autotexts = ax7.pie(self.weights, labels=self.assets, 
                                           autopct='%1.1f%%', colors=colors_pie, 
                                           startangle=90,
                                           textprops={'fontsize': 8, 'fontweight': 'bold'})
        
        ax7.set_title('Asset Allocation', fontsize=11, fontweight='bold')
        
        # 8. Goal achievement or value progression
        ax8 = fig.add_subplot(gs[2, 2])
        
        if config['target_value'] > 0:
            goal_ratios = successful / config['target_value']
            
            ax8.hist(goal_ratios, bins=50, edgecolor='black', alpha=0.7, 
                    color='mediumseagreen', linewidth=0.5)
            ax8.axvline(1.0, color='red', linestyle='--', linewidth=3, 
                       label='Goal', alpha=0.9)
            ax8.axvline(np.median(goal_ratios), color='darkgreen', linestyle='--', 
                       linewidth=2, label='Median', alpha=0.8)
            
            ax8.set_xlabel('Value / Goal', fontsize=10, fontweight='bold')
            ax8.set_ylabel('Frequency', fontsize=10, fontweight='bold')
            ax8.set_title('Goal Achievement', fontsize=11, fontweight='bold')
            ax8.legend(fontsize=8)
            ax8.grid(True, alpha=0.3, axis='y')
        else:
            p10 = np.percentile(self.portfolio_values, 10, axis=0)
            p50 = np.percentile(self.portfolio_values, 50, axis=0)
            p90 = np.percentile(self.portfolio_values, 90, axis=0)
            
            ax8.plot(time_years, p10, 'r-', linewidth=2, label='10th', alpha=0.7)
            ax8.plot(time_years, p50, 'g-', linewidth=2.5, label='Median', alpha=0.8)
            ax8.plot(time_years, p90, 'b-', linewidth=2, label='90th', alpha=0.7)
            
            ax8.set_xlabel('Years', fontsize=10, fontweight='bold')
            ax8.set_ylabel('Value ($)', fontsize=10, fontweight='bold')
            ax8.set_title('Value Progression', fontsize=11, fontweight='bold')
            ax8.legend(fontsize=8)
            ax8.grid(True, alpha=0.3)
            ax8.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
        
        plt.suptitle(f'Portfolio Analysis - {config["years"]} Years - ✨ Short-Term Bond Premium', 
                    fontsize=14, fontweight='bold', y=0.995)
        
        plt.tight_layout()
        plt.show()
    
    def export_results(self, filename='portfolio_results.csv'):
        """Export results to CSV"""
        
        # Detailed results
        df = pd.DataFrame({
            'simulation': range(self.n_simulations),
            'final_value': self.final_values,
            'return_pct': ((self.final_values / self.portfolio_config['starting_value']) - 1) * 100,
            'cagr_pct': ((self.final_values / self.portfolio_config['starting_value']) ** 
                        (1/self.portfolio_config['years']) - 1) * 100,
            'achieved_goal': self.final_values >= self.portfolio_config['target_value'] 
                           if self.portfolio_config['target_value'] > 0 else None,
        })
        
        df.to_csv(filename, index=False)
        print(f"✅ Results: {filename}")
        
        # Summary
        summary_file = filename.replace('.csv', '_summary.txt')
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write("PORTFOLIO MONTE CARLO SIMULATION\n")
            f.write("✨ SHORT-TERM BOND PREMIUM ✨\n")
            f.write("="*70 + "\n\n")
            
            for key, value in self.results.items():
                if value is not None:
                    if isinstance(value, float):
                        if 'prob' in key or 'rate' in key:
                            f.write(f"{key:30s}: {value*100:8.2f}%\n")
                        elif 'cagr' in key:
                            f.write(f"{key:30s}: {value*100:8.2f}%\n")
                        elif key.startswith('p') and len(key) <= 3:
                            f.write(f"{key:30s}: ${value:,.0f}\n")
                        else:
                            f.write(f"{key:30s}: {value:.4f}\n")
                    else:
                        f.write(f"{key:30s}: {value}\n")
        
        print(f"✅ Summary: {summary_file}")


def main():
    """Main execution - Windows optimized"""
    
    # Clear console (Windows)
    os.system('cls' if os.name == 'nt' else 'clear')
    
    # Check environment
    if not check_windows_setup():
        return
    
    print("\n" + "="*70)
    print("PROFESSIONAL PORTFOLIO SIMULATOR")
    print("="*70)
    print("\n🎯 Features:")
    print("  • Geometric Brownian Motion")
    print("  • Fat-tailed distributions")
    print("  • Mean reversion adjustments")
    print("  • Historical correlations")
    print("  • Goal-based analysis")
    print("\n✨ SHORT-TERM BOND PREMIUM:")
    print("  • 1-3Y bonds: +0.5-1.0% return")
    print("  • Lower volatility")
    print("  • Better risk-adjusted returns")
    print("\n⚠️  Past performance ≠ Future results")
    print("="*70)
    
    # Create simulator
    simulator = ProfessionalPortfolioMonteCarlo()
    
    # Get inputs
    try:
        config = simulator.get_user_inputs()
    except KeyboardInterrupt:
        print("\n\n❌ Cancelled by user")
        return
    
    # Confirm
    print("\n" + "="*70)
    print("Ready to simulate!")
    input("Press Enter to begin...")
    
    # Run
    try:
        results = simulator.run_simulation()
        simulator.print_results()
    except KeyboardInterrupt:
        print("\n\n❌ Simulation cancelled")
        return
    except Exception as e:
        print(f"\n\n❌ Error during simulation: {e}")
        return
    
    # Visualizations
    print("\n" + "-"*70)
    show_plots = input("Show charts? (yes/no): ").strip().lower()
    if show_plots in ['yes', 'y']:
        try:
            simulator.plot_results()
        except Exception as e:
            print(f"⚠️  Chart error: {e}")
    
    # Export
    print("\n" + "-"*70)
    export = input("Export to CSV? (yes/no): ").strip().lower()
    if export in ['yes', 'y']:
        filename = input("Filename (Enter=default): ").strip()
        if not filename:
            filename = "portfolio_results.csv"
        elif not filename.endswith('.csv'):
            filename += '.csv'
        
        try:
            simulator.export_results(filename)
        except Exception as e:
            print(f"⚠️  Export error: {e}")
    
    print("\n" + "="*70)
    print("✅ COMPLETE!")
    print("="*70)
    print("\nThank you for using the simulator.")
    print("\nPress Enter to exit...")
    input()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n\n❌ FATAL ERROR: {e}")
        print("\nPress Enter to exit...")
        input()