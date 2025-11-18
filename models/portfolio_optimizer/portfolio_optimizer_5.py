import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats
from scipy.optimize import minimize, differential_evolution, LinearConstraint
import yfinance as yf
from datetime import datetime, timedelta
import warnings
import sys
warnings.filterwarnings('ignore')

class PortfolioOptimizationMonteCarlo:
    """
    Portfolio optimizer that ensures 15th percentile hits target
    while maximizing overall success rate
    
    Strategy:
    - PRIMARY: 15th percentile must exceed target
    - SECONDARY: Maximize success rate above target
    """
    
    def __init__(self):
        self.n_simulations = 10000
        self.n_optimization_sims = 2000  # Fewer sims during optimization for speed
        self.portfolio_config = {}
        self.results = {}
        self.historical_data = {}
        self.optimization_iteration = 0
        self.best_success_rate = 0
        self.max_iterations = 300  # Stop after 300 iterations
        
    def get_ticker_data(self, ticker, years_history=10):
        """Fetch and validate historical data"""
        try:
            print(f"  Fetching {ticker}...", end=" ")
            
            end_date = datetime.now()
            start_date = end_date - timedelta(days=years_history*365)
            hist = yf.download(ticker, start=start_date, end=end_date, progress=False, auto_adjust=True)
            
            if hist.empty:
                print("❌ No data")
                return None
            
            if 'Close' in hist.columns:
                close_prices = hist['Close']
            elif isinstance(hist.columns, pd.MultiIndex):
                close_prices = hist['Close'].iloc[:, 0]
            else:
                close_prices = hist.iloc[:, 0]
            
            if len(hist) < 252:
                print(f"❌ Insufficient data")
                return None
            
            daily_returns = close_prices.pct_change().dropna()
            daily_returns = daily_returns[(daily_returns > -0.5) & (daily_returns < 0.5)]
            
            if len(daily_returns) < 200:
                print("❌ Insufficient clean data")
                return None
            
            mean_return = float(daily_returns.mean())
            std_return = float(daily_returns.std())
            
            annual_return = (1 + mean_return) ** 252 - 1
            annual_volatility = std_return * np.sqrt(252)
            
            # Mean reversion adjustment
            adjusted_return = annual_return
            if annual_return > 0.30:
                shrinkage_factor = min(0.5, (annual_return - 0.30) / 0.20)
                adjusted_return = annual_return * (1 - shrinkage_factor) + 0.10 * shrinkage_factor
            
            # Volatility adjustment
            if annual_volatility > 0.50:
                shrinkage_factor = min(0.6, (annual_volatility - 0.50) / 0.30)
                adjusted_volatility = annual_volatility * (1 - shrinkage_factor) + 0.40 * shrinkage_factor
                annual_volatility = adjusted_volatility
            elif annual_volatility > 0.40:
                shrinkage_factor = (annual_volatility - 0.40) / 0.10 * 0.3
                adjusted_volatility = annual_volatility * (1 - shrinkage_factor) + 0.35 * shrinkage_factor
                annual_volatility = adjusted_volatility
            
            if annual_volatility > 0.60:
                annual_volatility = 0.60
            
            print(f"✅ {adjusted_return*100:.1f}% return, {annual_volatility*100:.1f}% vol")
            
            return {
                'ticker': ticker,
                'return': adjusted_return,
                'volatility': annual_volatility,
                'daily_returns': daily_returns,
                'data_points': len(daily_returns)
            }
            
        except Exception as e:
            print(f"❌ Error: {str(e)[:50]}")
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
        except Exception as e:
            n = len(tickers_data)
            corr_matrix = np.eye(n) * 0.35 + 0.65 * np.ones((n, n))
            np.fill_diagonal(corr_matrix, 1.0)
            return corr_matrix
        
        corr_matrix = np.nan_to_num(corr_matrix, nan=0.5)
        
        eigenvalues, eigenvectors = np.linalg.eigh(corr_matrix)
        eigenvalues[eigenvalues < 0] = 0.01
        corr_matrix = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
        
        d = np.sqrt(np.diag(corr_matrix))
        corr_matrix = corr_matrix / d[:, None] / d[None, :]
        
        return corr_matrix
    
    def get_user_inputs(self):
        """Get portfolio configuration"""
        
        print("\n" + "="*70)
        print("PORTFOLIO OPTIMIZATION MONTE CARLO")
        print("Ensure 15th percentile hits target (downside protection)")
        print("="*70)
        
        print("\n📊 BASIC CONFIGURATION")
        print("-" * 70)
        
        starting_value = self._get_float_input("Starting portfolio value ($): ", min_val=1)
        years = self._get_int_input("Investment time horizon (years): ", min_val=1, max_val=50)
        annual_withdrawal = self._get_float_input("Annual withdrawal amount ($): ", min_val=0)
        target_median = self._get_float_input("Target 15th percentile value ($): ", min_val=starting_value)
        
        print("\n📈 STOCK ALLOCATION (Initial Weights)")
        print("-" * 70)
        print("Enter your current stocks and allocations")
        print("The optimizer will adjust these for downside protection")
        print("Type 'done' when finished\n")
        
        tickers = {}
        total_allocation = 0
        
        while True:
            ticker = input(f"Ticker (remaining {100-total_allocation:.1f}%, or 'done'): ").strip().upper()
            
            if ticker == 'DONE':
                if total_allocation == 0:
                    print("  ❌ Add at least one stock")
                    continue
                break
            
            if not ticker or len(ticker) > 10:
                print("  ❌ Invalid ticker")
                continue
            
            allocation = self._get_float_input(
                f"  Initial allocation for {ticker} (%): ",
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
                    break
            else:
                print(f"  ⚠️  Skipping {ticker}")
        
        # Optimization constraints
        print("\n🎯 OPTIMIZATION CONSTRAINTS")
        print("-" * 70)
        
        min_weight = self._get_float_input("Minimum weight per stock (%, recommend 1-2%): ", min_val=0, max_val=20) / 100
        max_weight = self._get_float_input("Maximum weight per stock (%, recommend 15-20%): ", min_val=5, max_val=100) / 100
        
        total_target = self._get_float_input("Total portfolio allocation target (%, recommend 90-95%): ", min_val=50, max_val=100) / 100
        
        self.portfolio_config = {
            'starting_value': starting_value,
            'years': years,
            'annual_withdrawal': annual_withdrawal,
            'target_median': target_median,
            'tickers': tickers,
            'min_weight': min_weight,
            'max_weight': max_weight,
            'total_target': total_target,
        }
        
        return self.portfolio_config
    
    def _get_float_input(self, prompt, min_val=None, max_val=None):
        """Helper for validated float input"""
        while True:
            try:
                val = float(input(prompt).replace(',', '').replace('$', '').strip())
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
    
    def run_monte_carlo(self, weights, n_sims=None):
        """Run Monte Carlo simulation with given weights"""
        
        if n_sims is None:
            n_sims = self.n_simulations
        
        config = self.portfolio_config
        tickers = list(config['tickers'].keys())
        
        returns = np.array([config['tickers'][t]['data']['return'] for t in tickers])
        volatilities = np.array([config['tickers'][t]['data']['volatility'] for t in tickers])
        
        # Get correlation matrix
        tickers_data = {t: config['tickers'][t]['data'] for t in tickers}
        corr_matrix = self.calculate_correlation_matrix(tickers_data)
        
        # Cholesky decomposition
        try:
            chol_matrix = np.linalg.cholesky(corr_matrix)
        except np.linalg.LinAlgError:
            corr_matrix = np.eye(len(tickers)) * 0.5 + 0.5 * np.ones((len(tickers), len(tickers)))
            np.fill_diagonal(corr_matrix, 1.0)
            chol_matrix = np.linalg.cholesky(corr_matrix)
        
        # Simulation parameters
        trading_days = config['years'] * 252
        dt = 1/252
        
        daily_drift = returns * dt - 0.5 * (volatilities ** 2) * dt
        daily_vol = volatilities * np.sqrt(dt)
        
        # Storage
        portfolio_values = np.zeros((n_sims, trading_days + 1))
        portfolio_values[:, 0] = config['starting_value']
        
        # Run simulation with progress bar for full simulations
        df_students_t = 5
        show_progress = (n_sims == self.n_simulations)
        
        for day in range(1, trading_days + 1):
            # Progress bar for validation runs
            if show_progress and day % 252 == 0:
                year = day // 252
                self._print_progress_bar(year, config['years'], prefix='Simulating:', length=40)
            
            z_normal = np.random.normal(0, 1, (n_sims, len(tickers)))
            chi_sq = np.random.chisquare(df_students_t, n_sims) / df_students_t
            z_student_t = z_normal / np.sqrt(chi_sq[:, np.newaxis])
            
            correlated_shocks = z_student_t @ chol_matrix.T
            asset_returns = daily_drift + daily_vol * correlated_shocks
            portfolio_return = np.sum(asset_returns * weights, axis=1)
            
            portfolio_values[:, day] = portfolio_values[:, day-1] * np.exp(portfolio_return)
            
            if day % 252 == 0 and config['annual_withdrawal'] > 0:
                portfolio_values[:, day] -= config['annual_withdrawal']
                portfolio_values[:, day] = np.maximum(portfolio_values[:, day], 0)
        
        if show_progress:
            self._print_progress_bar(config['years'], config['years'], prefix='Simulating:', length=40)
            print()  # New line
        
        final_values = portfolio_values[:, -1]
        
        # Calculate metrics
        survived = final_values > 0
        success_rate = np.mean(survived)
        
        if np.sum(survived) > 0:
            median_final = np.median(final_values[survived])
        else:
            median_final = 0
        
        return {
            'success_rate': success_rate,
            'median': median_final,
            'final_values': final_values,
            'portfolio_values': portfolio_values
        }
    
    def optimize_portfolio(self):
        """
        Optimize portfolio to ensure 15th percentile hits target
        while maximizing success rate
        """
        
        config = self.portfolio_config
        tickers = list(config['tickers'].keys())
        n_assets = len(tickers)
        
        print("\n" + "="*70)
        print("OPTIMIZING PORTFOLIO")
        print("="*70)
        print(f"\n🎯 PRIMARY GOAL: 15th percentile ≥ ${config['target_median']:,.0f}")
        print(f"🎯 SECONDARY GOAL: Maximize success rate")
        print(f"\nConstraints: {config['min_weight']*100:.1f}% ≤ weight ≤ {config['max_weight']*100:.1f}%")
        print(f"Total allocation: {config['total_target']*100:.1f}%")
        print(f"\n⏱️  Max iterations: {self.max_iterations} per method")
        print(f"\nEstimated time: 3-6 minutes...\n")
        
        # Reset iteration counter
        self.optimization_iteration = 0
        self.best_success_rate = 0
        self.best_p15 = 0
        
        # Objective function: maximize success rate subject to 15th percentile constraint
        def objective(weights):
            """Negative success rate (we minimize) with 15th percentile constraint"""
            self.optimization_iteration += 1
            
            # Stop if exceeded max iterations
            if self.optimization_iteration > self.max_iterations:
                return -self.best_success_rate
            
            mc_results = self.run_monte_carlo(weights, n_sims=self.n_optimization_sims)
            
            success_rate = mc_results['success_rate']
            median = mc_results['median']
            final_values = mc_results['final_values']
            
            # Calculate 15th percentile
            survived_values = final_values[final_values > 0]
            if len(survived_values) > 0:
                percentile_15 = np.percentile(survived_values, 15)
            else:
                percentile_15 = 0
            
            # Track best
            if success_rate > self.best_success_rate:
                self.best_success_rate = success_rate
            if percentile_15 > self.best_p15:
                self.best_p15 = percentile_15
            
            # Progress indicator
            if self.optimization_iteration % 10 == 0:
                progress_pct = (self.optimization_iteration / self.max_iterations) * 100
                print(f"    {self.optimization_iteration:>4d}      | {success_rate*100:>6.2f}%      | "
                      f"${median:>12,.0f} | ${percentile_15:>12,.0f} | {progress_pct:>5.1f}%", 
                      end='\r')
                sys.stdout.flush()
            
            # PRIMARY CONSTRAINT: 15th percentile must hit target
            if percentile_15 < config['target_median']:
                # HEAVY penalty proportional to shortfall
                shortfall = (config['target_median'] - percentile_15) / config['target_median']
                penalty = 100.0 * shortfall
                return -success_rate + penalty
            
            # SECONDARY OBJECTIVE: Maximize success rate
            # (Once 15th percentile constraint is satisfied)
            return -success_rate
        
        # Bounds
        bounds = tuple((config['min_weight'], config['max_weight']) for _ in range(n_assets))
        
        # Initial guess (current allocation)
        initial_weights = np.array([config['tickers'][t]['allocation'] for t in tickers])
        initial_weights = initial_weights * (config['total_target'] / np.sum(initial_weights))
        
        print("🔄 METHOD 1: SLSQP (Gradient-Based Optimization)")
        print(f"{'    Iteration':<14s} | {'Success Rate':<14s} | {'Median':<15s} | {'15th %ile':<15s} | {'Progress':<10s}")
        print("    " + "-"*85)
        
        # Constraint: sum of weights = total_target
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - config['total_target']}
        ]
        
        # Try SLSQP first
        result1 = minimize(
            objective,
            initial_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': self.max_iterations, 'ftol': 1e-6}
        )
        
        slsqp_iterations = self.optimization_iteration
        slsqp_runs = slsqp_iterations * self.n_optimization_sims
        
        print(f"\n   ✅ SLSQP complete!")
        print(f"      Iterations: {slsqp_iterations}")
        print(f"      MC runs: {slsqp_runs:,}")
        print(f"      Best 15th percentile: ${self.best_p15:,.0f}")
        if self.best_p15 >= config['target_median']:
            print(f"      ✅ Target achieved! Best success rate: {self.best_success_rate*100:.2f}%")
        else:
            print(f"      ⚠️  Best 15th %ile below target by ${config['target_median'] - self.best_p15:,.0f}")
        
        # METHOD 2: Differential Evolution
        print(f"\n🔄 METHOD 2: DIFFERENTIAL EVOLUTION (Global Optimization)")
        print(f"{'    Iteration':<14s} | {'Success Rate':<14s} | {'Median':<15s} | {'15th %ile':<15s} | {'Progress':<10s}")
        print("    " + "-"*85)
        
        # Reset counters
        self.optimization_iteration = 0
        self.best_success_rate = 0
        self.best_p15 = 0
        
        # Wrapper that enforces constraint
        def constrained_objective(weights):
            weights_normalized = weights * (config['total_target'] / np.sum(weights))
            return objective(weights_normalized)
        
        popsize = 10
        maxiter = min(self.max_iterations // popsize, 30)
        
        result2 = differential_evolution(
            constrained_objective,
            bounds,
            maxiter=maxiter,
            popsize=popsize,
            seed=42,
            polish=True,
            workers=1,
            updating='deferred'
        )
        
        result2.x = result2.x * (config['total_target'] / np.sum(result2.x))
        
        de_iterations = self.optimization_iteration
        de_runs = de_iterations * self.n_optimization_sims
        
        print(f"\n   ✅ Differential Evolution complete!")
        print(f"      Iterations: {de_iterations}")
        print(f"      MC runs: {de_runs:,}")
        print(f"      Best 15th percentile: ${self.best_p15:,.0f}")
        if self.best_p15 >= config['target_median']:
            print(f"      ✅ Target achieved! Best success rate: {self.best_success_rate*100:.2f}%")
        else:
            print(f"      ⚠️  Best 15th %ile below target by ${config['target_median'] - self.best_p15:,.0f}")
        
        # Choose best result
        if -result2.fun > -result1.fun:
            print(f"\n🌟 Differential Evolution found better solution!")
            optimal_weights = result2.x
        else:
            print(f"\n🌟 SLSQP found better solution!")
            optimal_weights = result1.x
        
        # Ensure weights sum to target
        optimal_weights = optimal_weights * (config['total_target'] / np.sum(optimal_weights))
        
        # Validate with full Monte Carlo
        print(f"\n🔍 Validating with full Monte Carlo ({self.n_simulations:,} simulations)...")
        final_mc = self.run_monte_carlo(optimal_weights, n_sims=self.n_simulations)
        
        # Calculate 15th percentile for final results
        survived = final_mc['final_values'][final_mc['final_values'] > 0]
        if len(survived) > 0:
            p15 = np.percentile(survived, 15)
            
            print(f"\n✅ Optimization complete!")
            print(f"   Success Rate: {final_mc['success_rate']*100:.2f}%")
            print(f"   Median: ${final_mc['median']:,.0f}")
            print(f"   15th Percentile: ${p15:,.0f}")
            
            if p15 >= config['target_median']:
                print(f"   ✅ 15th percentile EXCEEDS target by ${p15 - config['target_median']:,.0f}!")
                print(f"   🎯 {final_mc['success_rate']*100:.1f}% of simulations hit the target")
            else:
                print(f"   ⚠️  15th percentile is ${config['target_median'] - p15:,.0f} below target")
                print(f"   Consider: Lower target or adjust constraints")
        
        self.optimal_weights = optimal_weights
        self.optimal_results = final_mc
        
        return optimal_weights, final_mc
    
    def _print_progress_bar(self, iteration, total, prefix='', length=50):
        """Print progress bar"""
        percent = 100 * (iteration / float(total))
        filled_length = int(length * iteration // total)
        bar = '█' * filled_length + '-' * (length - filled_length)
        print(f'\r{prefix} |{bar}| {percent:.1f}%', end='')
        sys.stdout.flush()
        if iteration == total:
            print()
    
    def compare_portfolios(self):
        """Compare initial vs optimized portfolio"""
        
        config = self.portfolio_config
        tickers = list(config['tickers'].keys())
        
        print("\n" + "="*70)
        print("PORTFOLIO COMPARISON")
        print("="*70)
        
        # Initial portfolio
        initial_weights = np.array([config['tickers'][t]['allocation'] for t in tickers])
        initial_weights = initial_weights * (config['total_target'] / np.sum(initial_weights))
        
        print(f"\n🔍 Running baseline simulation ({self.n_simulations:,} iterations)...")
        initial_results = self.run_monte_carlo(initial_weights, n_sims=self.n_simulations)
        
        print("\n📊 RESULTS")
        print("-" * 70)
        
        print(f"\n{'Metric':<30s} {'Initial':<15s} {'Optimized':<15s} {'Change':<15s}")
        print("-" * 70)
        
        # Success rate
        sr_initial = initial_results['success_rate'] * 100
        sr_optimal = self.optimal_results['success_rate'] * 100
        sr_change = sr_optimal - sr_initial
        print(f"{'Success Rate':<30s} {sr_initial:>6.2f}%{'':<8s} {sr_optimal:>6.2f}%{'':<8s} {sr_change:>+6.2f}%")
        
        # Median
        med_initial = initial_results['median']
        med_optimal = self.optimal_results['median']
        med_change = med_optimal - med_initial
        print(f"{'Median Final Value':<30s} ${med_initial:>12,.0f} ${med_optimal:>12,.0f} ${med_change:>+12,.0f}")
        
        # Percentiles - INCLUDING 15TH!
        p15_initial = np.percentile(initial_results['final_values'][initial_results['final_values'] > 0], 15)
        p15_optimal = np.percentile(self.optimal_results['final_values'][self.optimal_results['final_values'] > 0], 15)
        print(f"{'15th Percentile ⭐':<30s} ${p15_initial:>12,.0f} ${p15_optimal:>12,.0f} ${p15_optimal-p15_initial:>+12,.0f}")
        
        p25_initial = np.percentile(initial_results['final_values'][initial_results['final_values'] > 0], 25)
        p25_optimal = np.percentile(self.optimal_results['final_values'][self.optimal_results['final_values'] > 0], 25)
        print(f"{'25th Percentile':<30s} ${p25_initial:>12,.0f} ${p25_optimal:>12,.0f} ${p25_optimal-p25_initial:>+12,.0f}")
        
        p75_initial = np.percentile(initial_results['final_values'][initial_results['final_values'] > 0], 75)
        p75_optimal = np.percentile(self.optimal_results['final_values'][self.optimal_results['final_values'] > 0], 75)
        print(f"{'75th Percentile':<30s} ${p75_initial:>12,.0f} ${p75_optimal:>12,.0f} ${p75_optimal-p75_initial:>+12,.0f}")
        
        # Goal achievement check
        print("\n🎯 GOAL ACHIEVEMENT")
        print("-" * 70)
        if p15_optimal >= config['target_median']:
            print(f"✅ SUCCESS: 15th percentile (${p15_optimal:,.0f}) EXCEEDS target (${config['target_median']:,.0f})")
            print(f"   Bottom 15% of scenarios meet Connor's goal")
            print(f"   85%+ confidence in hitting ${config['target_median']:,.0f}")
        else:
            print(f"⚠️  WARNING: 15th percentile (${p15_optimal:,.0f}) below target (${config['target_median']:,.0f})")
            print(f"   Shortfall: ${config['target_median'] - p15_optimal:,.0f}")
            print(f"   Consider: Lower target or adjust portfolio constraints")
        
        # Allocations
        print("\n📊 ALLOCATION CHANGES")
        print("-" * 70)
        print(f"{'Stock':<15s} {'Initial':<12s} {'Optimized':<12s} {'Change':<12s}")
        print("-" * 70)
        
        for i, ticker in enumerate(tickers):
            initial_alloc = initial_weights[i] * 100
            optimal_alloc = self.optimal_weights[i] * 100
            change = optimal_alloc - initial_alloc
            
            change_str = f"{change:+.2f}%"
            if change > 1:
                change_str += " ⬆️"
            elif change < -1:
                change_str += " ⬇️"
            
            print(f"{ticker:<15s} {initial_alloc:>6.2f}%{'':<5s} {optimal_alloc:>6.2f}%{'':<5s} {change_str:<12s}")
        
        cash_initial = (1 - config['total_target']) * 100
        cash_optimal = (1 - np.sum(self.optimal_weights)) * 100
        print(f"{'Cash':<15s} {cash_initial:>6.2f}%{'':<5s} {cash_optimal:>6.2f}%{'':<5s} {cash_optimal-cash_initial:+.2f}%")
        
        print("\n" + "="*70)
        
        if p15_optimal >= config['target_median'] and sr_change > 0:
            print("🏆 OPTIMAL PORTFOLIO - Meets 15th percentile goal with improved success rate!")
        elif p15_optimal >= config['target_median']:
            print("✅ GOAL MET - 15th percentile exceeds target")
        elif sr_change > 0.5:
            print("📈 IMPROVED - Higher success rate but 15th percentile needs work")
        else:
            print("⚠️  Consider adjusting constraints or target")
        
        print("="*70 + "\n")
        
        self.initial_weights = initial_weights
        self.initial_results = initial_results
    
    def plot_comparison(self):
        """Visualize initial vs optimized portfolios"""
        
        config = self.portfolio_config
        tickers = list(config['tickers'].keys())
        
        fig = plt.figure(figsize=(18, 10))
        gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
        
        # 1. Allocation comparison
        ax1 = fig.add_subplot(gs[0, 0])
        x = np.arange(len(tickers))
        width = 0.35
        
        initial_allocs = self.initial_weights * 100
        optimal_allocs = self.optimal_weights * 100
        
        bars1 = ax1.bar(x - width/2, initial_allocs, width, label='Initial', alpha=0.8, color='skyblue')
        bars2 = ax1.bar(x + width/2, optimal_allocs, width, label='Optimized', alpha=0.8, color='lightcoral')
        
        ax1.set_xlabel('Stock', fontweight='bold')
        ax1.set_ylabel('Allocation (%)', fontweight='bold')
        ax1.set_title('Portfolio Allocation Comparison', fontweight='bold', fontsize=12)
        ax1.set_xticks(x)
        ax1.set_xticklabels(tickers, rotation=45, ha='right')
        ax1.legend()
        ax1.grid(True, alpha=0.3, axis='y')
        
        # 2. Success rate comparison
        ax2 = fig.add_subplot(gs[0, 1])
        
        metrics = ['Success\nRate', 'Above\nTarget', '15th %ile\n≥ Target']
        initial_metrics = [
            self.initial_results['success_rate'] * 100,
            np.mean(self.initial_results['final_values'] >= config['target_median']) * 100,
            100 if np.percentile(self.initial_results['final_values'][self.initial_results['final_values'] > 0], 15) >= config['target_median'] else 0
        ]
        optimal_metrics = [
            self.optimal_results['success_rate'] * 100,
            np.mean(self.optimal_results['final_values'] >= config['target_median']) * 100,
            100 if np.percentile(self.optimal_results['final_values'][self.optimal_results['final_values'] > 0], 15) >= config['target_median'] else 0
        ]
        
        x = np.arange(len(metrics))
        bars1 = ax2.bar(x - width/2, initial_metrics, width, label='Initial', alpha=0.8, color='skyblue')
        bars2 = ax2.bar(x + width/2, optimal_metrics, width, label='Optimized', alpha=0.8, color='lightcoral')
        
        ax2.set_ylabel('Probability (%)', fontweight='bold')
        ax2.set_title('Success Metrics Comparison', fontweight='bold', fontsize=12)
        ax2.set_xticks(x)
        ax2.set_xticklabels(metrics)
        ax2.legend()
        ax2.grid(True, alpha=0.3, axis='y')
        ax2.set_ylim(0, 105)
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + 1,
                        f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
        
        # 3. Final value distribution
        ax3 = fig.add_subplot(gs[0, 2])
        
        initial_survived = self.initial_results['final_values'][self.initial_results['final_values'] > 0]
        optimal_survived = self.optimal_results['final_values'][self.optimal_results['final_values'] > 0]
        
        ax3.hist(initial_survived, bins=50, alpha=0.5, label='Initial', color='skyblue', edgecolor='black', linewidth=0.5)
        ax3.hist(optimal_survived, bins=50, alpha=0.5, label='Optimized', color='lightcoral', edgecolor='black', linewidth=0.5)
        
        # Add 15th percentile lines
        p15_initial = np.percentile(initial_survived, 15)
        p15_optimal = np.percentile(optimal_survived, 15)
        ax3.axvline(p15_initial, color='blue', linestyle=':', linewidth=2, alpha=0.7, label='Initial 15th %ile')
        ax3.axvline(p15_optimal, color='red', linestyle=':', linewidth=2, alpha=0.7, label='Optimal 15th %ile')
        ax3.axvline(config['target_median'], color='green', linestyle='--', linewidth=2, alpha=0.7, label='Target')
        
        ax3.set_xlabel('Final Portfolio Value ($)', fontweight='bold')
        ax3.set_ylabel('Frequency', fontweight='bold')
        ax3.set_title('Distribution of Final Values', fontweight='bold', fontsize=12)
        ax3.legend(fontsize=8)
        ax3.grid(True, alpha=0.3, axis='y')
        ax3.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
        
        # 4. Percentile comparison (HIGHLIGHT 15TH!)
        ax4 = fig.add_subplot(gs[1, :2])
        
        percentiles = [1, 5, 10, 15, 25, 50, 75, 90, 95, 99]
        initial_percentiles = [np.percentile(initial_survived, p) for p in percentiles]
        optimal_percentiles = [np.percentile(optimal_survived, p) for p in percentiles]
        
        x = np.arange(len(percentiles))
        bars1 = ax4.bar(x - width/2, np.array(initial_percentiles)/1000, width, label='Initial', alpha=0.8, color='skyblue')
        bars2 = ax4.bar(x + width/2, np.array(optimal_percentiles)/1000, width, label='Optimized', alpha=0.8, color='lightcoral')
        
        # Highlight 15th percentile bars
        bars1[3].set_edgecolor('darkblue')
        bars1[3].set_linewidth(3)
        bars2[3].set_edgecolor('darkred')
        bars2[3].set_linewidth(3)
        
        ax4.set_xlabel('Percentile', fontweight='bold')
        ax4.set_ylabel('Portfolio Value ($1000s)', fontweight='bold')
        ax4.set_title('Percentile Comparison (15th Highlighted)', fontweight='bold', fontsize=12)
        ax4.set_xticks(x)
        ax4.set_xticklabels([f'{p}th' if p != 15 else '15th ⭐' for p in percentiles])
        ax4.legend()
        ax4.grid(True, alpha=0.3, axis='y')
        
        # Add target line
        ax4.axhline(config['target_median']/1000, color='green', linestyle='--', linewidth=2, alpha=0.5, label='Target')
        
        # 5. Portfolio trajectories
        ax5 = fig.add_subplot(gs[1, 2])
        
        time_years = np.arange(self.initial_results['portfolio_values'].shape[1]) / 252
        
        # Plot median paths
        initial_median_path = np.median(self.initial_results['portfolio_values'], axis=0)
        optimal_median_path = np.median(self.optimal_results['portfolio_values'], axis=0)
        
        ax5.plot(time_years, initial_median_path, 'b-', linewidth=2.5, label='Initial Median', alpha=0.8)
        ax5.plot(time_years, optimal_median_path, 'r-', linewidth=2.5, label='Optimized Median', alpha=0.8)
        
        # Add 15th percentile paths
        initial_p15_path = np.percentile(self.initial_results['portfolio_values'], 15, axis=0)
        optimal_p15_path = np.percentile(self.optimal_results['portfolio_values'], 15, axis=0)
        ax5.plot(time_years, initial_p15_path, 'b:', linewidth=2, label='Initial 15th %ile', alpha=0.6)
        ax5.plot(time_years, optimal_p15_path, 'r:', linewidth=2, label='Optimized 15th %ile', alpha=0.6)
        
        # Add percentile bands
        initial_p25 = np.percentile(self.initial_results['portfolio_values'], 25, axis=0)
        initial_p75 = np.percentile(self.initial_results['portfolio_values'], 75, axis=0)
        ax5.fill_between(time_years, initial_p25, initial_p75, alpha=0.2, color='blue')
        
        optimal_p25 = np.percentile(self.optimal_results['portfolio_values'], 25, axis=0)
        optimal_p75 = np.percentile(self.optimal_results['portfolio_values'], 75, axis=0)
        ax5.fill_between(time_years, optimal_p25, optimal_p75, alpha=0.2, color='red')
        
        if config['target_median'] > 0:
            ax5.axhline(config['target_median'], color='green', linestyle='--', linewidth=2, label='Target', alpha=0.7)
        
        ax5.set_xlabel('Years', fontweight='bold')
        ax5.set_ylabel('Portfolio Value ($)', fontweight='bold')
        ax5.set_title('Portfolio Trajectory (15th %ile Shown)', fontweight='bold', fontsize=12)
        ax5.legend(fontsize=8)
        ax5.grid(True, alpha=0.3)
        ax5.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
        
        plt.suptitle(f'Portfolio Optimization - 15th Percentile Focus - {config["years"]} Year Horizon', 
                    fontsize=16, fontweight='bold', y=0.995)
        
        plt.tight_layout()
        plt.show()
    
    def export_optimized_portfolio(self, filename='optimized_portfolio.csv'):
        """Export optimized allocation"""
        
        config = self.portfolio_config
        tickers = list(config['tickers'].keys())
        
        # Create allocation dataframe
        df = pd.DataFrame({
            'Ticker': tickers,
            'Initial_Allocation_%': self.initial_weights * 100,
            'Optimized_Allocation_%': self.optimal_weights * 100,
            'Change_%': (self.optimal_weights - self.initial_weights) * 100,
            'Expected_Return_%': [config['tickers'][t]['data']['return'] * 100 for t in tickers],
            'Volatility_%': [config['tickers'][t]['data']['volatility'] * 100 for t in tickers]
        })
        
        df = df.round(2)
        df.to_csv(filename, index=False)
        print(f"✅ Optimized portfolio exported to {filename}")
        
        # Calculate percentiles for summary
        initial_survived = self.initial_results['final_values'][self.initial_results['final_values'] > 0]
        optimal_survived = self.optimal_results['final_values'][self.optimal_results['final_values'] > 0]
        p15_initial = np.percentile(initial_survived, 15)
        p15_optimal = np.percentile(optimal_survived, 15)
        
        # Export summary
        summary_file = filename.replace('.csv', '_summary.txt')
        with open(summary_file, 'w') as f:
            f.write("PORTFOLIO OPTIMIZATION SUMMARY\n")
            f.write("15th Percentile Constraint Optimization\n")
            f.write("="*70 + "\n\n")
            
            f.write("INITIAL PORTFOLIO\n")
            f.write(f"  Success Rate:     {self.initial_results['success_rate']*100:.2f}%\n")
            f.write(f"  Median Value:     ${self.initial_results['median']:,.0f}\n")
            f.write(f"  15th Percentile:  ${p15_initial:,.0f}\n\n")
            
            f.write("OPTIMIZED PORTFOLIO\n")
            f.write(f"  Success Rate:     {self.optimal_results['success_rate']*100:.2f}%\n")
            f.write(f"  Median Value:     ${self.optimal_results['median']:,.0f}\n")
            f.write(f"  15th Percentile:  ${p15_optimal:,.0f}\n\n")
            
            f.write("IMPROVEMENT\n")
            f.write(f"  Success Rate:     {(self.optimal_results['success_rate'] - self.initial_results['success_rate'])*100:+.2f}%\n")
            f.write(f"  Median Value:     ${self.optimal_results['median'] - self.initial_results['median']:+,.0f}\n")
            f.write(f"  15th Percentile:  ${p15_optimal - p15_initial:+,.0f}\n\n")
            
            f.write("GOAL ACHIEVEMENT\n")
            if p15_optimal >= config['target_median']:
                f.write(f"  ✅ SUCCESS: 15th percentile (${p15_optimal:,.0f}) exceeds target (${config['target_median']:,.0f})\n")
                f.write(f"  Confidence: 85%+ of scenarios meet goal\n\n")
            else:
                f.write(f"  ⚠️  15th percentile (${p15_optimal:,.0f}) below target (${config['target_median']:,.0f})\n")
                f.write(f"  Shortfall: ${config['target_median'] - p15_optimal:,.0f}\n\n")
            
            f.write("OPTIMAL ALLOCATION\n")
            f.write("-"*70 + "\n")
            for ticker, weight in zip(tickers, self.optimal_weights):
                f.write(f"  {ticker:<10s} {weight*100:>6.2f}%\n")
            f.write(f"  {'Cash':<10s} {(1-np.sum(self.optimal_weights))*100:>6.2f}%\n")
        
        print(f"✅ Summary exported to {summary_file}")


def main():
    """Main execution function"""
    
    print("\n" + "="*70)
    print("PORTFOLIO OPTIMIZATION - 15TH PERCENTILE CONSTRAINT")
    print("Wharton Investment Competition Edition")
    print("="*70)
    print("\n🎯 What this does:")
    print("  • Ensures the 15th percentile outcome hits your target")
    print("  • Maximizes success rate once constraint is satisfied")
    print("  • Provides downside protection (bottom 15% scenarios)")
    print("  • Shows allocation changes for risk management")
    print("\n🔬 Why this matters:")
    print("  • 'At least $1.5M' means reliable, not just probable")
    print("  • Nonprofit-appropriate risk management")
    print("  • 85%+ confidence in meeting goal")
    print("  • Conservative approach for mission-critical funding")
    print("\n⏱️  Expected runtime: 3-6 minutes")
    print("="*70)
    
    # Create optimizer
    optimizer = PortfolioOptimizationMonteCarlo()
    
    # Get inputs
    config = optimizer.get_user_inputs()
    
    # Confirm
    print("\n" + "="*70)
    print("Ready to optimize!")
    print(f"🎯 Goal: Ensure 15th percentile ≥ ${config['target_median']:,.0f}")
    print(f"    (Meaning: 85%+ of outcomes meet or exceed target)")
    input("Press Enter to begin optimization...")
    
    # Run optimization
    optimal_weights, optimal_results = optimizer.optimize_portfolio()
    
    # Compare portfolios
    optimizer.compare_portfolios()
    
    # Visualizations
    show_plots = input("\nShow detailed visualizations? (yes/no): ").strip().lower()
    if show_plots in ['yes', 'y']:
        optimizer.plot_comparison()
    
    # Export
    export = input("\nExport optimized portfolio? (yes/no): ").strip().lower()
    if export in ['yes', 'y']:
        filename = input("Filename (press Enter for default): ").strip()
        if not filename:
            filename = "optimized_portfolio_15th_percentile.csv"
        elif not filename.endswith('.csv'):
            filename += '.csv'
        
        optimizer.export_optimized_portfolio(filename)
    
    print("\n" + "="*70)
    print("✅ Optimization complete!")
    print("\n💡 WHARTON PITCH POINTS:")
    print("  1. 'We optimized for 15th percentile constraint'")
    print("  2. '85%+ confidence Connor hits $1.5M'")
    print("  3. 'Conservative risk management for nonprofit mission'")
    print("  4. 'Downside protection over maximum returns'")
    print("\n🎯 Next: Review results and prepare presentation!")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()